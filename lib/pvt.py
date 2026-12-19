import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.pvtv2 import pvt_v2_b2
import os
from lib.modules import (
    ACE, MSCI, DPIR, SAMHead,
    ContrastFusion
)


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()

        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1   = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class PVTPromptAdapter(nn.Module):
    """Compress multi-scale PVT features into a condition vector."""

    def __init__(self, in_channels, cond_dim):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        hidden_dim = max(cond_dim * 4, cond_dim)
        total_dim = sum(in_channels)
        self.proj = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, cond_dim),
        )

    def forward(self, feats):
        pooled = [self.pool(feat).flatten(1) for feat in feats]
        fused = torch.cat(pooled, dim=1)
        return self.proj(fused)

def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias, stride=stride)

class CALayer(nn.Module):
    def __init__(self, channel, reduction=16, bias=False):
        super(CALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


class CAB(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, bias, act):
        super(CAB, self).__init__()
        modules_body = []
        modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))
        modules_body.append(act)
        modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))

        self.CA = CALayer(n_feat, reduction, bias=bias)
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res = self.CA(res)
        res += x
        return res


class SAM(nn.Module):
    def __init__(self, ch_in=32, reduction=16):
        super(SAM, self).__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch_in, ch_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(ch_in // reduction, ch_in, bias=False),
            nn.Sigmoid()
        )
        self.fc_wight = nn.Sequential(
            nn.Linear(ch_in, ch_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(ch_in // reduction, 1, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x_h, x_l):
        b, c, _, _ = x_h.size()
        y_h = self.avg_pool(x_h).view(b, c)
        h_weight=self.fc_wight(y_h)
        y_h = self.fc(y_h).view(b, c, 1, 1)
        x_fusion_h=x_h * y_h.expand_as(x_h)
        x_fusion_h=torch.mul(x_fusion_h, h_weight.view(b, 1, 1, 1))

        b, c, _, _ = x_l.size()
        y_l = self.avg_pool(x_l).view(b, c)
        l_weight = self.fc_wight(y_l)
        y_l = self.fc(y_l).view(b, c, 1, 1)
        x_fusion_l=x_l * y_l.expand_as(x_l)
        x_fusion_l = torch.mul(x_fusion_l, l_weight.view(b, 1, 1, 1))
        x_fusion=x_fusion_h+x_fusion_l

        return x_fusion


class Encoder(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, scale_unetfeats, csff):
        super(Encoder, self).__init__()

        self.encoder_level1 = [CAB(n_feat, kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        self.encoder_level2 = [CAB(n_feat + scale_unetfeats, kernel_size, reduction, bias=bias, act=act) for _ in
                               range(2)]
        self.encoder_level3 = [CAB(n_feat + (scale_unetfeats * 2), kernel_size, reduction, bias=bias, act=act) for _ in
                               range(2)]

        self.encoder_level1 = nn.Sequential(*self.encoder_level1)
        self.encoder_level2 = nn.Sequential(*self.encoder_level2)
        self.encoder_level3 = nn.Sequential(*self.encoder_level3)

        self.down12 = DownSample(n_feat, scale_unetfeats)
        self.down23 = DownSample(n_feat + scale_unetfeats, scale_unetfeats)

        # Cross Stage Feature Fusion (CSFF)
        if csff:
            self.csff_enc1 = nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=bias)
            self.csff_enc2 = nn.Conv2d(n_feat + scale_unetfeats, n_feat + scale_unetfeats, kernel_size=1, bias=bias)
            self.csff_enc3 = nn.Conv2d(n_feat + (scale_unetfeats * 2), n_feat + (scale_unetfeats * 2), kernel_size=1,
                                       bias=bias)

            self.csff_dec1 = nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=bias)
            self.csff_dec2 = nn.Conv2d(n_feat + scale_unetfeats, n_feat + scale_unetfeats, kernel_size=1, bias=bias)
            self.csff_dec3 = nn.Conv2d(n_feat + (scale_unetfeats * 2), n_feat + (scale_unetfeats * 2), kernel_size=1,
                                       bias=bias)

    def forward(self, x, encoder_outs=None, decoder_outs=None):
        enc1 = self.encoder_level1(x)
        if (encoder_outs is not None) and (decoder_outs is not None):
            enc1 = enc1 + self.csff_enc1(encoder_outs[0]) + self.csff_dec1(decoder_outs[0])

        x = self.down12(enc1)

        enc2 = self.encoder_level2(x)
        if (encoder_outs is not None) and (decoder_outs is not None):
            enc2 = enc2 + self.csff_enc2(encoder_outs[1]) + self.csff_dec2(decoder_outs[1])

        x = self.down23(enc2)

        enc3 = self.encoder_level3(x)
        if (encoder_outs is not None) and (decoder_outs is not None):
            enc3 = enc3 + self.csff_enc3(encoder_outs[2]) + self.csff_dec3(decoder_outs[2])

        return [enc1, enc2, enc3]


class Decoder(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, scale_unetfeats):
        super(Decoder, self).__init__()

        self.decoder_level1 = [CAB(n_feat, kernel_size, reduction, bias=bias, act=act) for _ in range(2)]

        self.decoder_level2 = [CAB(n_feat + scale_unetfeats, kernel_size, reduction, bias=bias, act=act) for _ in
                               range(2)]

        self.decoder_level3 = [CAB(n_feat + (scale_unetfeats * 2), kernel_size, reduction, bias=bias, act=act) for _ in
                               range(2)]

        self.decoder_level1 = nn.Sequential(*self.decoder_level1)
        self.decoder_level2 = nn.Sequential(*self.decoder_level2)
        self.decoder_level3 = nn.Sequential(*self.decoder_level3)

        self.skip_attn1 = CAB(n_feat, kernel_size, reduction, bias=bias, act=act)
        self.skip_attn2 = CAB(n_feat + scale_unetfeats, kernel_size, reduction, bias=bias, act=act)

        self.up21 = SkipUpSample(n_feat, scale_unetfeats)
        self.up32 = SkipUpSample(n_feat + scale_unetfeats, scale_unetfeats)

    def forward(self, outs):
        enc1, enc2, enc3 = outs

        dec3 = self.decoder_level3(enc3)

        x = self.up32(dec3, self.skip_attn2(enc2))
        dec2 = self.decoder_level2(x)

        x = self.up21(dec2, self.skip_attn1(enc1))
        dec1 = self.decoder_level1(x)

        return [dec1, dec2, dec3]


class DownSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(DownSample, self).__init__()
        self.down = nn.Sequential(nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
                                  nn.Conv2d(in_channels, in_channels + s_factor, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        x = self.down(x)
        return x


class UpSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(UpSample, self).__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                nn.Conv2d(in_channels + s_factor, in_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        x = self.up(x)
        return x


class SkipUpSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(SkipUpSample, self).__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                nn.Conv2d(in_channels + s_factor, in_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x, y):
        x = self.up(x)
        x = x + y
        return x


class ORB(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, num_cab):
        super(ORB, self).__init__()
        modules_body = []
        modules_body = [CAB(n_feat, kernel_size, reduction, bias=bias, act=act) for _ in range(num_cab)]
        modules_body.append(conv(n_feat, n_feat, kernel_size))
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res


class ORSNet(nn.Module):
    def __init__(self, n_feat, scale_orsnetfeats, kernel_size, reduction, act, bias, scale_unetfeats, num_cab):
        super(ORSNet, self).__init__()

        self.orb1 = ORB(n_feat + scale_orsnetfeats, kernel_size, reduction, act, bias, num_cab)
        self.orb2 = ORB(n_feat + scale_orsnetfeats, kernel_size, reduction, act, bias, num_cab)
        self.orb3 = ORB(n_feat + scale_orsnetfeats, kernel_size, reduction, act, bias, num_cab)

        self.up_enc1 = UpSample(n_feat, scale_unetfeats)
        self.up_dec1 = UpSample(n_feat, scale_unetfeats)

        self.up_enc2 = nn.Sequential(UpSample(n_feat + scale_unetfeats, scale_unetfeats),
                                     UpSample(n_feat, scale_unetfeats))
        self.up_dec2 = nn.Sequential(UpSample(n_feat + scale_unetfeats, scale_unetfeats),
                                     UpSample(n_feat, scale_unetfeats))

        self.conv_enc1 = nn.Conv2d(n_feat, n_feat + scale_orsnetfeats, kernel_size=1, bias=bias)
        self.conv_enc2 = nn.Conv2d(n_feat, n_feat + scale_orsnetfeats, kernel_size=1, bias=bias)
        self.conv_enc3 = nn.Conv2d(n_feat, n_feat + scale_orsnetfeats, kernel_size=1, bias=bias)

        self.conv_dec1 = nn.Conv2d(n_feat, n_feat + scale_orsnetfeats, kernel_size=1, bias=bias)
        self.conv_dec2 = nn.Conv2d(n_feat, n_feat + scale_orsnetfeats, kernel_size=1, bias=bias)
        self.conv_dec3 = nn.Conv2d(n_feat, n_feat + scale_orsnetfeats, kernel_size=1, bias=bias)

    def forward(self, x, encoder_outs, decoder_outs):
        x = self.orb1(x)
        x = x + self.conv_enc1(encoder_outs[0]) + self.conv_dec1(decoder_outs[0])

        x = self.orb2(x)
        x = x + self.conv_enc2(self.up_enc1(encoder_outs[1])) + self.conv_dec2(self.up_dec1(decoder_outs[1]))

        x = self.orb3(x)
        x = x + self.conv_enc3(self.up_enc2(encoder_outs[2])) + self.conv_dec3(self.up_dec2(decoder_outs[2]))

        return x

class RAPIRNet(nn.Module):
    """Reflection-aware iterative refinement network."""

    def __init__(
        self,
        channel=32,
        n_feat=32,
        scale_unetfeats=32,
        kernel_size=3,
        reduction=4,
        bias=False,
        act=nn.PReLU(),
        iterations: int = 4,
        ace_norm: str = None,
        ace_ckpt: str = None,
        init_bias_coeff: float = 0.2,
        ace_pretrained: bool = True,
        trainable_ace_stages: int = 1,
    ):
        super(RAPIRNet, self).__init__()

        self.rounds = iterations
        self.trainable_ace_stages = max(0, trainable_ace_stages)

        self.backbone = pvt_v2_b2()
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pretrained_pvt', 'pvt_v2_b2.pth')
        save_model = torch.load(path, map_location='cpu', weights_only=True)
        model_dict = self.backbone.state_dict()
        state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
        model_dict.update(state_dict)
        self.backbone.load_state_dict(model_dict)

        self.Translayer2_0 = BasicConv2d(64, channel, 1)
        self.Translayer2_1 = BasicConv2d(128, channel, 1)
        self.Translayer3_1 = BasicConv2d(320, channel, 1)
        self.Translayer4_1 = BasicConv2d(512, channel, 1)

        self.decoder_level1 = nn.Sequential(
            *[CAB(64, kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        )

        decoder_pos_level4 = nn.Sequential(*[CAB(n_feat, kernel_size, reduction, bias=bias, act=act) for _ in range(2)])
        decoder_pos_level3 = nn.Sequential(
            *[CAB(n_feat + scale_unetfeats, kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        )
        decoder_pos_level2 = nn.Sequential(
            *[CAB(n_feat + (scale_unetfeats * 2), kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        )

        decoder_neg_level4 = nn.Sequential(*[CAB(n_feat, kernel_size, reduction, bias=bias, act=act) for _ in range(2)])
        decoder_neg_level3 = nn.Sequential(
            *[CAB(n_feat + scale_unetfeats, kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        )
        decoder_neg_level2 = nn.Sequential(
            *[CAB(n_feat + (scale_unetfeats * 2), kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        )

        conv4 = BasicConv2d(3 * channel, channel, 3, padding=1)
        out_cfm = nn.Conv2d(channel, 1, 1)

        self.SAM = SAM()

        self.contrast_fusion = ContrastFusion(
            in_channels=n_feat + scale_unetfeats,
            reduction=reduction,
            use_contrast_attention=True,
            channel_candidates=(
                n_feat + scale_unetfeats,
                n_feat + (scale_unetfeats * 2),
            ),
        )

        self.ace = ACE(
            cond_dim=6,
            hidden_dim=128,
            prompt_dim=channel,
            norm_q=ace_norm,
        )
        self.prompt_adapter = PVTPromptAdapter((64, 128, 320, 512), self.ace.cond_dim)

        self.msci = MSCI(channel)

        self.dpir = DPIR(
            decoder_pos_level4,
            decoder_pos_level3,
            decoder_pos_level2,
            decoder_neg_level4,
            decoder_neg_level3,
            decoder_neg_level2,
            self.contrast_fusion,
            conv4,
            out_cfm,
            init_bias_coeff=init_bias_coeff,
        )

        self.sam_head = SAMHead(self.SAM, nn.Conv2d(channel, 1, 1))

        self.t_recon_head = nn.Sequential(
            nn.Conv2d(channel, channel, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, 3, kernel_size=3, padding=1),
        )

    def forward(self, x, return_recons: bool = False):
        """Forward pass."""
        _, _, H, W = x.shape

        pvt = self.backbone(x)
        x1, x2, x3, x4 = pvt
        cond_feat = self.prompt_adapter([x1, x2, x3, x4])

        cim_feature = self.decoder_level1(x1)
        T2_base = self.Translayer2_0(cim_feature)
        x2_base = self.Translayer2_1(x2)
        x3_base = self.Translayer3_1(x3)
        x4_base = self.Translayer4_1(x4)
        self.dpir.clear_cache()
        stage_loss = []
        f_cfm_prev = None
        final_logits_up = None
        t_recons = [] if return_recons else None

        for iter_idx in range(self.rounds):
            prompts_pos, prompts_neg = self.ace(x, f_cfm_prev, backbone_feats=cond_feat)

            T2_t, x2_t, x3_t, x4_t = self.msci.inject_prompts(
                prompts_pos, prompts_neg, T2_base, x2_base, x3_base, x4_base
            )

            if iter_idx == 0:
                self.dpir.prepare_priors(x4_t)
            f_cfm, prediction1_8 = self.dpir.forward_once(
                x4_t, x3_t, x2_t, (H, W), use_init_bias=(iter_idx == 0)
            )
            stage_loss.append(prediction1_8)

            _, final_logits_up = self.sam_head(f_cfm, T2_t, (H, W))

            if return_recons and t_recons is not None:
                t_low = self.t_recon_head(f_cfm)
                t_up = F.interpolate(t_low, size=(H, W), mode="bilinear", align_corners=False)
                t_recons.append(t_up)

            f_cfm_prev = f_cfm

        if return_recons and t_recons is not None:
            return stage_loss, final_logits_up, t_recons
        return stage_loss, final_logits_up

    def parameter_groups(self, base_lr: float):
        """Parameter grouping for optimization."""
        ace_params = (
            list(self.ace.fb_enc.parameters())
            + list(self.ace.fc_pos.parameters())
            + list(self.ace.fc_neg.parameters())
            + list(self.ace.fusion_layer.parameters())
            + list(self.ace.heads_pos.parameters())
            + list(self.ace.heads_neg.parameters())
            + [self.ace.contrast_scale]
        )

        msci_fusion_params = []
        if hasattr(self.msci, 'fusion_weights_pos') and isinstance(self.msci.fusion_weights_pos, nn.ParameterList):
            msci_fusion_params += list(self.msci.fusion_weights_pos.parameters())
        if hasattr(self.msci, 'fusion_weights_neg') and isinstance(self.msci.fusion_weights_neg, nn.ParameterList):
            msci_fusion_params += list(self.msci.fusion_weights_neg.parameters())

        assigned = {id(p) for p in ace_params + msci_fusion_params}
        main_params = [p for p in self.parameters() if id(p) not in assigned]

        groups = [
            {"params": main_params, "lr": base_lr},
            {"params": ace_params, "lr": base_lr},
        ]

        if msci_fusion_params:
            groups.append({"params": msci_fusion_params, "lr": base_lr * 0.5})

        return groups


if __name__ == '__main__':
    model = RAPIRNet().cuda()
    input_tensor = torch.randn(1, 3, 352, 352).cuda()

    prediction1, prediction2 = model(input_tensor)
    print(prediction1.size(), prediction2.size())
