"""DPIR module."""

from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class DPIR(nn.Module):
    """Dual-Path Iterative Refinement."""

    def __init__(
        self,
        decoder_pos_level4: nn.Module,
        decoder_pos_level3: nn.Module,
        decoder_pos_level2: nn.Module,
        decoder_neg_level4: nn.Module,
        decoder_neg_level3: nn.Module,
        decoder_neg_level2: nn.Module,
        fusion_module: nn.Module,
        conv4: nn.Module,
        out_conv: nn.Module,
        upsample_mode: str = "bilinear",
        init_bias_coeff: float = 0.2,
    ) -> None:
        """Initialize DPIR."""
        super().__init__()

        self.decoder_pos_level4 = decoder_pos_level4
        self.decoder_pos_level3 = decoder_pos_level3
        self.decoder_pos_level2 = decoder_pos_level2

        self.decoder_neg_level4 = decoder_neg_level4
        self.decoder_neg_level3 = decoder_neg_level3
        self.decoder_neg_level2 = decoder_neg_level2

        self.contrast_fusion = fusion_module
        self.conv4 = conv4
        self.out_conv = out_conv

        self.upsample_mode = upsample_mode
        self.init_bias_coeff = init_bias_coeff

        self.init_proj = nn.Conv2d(32, 32, 1)
        self._cfm0: Optional[torch.Tensor] = None

    def clear_cache(self) -> None:
        """Clear cached prior features."""
        self._cfm0 = None

    def prepare_priors(self, x4_ref: torch.Tensor) -> None:
        """Prepare initial prior features."""
        self._cfm0 = self.init_proj(x4_ref.detach())

    def forward_once(
        self,
        x4_t: torch.Tensor,
        x3_t: torch.Tensor,
        x2_t: torch.Tensor,
        input_hw: Tuple[int, int],
        use_init_bias: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single forward pass."""
        assert self._cfm0 is not None, "Call prepare_priors() first"

        if use_init_bias and self._cfm0 is not None:
            x4_t = x4_t + self.init_bias_coeff * self._cfm0

        x4_feed_pos = self.decoder_pos_level4(x4_t)
        up4_pos = F.interpolate(
            x4_feed_pos, scale_factor=2, 
            mode=self.upsample_mode, align_corners=False
        )

        x4_feed_neg = self.decoder_neg_level4(x4_t)
        up4_neg = F.interpolate(
            x4_feed_neg, scale_factor=2,
            mode=self.upsample_mode, align_corners=False
        )

        x3_in_pos = torch.cat([x3_t, up4_pos], dim=1)
        x3_in_neg = torch.cat([x3_t, up4_neg], dim=1)

        x3_feed_pos = self.decoder_pos_level3(x3_in_pos)
        x3_feed_neg = self.decoder_neg_level3(x3_in_neg)

        x3_feed_fused = self.contrast_fusion(x3_feed_pos, x3_feed_neg)

        up3 = F.interpolate(
            x3_feed_fused, scale_factor=2,
            mode=self.upsample_mode, align_corners=False
        )

        x2_in = torch.cat([x2_t, up3], dim=1)

        x2_feed_pos = self.decoder_pos_level2(x2_in)
        x2_feed_neg = self.decoder_neg_level2(x2_in)

        x2_feed_fused = self.contrast_fusion(x2_feed_pos, x2_feed_neg)

        f_cfm = self.conv4(x2_feed_fused)
        pred1 = self.out_conv(f_cfm)
        pred1_8 = F.interpolate(
            pred1, size=input_hw,
            mode=self.upsample_mode, align_corners=False
        )

        return f_cfm, pred1_8

    def forward(
        self,
        x2_base: torch.Tensor,
        x3_base: torch.Tensor,
        x4_base: torch.Tensor,
        input_hw: Tuple[int, int],
        num_iterations: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """Multi-iteration refinement."""
        self.prepare_priors(x4_base)

        predictions = {}

        for iter_idx in range(num_iterations):
            _, pred_curr = self.forward_once(
                x4_base,
                x3_base,
                x2_base,
                input_hw,
                use_init_bias=(iter_idx == 0),
            )

            predictions[f"iter_{iter_idx}"] = pred_curr

        predictions["final"] = pred_curr

        return predictions
