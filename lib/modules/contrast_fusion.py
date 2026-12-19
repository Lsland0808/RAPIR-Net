"""Contrast fusion module."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """LayerNorm for 2D spatial features."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)

        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        weight = self.weight.view(1, -1, 1, 1)
        bias = self.bias.view(1, -1, 1, 1)
        return x_norm * weight + bias


class ContrastAttention(nn.Module):
    """Contrast-based attention."""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.fc_pos = nn.Sequential(
            nn.Conv2d(in_channels, max(in_channels // reduction, 1), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(in_channels // reduction, 1), 1, 1, bias=False),
            nn.Sigmoid()
        )
        self.fc_neg = nn.Sequential(
            nn.Conv2d(in_channels, max(in_channels // reduction, 1), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(in_channels // reduction, 1), 1, 1, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x_pos: torch.Tensor, x_neg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute weights for positive and negative features."""
        contrast = torch.abs(x_pos - x_neg)

        contrast_pooled = F.adaptive_avg_pool2d(contrast, 1)
        attn_pos = self.fc_pos(contrast_pooled)
        attn_neg = self.fc_neg(contrast_pooled)

        x_pos_weighted = x_pos * (1 + attn_pos)
        x_neg_weighted = x_neg * (1 - attn_neg)

        return x_pos_weighted, x_neg_weighted


class ContrastFusion(nn.Module):
    """Fuse positive and negative pathways."""
    
    def __init__(
        self,
        in_channels: int,
        reduction: int = 16,
        use_contrast_attention: bool = True,
        channel_candidates: Optional[Tuple[int, ...]] = None,
    ):
        """Initialize ContrastFusion."""
        super().__init__()

        self.use_contrast_attention = use_contrast_attention
        self.reduction = reduction
        self.blocks = nn.ModuleDict()

        candidates = list(channel_candidates) if channel_candidates is not None else [in_channels]
        for ch in sorted({int(c) for c in candidates}):
            self._register_channel_block(ch)

    def _register_channel_block(self, in_channels: int) -> None:
        key = str(int(in_channels))
        if key in self.blocks:
            return
        block = nn.ModuleDict(
            {
                "norm": LayerNorm2d(in_channels),
                "fusion_conv": nn.Conv2d(in_channels, in_channels, 1, bias=False),
            }
        )
        if self.use_contrast_attention:
            block["contrast_attn"] = ContrastAttention(in_channels, reduction=self.reduction)
        self.blocks[key] = block
        
    def forward(
        self,
        x_pos: torch.Tensor,
        x_neg: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Mix positive and negative information."""
        del temperature
        if x_pos.shape[1] != x_neg.shape[1]:
            raise ValueError(
                f"Channel mismatch in ContrastFusion: x_pos={x_pos.shape[1]}, x_neg={x_neg.shape[1]}"
            )
        key = str(int(x_pos.shape[1]))
        if key not in self.blocks:
            self._register_channel_block(x_pos.shape[1])
        block = self.blocks[key]
        block.to(x_pos.device)

        contrast_attn = block["contrast_attn"] if "contrast_attn" in block else None
        if self.use_contrast_attention and contrast_attn is not None:
            x_pos_weighted, x_neg_weighted = contrast_attn(x_pos, x_neg)
        else:
            x_pos_weighted = x_pos
            x_neg_weighted = x_neg

        x_fused = x_pos_weighted + x_neg_weighted

        x_fused = block["norm"](x_fused)
        x_fused = block["fusion_conv"](x_fused)

        x_out = x_fused + x_pos

        return x_out


class ContrastConsistencyLoss(nn.Module):
    """Optional consistency loss."""
    
    def __init__(self, temperature: float = 0.07, loss_weight: float = 0.1):
        """Initialize contrast consistency loss."""
        super().__init__()
        self.temperature = temperature
        self.loss_weight = loss_weight
        self.criterion = nn.CrossEntropyLoss()
        
    def forward(
        self,
        x_pos: torch.Tensor,
        x_neg: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute contrast consistency loss."""
        del labels
        B, C, H, W = x_pos.shape

        x_pos_flat = x_pos.view(B, C, -1).transpose(1, 2)
        x_neg_flat = x_neg.view(B, C, -1).transpose(1, 2)

        x_pos_norm = F.normalize(x_pos_flat, dim=-1)
        x_neg_norm = F.normalize(x_neg_flat, dim=-1)

        logits = torch.bmm(x_pos_norm, x_neg_norm.transpose(1, 2)) / self.temperature
        labels_contrast = torch.arange(B * H * W, device=logits.device).view(B, -1, 1)
        labels_contrast = labels_contrast % (H * W)

        loss = 0.0
        for b in range(B):
            loss_b = self.criterion(logits[b], labels_contrast[b].squeeze(-1))
            loss += loss_b

        loss = loss / B
        return self.loss_weight * loss
