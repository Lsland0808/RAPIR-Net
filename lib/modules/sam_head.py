from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SAMHead(nn.Module):
    def __init__(self, sam_module: nn.Module, out_conv: nn.Module, downsample_mode: str = "bilinear") -> None:
        super().__init__()
        self.sam = sam_module
        self.out_conv = out_conv
        self.downsample_mode = downsample_mode

    def forward(
        self,
        f_cfm: torch.Tensor,
        T2_t: torch.Tensor,
        input_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T2_down = F.interpolate(T2_t, scale_factor=0.5, mode=self.downsample_mode, align_corners=True)
        sam_feature = self.sam(f_cfm, T2_down)
        logits = self.out_conv(sam_feature)
        logits_up = F.interpolate(logits, size=input_hw, mode="bilinear", align_corners=False)
        return logits, logits_up

