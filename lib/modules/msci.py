"""MSCI module."""

from typing import Dict, Tuple

import torch
import torch.nn as nn


class MSCI(nn.Module):
    """Multi-Scale Contrast Injector."""

    def __init__(
        self,
        out_channels: int = 32,
        use_adaptive_fusion: bool = True,
        polarity: str = "dual",
    ):
        super().__init__()

        if polarity not in ("dual", "pos_only", "neg_only"):
            raise ValueError(f"polarity must be 'dual', 'pos_only', or 'neg_only', got {polarity}")

        self.out_channels = out_channels
        self.use_adaptive_fusion = use_adaptive_fusion
        self.polarity = polarity

        if use_adaptive_fusion:
            if polarity in ("dual", "pos_only"):
                self.fusion_weights_pos = nn.ParameterList(
                    [nn.Parameter(torch.ones(1) * 0.5) for _ in range(4)]
                )
            else:
                self.fusion_weights_pos = None

            if polarity in ("dual", "neg_only"):
                self.fusion_weights_neg = nn.ParameterList(
                    [nn.Parameter(torch.ones(1) * 0.5) for _ in range(4)]
                )
            else:
                self.fusion_weights_neg = None
        else:
            if polarity in ("dual", "pos_only"):
                self.register_buffer(
                    "fusion_weights_pos",
                    torch.ones(4) * 0.5,
                    persistent=False,
                )
            else:
                self.fusion_weights_pos = None

            if polarity in ("dual", "neg_only"):
                self.register_buffer(
                    "fusion_weights_neg",
                    torch.ones(4) * 0.5,
                    persistent=False,
                )
            else:
                self.fusion_weights_neg = None

    @staticmethod
    def _bcast(prompt: torch.Tensor) -> torch.Tensor:
        return prompt[:, :, None, None]

    def inject_prompts(
        self,
        prompts_pos: Dict[str, torch.Tensor],
        prompts_neg: Dict[str, torch.Tensor],
        T2_base: torch.Tensor,
        x2_base: torch.Tensor,
        x3_base: torch.Tensor,
        x4_base: torch.Tensor,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply prompt modulation to 4 scales."""

        def get_modulated(key: str, tensor: torch.Tensor, scale_idx: int) -> torch.Tensor:
            if key not in prompts_pos and key not in prompts_neg:
                return tensor

            w_pos = 0.0
            w_neg = 0.0
            pos_gate = 0.0
            neg_gate = 0.0

            if self.polarity in ("dual", "pos_only") and self.fusion_weights_pos is not None:
                if isinstance(self.fusion_weights_pos, nn.ParameterList):
                    w_pos = torch.sigmoid(self.fusion_weights_pos[scale_idx])
                else:
                    w_pos = self.fusion_weights_pos[scale_idx]

                if key in prompts_pos:
                    pos_gate = torch.sigmoid(self._bcast(prompts_pos[key]) / temperature)

            if self.polarity in ("dual", "neg_only") and self.fusion_weights_neg is not None:
                if isinstance(self.fusion_weights_neg, nn.ParameterList):
                    w_neg = torch.sigmoid(self.fusion_weights_neg[scale_idx])
                else:
                    w_neg = self.fusion_weights_neg[scale_idx]

                if key in prompts_neg:
                    neg_gate = torch.sigmoid(self._bcast(prompts_neg[key]) / temperature)

            modulation = 1.0 + w_pos * pos_gate - w_neg * neg_gate
            modulation = torch.clamp_min(modulation, 0.0)
            return tensor * modulation

        T2_t = get_modulated("P1", T2_base, 0)
        x2_t = get_modulated("P2", x2_base, 1)
        x3_t = get_modulated("P3", x3_base, 2)
        x4_t = get_modulated("P4", x4_base, 3)

        return T2_t, x2_t, x3_t, x4_t

    def update_fusion_weights(
        self,
        scale_idx: int,
        new_weight: float,
        momentum: float = 0.1,
    ) -> None:
        if isinstance(self.fusion_weights_pos, nn.ParameterList):
            with torch.no_grad():
                self.fusion_weights_pos[scale_idx].mul_(1 - momentum).add_(new_weight, alpha=momentum)
                self.fusion_weights_neg[scale_idx].mul_(1 - momentum).add_(new_weight, alpha=momentum)

    def get_fusion_weights(self) -> torch.Tensor:
        """Return stacked positive/negative weights with shape (2, 4)."""
        if self.polarity == "pos_only":
            if isinstance(self.fusion_weights_pos, nn.ParameterList):
                pos_weights = torch.stack([torch.sigmoid(w) for w in self.fusion_weights_pos])
            else:
                pos_weights = self.fusion_weights_pos
            neg_weights = torch.zeros_like(pos_weights)
        elif self.polarity == "neg_only":
            if isinstance(self.fusion_weights_neg, nn.ParameterList):
                neg_weights = torch.stack([torch.sigmoid(w) for w in self.fusion_weights_neg])
            else:
                neg_weights = self.fusion_weights_neg
            pos_weights = torch.zeros_like(neg_weights)
        else:
            if isinstance(self.fusion_weights_pos, nn.ParameterList):
                pos_weights = torch.stack([torch.sigmoid(w) for w in self.fusion_weights_pos])
                neg_weights = torch.stack([torch.sigmoid(w) for w in self.fusion_weights_neg])
            else:
                pos_weights = self.fusion_weights_pos
                neg_weights = self.fusion_weights_neg
        return torch.stack([pos_weights, neg_weights], dim=0)


class ContrastConsistencyRegularizer(nn.Module):
    """Regularizer to encourage consistency across scales in modulation."""

    def __init__(self, strength: float = 0.01):
        super().__init__()
        self.strength = strength

    def forward(self, fusion_weights: torch.Tensor) -> torch.Tensor:
        if fusion_weights.dim() > 1:
            fusion_weights = fusion_weights.mean(dim=0)
        diff = torch.abs(fusion_weights[:-1] - fusion_weights[1:])
        smoothness_loss = diff.mean()
        variance_loss = -fusion_weights.var()
        total_loss = self.strength * (smoothness_loss + 0.1 * variance_loss)
        return total_loss
