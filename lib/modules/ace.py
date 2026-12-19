"""ACE module."""

from typing import Optional, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ACE(nn.Module):
    """Adaptive Contrast Encoder."""

    def __init__(
        self,
        cond_dim: int = 6,
        hidden_dim: int = 128,
        prompt_dim: int = 32,
        norm_q: Optional[str] = None,
    ) -> None:
        """Initialize ACE."""
        super().__init__()

        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.prompt_dim = prompt_dim
        self.norm_q = norm_q

        self.fb_enc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(prompt_dim, cond_dim),
        )

        self.contrast_scale = nn.Parameter(torch.tensor(0.5))

        self.fc_pos = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.fc_neg = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.heads_pos = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, prompt_dim), nn.Sigmoid()) for _ in range(4)]
        )

        self.heads_neg = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, prompt_dim), nn.Sigmoid()) for _ in range(4)]
        )

    def _normalize_q(self, q: torch.Tensor) -> torch.Tensor:
        """Apply optional normalization to embeddings."""
        if self.norm_q is None:
            return q
        key = self.norm_q.lower()
        if key == "layernorm":
            return F.layer_norm(q, q.shape[-1:])
        if key == "tanh":
            return torch.tanh(q)
        if key == "sigmoid":
            return torch.sigmoid(q)
        return q

    def forward(
        self,
        image: torch.Tensor,
        f_cfm_prev: Optional[torch.Tensor],
        backbone_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Generate positive/negative prompts."""
        del image
        if backbone_feats is None:
            raise RuntimeError("backbone_feats (from PVTPromptAdapter) required")

        q_img = backbone_feats
        if f_cfm_prev is None:
            q_fb = torch.zeros_like(q_img)
        else:
            q_fb = self.fb_enc(f_cfm_prev.detach())

        q_pos = q_img + self.contrast_scale * q_fb
        q_neg = q_img - self.contrast_scale * q_fb

        q_pos = self._normalize_q(q_pos)
        q_neg = self._normalize_q(q_neg)

        h_pos = self.fc_pos(q_pos)
        h_neg = self.fc_neg(q_neg)

        self.fusion_layer(torch.cat([h_pos, h_neg], dim=-1))

        prompts_pos = {}
        prompts_neg = {}

        for k in range(1, 5):
            idx = k - 1
            prompts_pos[f"P{k}"] = self.heads_pos[idx](h_pos)
            prompts_neg[f"P{k}"] = self.heads_neg[idx](h_neg)

        return prompts_pos, prompts_neg

    def fuse_prompts(
        self,
        prompts_pos: Dict[str, torch.Tensor],
        prompts_neg: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        del prompts_neg
        return prompts_pos
