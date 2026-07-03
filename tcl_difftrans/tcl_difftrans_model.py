# -*- coding: utf-8 -*-
"""Core model components for TCL-DiffTrans."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig

from tcl_difftrans_utils import build_gating_map, downsample_like


class RouteTokenEncoder(nn.Module):
    """Embed the TCL-DWR weather routing token r.

    sunny    -> [1, 0, 0]
    cloudy   -> [0, 1, 0]
    overcast -> [0, 0, 1]

    The output is a single learnable token appended to the text condition.
    """

    def __init__(self, hidden_dim: int, num_routes: int = 3):
        super().__init__()
        self.embedding = nn.Embedding(num_routes, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, route_ids: torch.Tensor) -> torch.Tensor:
        token = self.embedding(route_ids)
        token = self.norm(token)
        return token.unsqueeze(1)


class LVFConditionEncoder(nn.Module):
    """Encode M_leaf, V_pre, P_keep, and E_edit into:
    1) an LVF condition token c_LVF; and
    2) a spatial gating signal G used for region-aware modulation.
    """

    def __init__(self, hidden_dim: int, base_ch: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, base_ch, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )
        self.token_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_ch * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.gate_head = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch * 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, lvf_maps: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_leaf = lvf_maps["M_leaf"]
        v_pre = lvf_maps["V_pre"]
        p_keep = lvf_maps["P_keep"]
        e_edit = lvf_maps["E_edit"]

        x = torch.cat([m_leaf, v_pre, p_keep, e_edit], dim=1)
        feat = self.conv(x)
        cond_token = self.token_proj(feat).unsqueeze(1)
        learned_gate = self.gate_head(feat)

        handcrafted_gate = build_gating_map(m_leaf, v_pre, p_keep, e_edit)
        handcrafted_gate_ds = downsample_like(handcrafted_gate, learned_gate)
        gate = (0.5 * learned_gate + 0.5 * handcrafted_gate_ds).clamp(0.0, 1.0)
        return cond_token, gate, handcrafted_gate



def add_tcl_lora_to_unet(unet: nn.Module, rank: int = 8, alpha: int = 16, dropout: float = 0.0) -> None:
    """Insert LoRA into the query, value, and output projections only.

    The key projection remains frozen, following the paper description.
    """
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=["to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(config)



def set_trainable_only_tcl_modules(unet: nn.Module, route_encoder: nn.Module, lvf_encoder: nn.Module) -> None:
    for p in unet.parameters():
        p.requires_grad_(False)
    for name, p in unet.named_parameters():
        if "lora" in name.lower():
            p.requires_grad_(True)

    for p in route_encoder.parameters():
        p.requires_grad_(True)
    for p in lvf_encoder.parameters():
        p.requires_grad_(True)



def build_encoder_hidden_states(
    prompt_hidden_states: torch.Tensor,
    route_token: torch.Tensor,
    lvf_token: torch.Tensor,
) -> torch.Tensor:
    """Append route token and LVF token to the text condition sequence."""
    return torch.cat([prompt_hidden_states, route_token, lvf_token], dim=1)



def apply_region_aware_latent_preservation(
    pred_x0: torch.Tensor,
    ref_x0: torch.Tensor,
    gate_latent: torch.Tensor,
) -> torch.Tensor:
    """Preserve non-target regions and stabilize leaf structures.

    Higher gate values allow more translation. Lower gate values keep the
    original source-domain latent structure.
    """
    gate_latent = downsample_like(gate_latent, pred_x0)
    return gate_latent * pred_x0 + (1.0 - gate_latent) * ref_x0


@torch.no_grad()
def count_trainable_parameters(module: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable
