# -*- coding: utf-8 -*-
"""Shared utilities for TCL-DiffTrans.

TCL-DiffTrans: Tea Canopy Leaf-guided Diffusion Translation.

This implementation follows the paper description:
    source UAV patches (sunny / overcast)
    + target cloudy prior bank (cloudy patches)
    + text prompt
    + weather routing token r
    + LVF maps from TCL-DWR: M_leaf, V_pre, P_keep, E_edit
    -> frozen Stable Diffusion + cloudy-weather LoRA adapter
    -> TC-images in the cloudy weather domain

The code is intentionally lightweight and open-source friendly. It is designed as
an executable research baseline rather than a byte-for-byte reproduction of a
private training stack.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DOMAIN_ORDER = ["sunny", "cloudy", "overcast"]
DOMAIN_TO_ROUTE_ID = {name: idx for idx, name in enumerate(DOMAIN_ORDER)}
DOMAIN_TO_TOKEN = {
    "sunny": [1, 0, 0],
    "cloudy": [0, 1, 0],
    "overcast": [0, 0, 1],
}
DEFAULT_PROMPT = "tea leaf blight under cloudy weather"


# -----------------------------------------------------------------------------
# File I/O helpers
# -----------------------------------------------------------------------------


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)



def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)



def list_images(root: str | Path) -> List[Path]:
    root = Path(root)
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])



def relative_image_key(path: str | Path, root: str | Path) -> str:
    path = Path(path)
    root = Path(root)
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return path.name



def safe_name(rel_path: str) -> str:
    return rel_path.replace("\\", "/").strip("/").replace("/", "__")



def read_csv(path: str | Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))



def write_csv(path: str | Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    ensure_parent(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)



def write_json(path: str | Path, obj: Dict) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)



def copy_image(src: str | Path, dst: str | Path) -> None:
    ensure_parent(dst)
    shutil.copy2(src, dst)


# -----------------------------------------------------------------------------
# Image and map helpers
# -----------------------------------------------------------------------------


def load_rgb_image(path: str | Path, size: Optional[int] = None) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.BICUBIC)
    return img



def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return tensor



def image_to_latent_input(image: torch.Tensor) -> torch.Tensor:
    """Convert image from [0,1] to [-1,1] for the VAE."""
    return image * 2.0 - 1.0



def load_gray_map(path: str | Path, size: Optional[int] = None) -> Image.Image:
    img = Image.open(path).convert("L")
    if size is not None:
        img = img.resize((size, size), Image.BILINEAR)
    return img



def gray_to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)



def resolve_map_path(map_root: str | Path, map_name: str, rel_key: str) -> Path:
    return Path(map_root) / map_name / Path(rel_key).with_suffix(".png")



def load_lvf_maps(map_root: str | Path, rel_key: str, size: Optional[int] = None) -> Dict[str, torch.Tensor]:
    maps = {}
    for name in ["M_leaf", "V_pre", "P_keep", "E_edit"]:
        path = resolve_map_path(map_root, name, rel_key)
        if not path.exists():
            raise FileNotFoundError(f"Missing LVF map: {path}")
        maps[name] = gray_to_tensor(load_gray_map(path, size=size))
    return maps



def save_tensor_image(tensor: torch.Tensor, path: str | Path) -> None:
    """Save a CHW or BCHW tensor in [0,1]."""
    ensure_parent(path)
    if tensor.ndim == 4:
        tensor = tensor[0]
    tensor = tensor.detach().cpu().clamp(0, 1)
    arr = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


# -----------------------------------------------------------------------------
# Conditioning and loss helpers
# -----------------------------------------------------------------------------


def route_token_to_text(domain: str) -> str:
    if domain not in DOMAIN_TO_TOKEN:
        raise KeyError(f"Unknown domain: {domain}")
    vec = DOMAIN_TO_TOKEN[domain]
    return f"weather routing token {domain} [{vec[0]}, {vec[1]}, {vec[2]}]"



def build_gating_map(
    m_leaf: torch.Tensor,
    v_pre: torch.Tensor,
    p_keep: torch.Tensor,
    e_edit: torch.Tensor,
) -> torch.Tensor:
    """Construct the LVF-guided gating map G.

    The gating map gives stronger editing to valid leaf regions with higher
    visibility and higher weather-editing demand, while reducing modification
    in structure-preservation regions.
    """
    gate = 0.50 * m_leaf + 0.20 * v_pre + 0.45 * e_edit - 0.30 * p_keep
    gate = gate.clamp(0.0, 1.0)
    return gate



def downsample_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)



def gradient_map(x: torch.Tensor) -> torch.Tensor:
    """Sobel-style gradient magnitude for structure-preservation loss.

    Args:
        x: tensor of shape [B, C, H, W] in [0, 1].
    """
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    kernel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)

    gx = F.conv2d(gray, kernel_x, padding=1)
    gy = F.conv2d(gray, kernel_y, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)



def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    diff = (pred - target).abs() * mask
    return diff.sum() / (mask.sum() * pred.shape[1] + eps)



def diffusion_target_losses(
    pred_image: torch.Tensor,
    gt_image: torch.Tensor,
    lvf_maps: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute L_rec, L_keep, and L_edit from the paper equations."""
    m_leaf = lvf_maps["M_leaf"]
    p_keep = lvf_maps["P_keep"]
    e_edit = lvf_maps["E_edit"]

    l_rec = masked_l1(pred_image, gt_image, m_leaf)
    l_keep = masked_l1(gradient_map(pred_image), gradient_map(gt_image), p_keep)
    l_edit = masked_l1(pred_image, gt_image, e_edit)
    return l_rec, l_keep, l_edit



def predict_x0_from_eps(
    noisy_latents: torch.Tensor,
    noise_pred: torch.Tensor,
    timesteps: torch.Tensor,
    scheduler,
) -> torch.Tensor:
    """Recover the predicted clean latent x0 from epsilon prediction."""
    alphas_cumprod = scheduler.alphas_cumprod.to(device=noisy_latents.device, dtype=noisy_latents.dtype)
    alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1)
    sqrt_alpha_t = alpha_t.sqrt()
    sqrt_one_minus_alpha_t = (1.0 - alpha_t).sqrt()
    pred_x0 = (noisy_latents - sqrt_one_minus_alpha_t * noise_pred) / sqrt_alpha_t.clamp_min(1e-6)
    return pred_x0


# -----------------------------------------------------------------------------
# Dataset definitions
# -----------------------------------------------------------------------------

@dataclass
class TCLDiffTransRecord:
    image_rel: str
    image_path: str
    domain: str
    prompt: str
    route_id: int
    route_token: str
    M_leaf_path: str
    V_pre_path: str
    P_keep_path: str
    E_edit_path: str
    strength: float = 0.42



def rows_to_records(rows: Sequence[Dict[str, str]]) -> List[TCLDiffTransRecord]:
    out = []
    for row in rows:
        domain = row["domain"]
        out.append(
            TCLDiffTransRecord(
                image_rel=row["image_rel"],
                image_path=row["image_path"],
                domain=domain,
                prompt=row.get("prompt", DEFAULT_PROMPT),
                route_id=int(row["route_id"]),
                route_token=row.get("route_token", route_token_to_text(domain)),
                M_leaf_path=row["M_leaf_path"],
                V_pre_path=row["V_pre_path"],
                P_keep_path=row["P_keep_path"],
                E_edit_path=row["E_edit_path"],
                strength=float(row.get("strength", 0.42)),
            )
        )
    return out


class TCLDiffTransDataset(Dataset):
    def __init__(self, csv_path: str | Path, image_size: int = 416):
        self.rows = rows_to_records(read_csv(csv_path))
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str | int | float]:
        row = self.rows[idx]
        image = pil_to_tensor(load_rgb_image(row.image_path, size=self.image_size))
        m_leaf = gray_to_tensor(load_gray_map(row.M_leaf_path, size=self.image_size))
        v_pre = gray_to_tensor(load_gray_map(row.V_pre_path, size=self.image_size))
        p_keep = gray_to_tensor(load_gray_map(row.P_keep_path, size=self.image_size))
        e_edit = gray_to_tensor(load_gray_map(row.E_edit_path, size=self.image_size))

        return {
            "image": image,
            "domain": row.domain,
            "prompt": row.prompt,
            "route_id": row.route_id,
            "strength": row.strength,
            "image_rel": row.image_rel,
            "lvf_maps": {
                "M_leaf": m_leaf,
                "V_pre": v_pre,
                "P_keep": p_keep,
                "E_edit": e_edit,
            },
        }



def collate_records(batch: List[Dict]) -> Dict[str, object]:
    images = torch.stack([b["image"] for b in batch], dim=0)
    route_ids = torch.tensor([int(b["route_id"]) for b in batch], dtype=torch.long)
    prompts = [str(b["prompt"]) for b in batch]
    domains = [str(b["domain"]) for b in batch]
    image_rels = [str(b["image_rel"]) for b in batch]
    strengths = torch.tensor([float(b["strength"]) for b in batch], dtype=torch.float32)

    lvf_maps = {}
    for name in ["M_leaf", "V_pre", "P_keep", "E_edit"]:
        lvf_maps[name] = torch.stack([b["lvf_maps"][name] for b in batch], dim=0)

    return {
        "images": images,
        "route_ids": route_ids,
        "prompts": prompts,
        "domains": domains,
        "image_rels": image_rels,
        "strengths": strengths,
        "lvf_maps": lvf_maps,
    }


# -----------------------------------------------------------------------------
# Checkpoint helpers
# -----------------------------------------------------------------------------


def extract_lora_state_dict(unet: torch.nn.Module) -> Dict[str, torch.Tensor]:
    state = {}
    for key, value in unet.state_dict().items():
        if "lora" in key.lower():
            state[key] = value.detach().cpu()
    return state



def load_lora_state_dict(unet: torch.nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    current = unet.state_dict()
    for key, value in state_dict.items():
        if key in current:
            current[key].copy_(value)



def save_training_checkpoint(
    path: str | Path,
    unet: torch.nn.Module,
    route_encoder: torch.nn.Module,
    lvf_encoder: torch.nn.Module,
    extra: Optional[Dict] = None,
) -> None:
    ensure_parent(path)
    payload = {
        "unet_lora": extract_lora_state_dict(unet),
        "route_encoder": route_encoder.state_dict(),
        "lvf_encoder": lvf_encoder.state_dict(),
        "extra": extra or {},
    }
    torch.save(payload, path)



def load_training_checkpoint(
    path: str | Path,
    unet: torch.nn.Module,
    route_encoder: torch.nn.Module,
    lvf_encoder: torch.nn.Module,
    map_location: str | torch.device = "cpu",
) -> Dict:
    state = torch.load(path, map_location=map_location)
    if "unet_lora" in state:
        load_lora_state_dict(unet, state["unet_lora"])
    if "route_encoder" in state:
        route_encoder.load_state_dict(state["route_encoder"], strict=True)
    if "lvf_encoder" in state:
        lvf_encoder.load_state_dict(state["lvf_encoder"], strict=True)
    return state
