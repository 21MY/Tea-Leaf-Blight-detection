# -*- coding: utf-8 -*-
"""Shared utilities for TCL-DWR.

TCL-DWR: Tea Canopy Leaf-guided Dynamic Weather Router.

The implementation follows the paper pipeline:
    input UAV patch
    -> pre-LVF leaf-region extraction
    -> M_leaf, V_pre, D_light, P_keep, E_edit
    -> LVF-guided feature extraction
    -> K-means weather-domain routing

All image-level weather descriptors are computed only on valid tea canopy leaf
regions to reduce the influence of soil, dead leaves, branches, and shadows.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DOMAIN_ORDER = ["sunny", "cloudy", "overcast"]
DOMAIN_TO_ROUTE_ID = {name: idx for idx, name in enumerate(DOMAIN_ORDER)}
DOMAIN_TO_OUTPUT_DIR = {"sunny": "I_S", "cloudy": "I_C", "overcast": "I_O"}


# ---------------------------------------------------------------------------
# File and image I/O
# ---------------------------------------------------------------------------

def list_images(image_dir: str | Path) -> List[Path]:
    root = Path(image_dir)
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


def read_image_rgb(path: str | Path) -> np.ndarray:
    """Read an image as RGB uint8, with Unicode-path support on Windows."""
    path = str(path)
    data = np.fromfile(path, dtype=np.uint8)
    img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def imwrite(path: str | Path, image: np.ndarray) -> None:
    """Write image with Unicode-path support."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for: {path}")
    buf.tofile(str(path))


def relative_image_key(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return path.name


def safe_name(rel_path: str) -> str:
    return rel_path.replace("\\", "/").strip("/").replace("/", "__")


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_csv(path: str | Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    ensure_parent(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: str | Path, data: Dict) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def copy_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def normalize01(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float32)
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    return (x - xmin) / (xmax - xmin + eps)


def robust_normalize01(
    x: np.ndarray,
    low: float = 2.0,
    high: float = 98.0,
    eps: float = 1e-6,
) -> np.ndarray:
    x = x.astype(np.float32)
    lo = float(np.percentile(x, low))
    hi = float(np.percentile(x, high))
    x = np.clip(x, lo, hi)
    return (x - lo) / (hi - lo + eps)


def remove_small_components(mask: np.ndarray, min_area: int = 128) -> np.ndarray:
    mask_u8 = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    out = np.zeros_like(mask_u8)
    for idx in range(1, n):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            out[labels == idx] = 1
    return out.astype(np.uint8)


def _odd_kernel(k: int, min_value: int = 3) -> int:
    k = max(min_value, int(k))
    if k % 2 == 0:
        k += 1
    return k


def _entropy(values: np.ndarray, bins: int = 32) -> float:
    if values.size == 0:
        return 0.0
    hist, _ = np.histogram(values, bins=bins, range=(0.0, 1.0), density=False)
    hist = hist.astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log2(p)).sum() / math.log2(bins))


# ---------------------------------------------------------------------------
# pre-LVF: leaf region extraction and map generation
# ---------------------------------------------------------------------------

def compute_leaf_score(image_rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute green/leaf priors for tea canopy extraction."""
    img = image_rgb.astype(np.float32) / 255.0
    r = img[..., 0]
    g = img[..., 1]
    b = img[..., 2]

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h = hsv[..., 0] / 179.0
    s = hsv[..., 1] / 255.0
    v = hsv[..., 2] / 255.0

    exg = 2.0 * g - r - b
    green_ratio = g / (r + g + b + 1e-6)
    ngrdi = (g - r) / (g + r + 1e-6)

    exg_n = robust_normalize01(exg)
    green_ratio_n = robust_normalize01(green_ratio)
    ngrdi_n = robust_normalize01(ngrdi)

    # OpenCV hue: green/yellow-green tea leaves are usually between 35 and 120 deg.
    # h is normalized from OpenCV's [0, 179].
    hue_green = sigmoid(35.0 * (h - 35.0 / 179.0)) * sigmoid(35.0 * (120.0 / 179.0 - h))

    leaf_score = (
        0.42 * exg_n
        + 0.24 * green_ratio_n
        + 0.16 * ngrdi_n
        + 0.12 * s
        + 0.06 * hue_green
    )
    leaf_score = np.clip(leaf_score, 0.0, 1.0).astype(np.float32)

    return {
        "r": r,
        "g": g,
        "b": b,
        "h": h,
        "s": s,
        "v": v,
        "exg": exg,
        "exg_n": exg_n,
        "green_ratio": green_ratio,
        "green_ratio_n": green_ratio_n,
        "ngrdi_n": ngrdi_n,
        "leaf_score": leaf_score,
    }


def generate_lvf_maps(
    image_rgb: np.ndarray,
    min_leaf_area: int = 128,
    morph_kernel: int = 5,
    local_kernel: int = 31,
) -> Dict[str, np.ndarray]:
    """Generate M_leaf, V_pre, D_light, P_keep, and E_edit.

    Returns:
        Dictionary with float maps in [0, 1], except M_leaf, which is binary.
    """
    cues = compute_leaf_score(image_rgb)
    img = image_rgb.astype(np.float32) / 255.0
    r = cues["r"]
    g = cues["g"]
    b = cues["b"]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    leaf_score = cues["leaf_score"]
    leaf_score_u8 = (leaf_score * 255).astype(np.uint8)
    _, otsu = cv2.threshold(leaf_score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    hsv_leaf = (
        (cues["h"] >= 25.0 / 179.0)
        & (cues["h"] <= 130.0 / 179.0)
        & (cues["s"] >= 0.10)
        & (cues["v"] >= 0.08)
    )
    m_leaf = ((otsu > 0) & hsv_leaf).astype(np.uint8)

    k = _odd_kernel(morph_kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m_leaf = cv2.morphologyEx(m_leaf, cv2.MORPH_OPEN, kernel)
    m_leaf = cv2.morphologyEx(m_leaf, cv2.MORPH_CLOSE, kernel)
    m_leaf = remove_small_components(m_leaf, min_area=min_leaf_area)

    if int(m_leaf.sum()) < min_leaf_area:
        # Fallback: Otsu-only score under very dark/low-saturation images.
        m_leaf = remove_small_components((otsu > 0).astype(np.uint8), min_area=min_leaf_area)
    if int(m_leaf.sum()) < min_leaf_area:
        # Last fallback: do not lose the sample, but downstream stats will keep
        # a low leaf_area_ratio warning.
        m_leaf = np.ones(gray.shape, dtype=np.uint8)

    # V_pre: leaf visibility field. It is continuous and restricted by M_leaf.
    v_pre = np.clip(leaf_score * m_leaf, 0.0, 1.0).astype(np.float32)

    local_kernel = _odd_kernel(local_kernel)
    local_mean = cv2.blur(gray, (local_kernel, local_kernel))
    local_mean2 = cv2.blur(gray * gray, (local_kernel, local_kernel))
    local_std = np.sqrt(np.maximum(local_mean2 - local_mean * local_mean, 0.0) + 1e-6)

    leaf_pixels = gray[m_leaf > 0]
    p20 = float(np.percentile(leaf_pixels, 20)) if leaf_pixels.size else 0.25
    p80 = float(np.percentile(leaf_pixels, 80)) if leaf_pixels.size else 0.75

    high_light = sigmoid(14.0 * (gray - max(0.70, p80)))
    low_light = sigmoid(14.0 * (min(0.32, p20) - gray))
    local_abnormal = normalize01(np.abs(gray - local_mean) + 0.5 * local_std)

    # D_light: illumination degradation/abnormality on visible leaf areas.
    d_light = np.clip(v_pre * (0.42 * high_light + 0.42 * low_light + 0.16 * local_abnormal), 0.0, 1.0)

    # Edge/texture cue for preserving real leaf structure during translation.
    gray_u8 = (gray * 255.0).clip(0, 255).astype(np.uint8)
    sobel_x = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y) / 255.0
    edge_n = robust_normalize01(edge)

    # P_keep: real leaf texture/edge regions that should be structurally kept.
    p_keep = np.clip(v_pre * (1.0 - 0.65 * d_light) * (0.45 + 0.55 * edge_n), 0.0, 1.0)

    # E_edit: leaf areas to be edited by subsequent weather-domain translation.
    e_edit = np.clip(v_pre * d_light, 0.0, 1.0)

    return {
        "M_leaf": m_leaf.astype(np.uint8),
        "V_pre": v_pre.astype(np.float32),
        "D_light": d_light.astype(np.float32),
        "P_keep": p_keep.astype(np.float32),
        "E_edit": e_edit.astype(np.float32),
        "gray": gray.astype(np.float32),
        "edge": edge_n.astype(np.float32),
        "exg_n": cues["exg_n"].astype(np.float32),
        "green_ratio": cues["green_ratio"].astype(np.float32),
        "leaf_score": leaf_score.astype(np.float32),
    }


def _continuous_map_to_u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def colorize_leaf_map(x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Colorize a continuous map on a white background for paper-style visualization."""
    x_u8 = _continuous_map_to_u8(x)
    color_bgr = cv2.applyColorMap(x_u8, cv2.COLORMAP_JET)
    if mask is None:
        mask = x > 0
    mask = mask.astype(bool)
    out = np.full_like(color_bgr, 255)
    out[mask] = color_bgr[mask]
    return out


def save_lvf_maps(
    maps: Dict[str, np.ndarray],
    out_dir: str | Path,
    rel_key: str,
    image_rgb: Optional[np.ndarray] = None,
    save_color: bool = True,
) -> Dict[str, str]:
    """Save LVF maps and return relative paths for CSV/JSON metadata."""
    out_dir = Path(out_dir)
    stem = Path(rel_key).with_suffix("").as_posix()
    saved: Dict[str, str] = {}

    for name in ["M_leaf", "V_pre", "D_light", "P_keep", "E_edit"]:
        map_path = out_dir / name / f"{stem}.png"
        if name == "M_leaf":
            imwrite(map_path, (maps[name] > 0).astype(np.uint8) * 255)
        else:
            imwrite(map_path, _continuous_map_to_u8(maps[name]))
        saved[f"{name}_path"] = str(map_path.relative_to(out_dir)).replace("\\", "/")

        if save_color and name != "M_leaf":
            color_path = out_dir / f"{name}_color" / f"{stem}.png"
            color_bgr = colorize_leaf_map(maps[name], mask=maps["M_leaf"] > 0)
            imwrite(color_path, color_bgr)

    if image_rgb is not None:
        overlay = image_rgb.copy()
        green = np.zeros_like(overlay)
        green[..., 1] = 255
        m = maps["M_leaf"] > 0
        overlay[m] = (0.45 * green[m] + 0.55 * overlay[m]).astype(np.uint8)
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        overlay_path = out_dir / "leaf_overlay" / f"{stem}.jpg"
        imwrite(overlay_path, overlay_bgr)
        saved["overlay_path"] = str(overlay_path.relative_to(out_dir)).replace("\\", "/")

    return saved


def find_lvf_map(map_root: Optional[str | Path], rel_key: str, map_name: str) -> Optional[Path]:
    if map_root is None:
        return None
    root = Path(map_root)
    stem = Path(rel_key).with_suffix("")
    candidates = [
        root / map_name / f"{stem}.png",
        root / map_name / f"{safe_name(str(stem))}.png",
        root / f"{stem}_{map_name}.png",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def read_map(path: Optional[str | Path], image_shape: Tuple[int, int], binary: bool = False) -> Optional[np.ndarray]:
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if img.shape[:2] != image_shape[:2]:
        img = cv2.resize(img, (image_shape[1], image_shape[0]), interpolation=cv2.INTER_NEAREST if binary else cv2.INTER_LINEAR)
    if binary:
        return (img > 0).astype(np.uint8)
    return (img.astype(np.float32) / 255.0).clip(0.0, 1.0)


def load_or_generate_lvf_maps(
    image_rgb: np.ndarray,
    rel_key: str,
    map_root: Optional[str | Path] = None,
    min_leaf_area: int = 128,
    morph_kernel: int = 5,
    local_kernel: int = 31,
) -> Dict[str, np.ndarray]:
    """Load LVF maps if available; otherwise generate them."""
    h, w = image_rgb.shape[:2]
    if map_root is not None:
        loaded: Dict[str, np.ndarray] = {}
        ok = True
        for name in ["M_leaf", "V_pre", "D_light", "P_keep", "E_edit"]:
            path = find_lvf_map(map_root, rel_key, name)
            arr = read_map(path, (h, w), binary=(name == "M_leaf"))
            if arr is None:
                ok = False
                break
            loaded[name] = arr
        if ok:
            generated = generate_lvf_maps(image_rgb, min_leaf_area, morph_kernel, local_kernel)
            generated.update(loaded)
            return generated
    return generate_lvf_maps(image_rgb, min_leaf_area, morph_kernel, local_kernel)


# ---------------------------------------------------------------------------
# LVF-guided feature extraction
# ---------------------------------------------------------------------------

def extract_lvf_features(image_rgb: np.ndarray, maps: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract the six features shown in the TCL-DWR figure.

    Features:
        1. mean_brightness
        2. brightness_std
        3. leaf_contrast
        4. edge_density
        5. texture_entropy
        6. green_ratio_exg
    """
    img = image_rgb.astype(np.float32) / 255.0
    r = img[..., 0]
    g = img[..., 1]
    b = img[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    m_leaf = maps["M_leaf"].astype(bool)
    v_pre = maps["V_pre"].astype(np.float32)

    # Use visible leaf pixels as the valid feature-analysis range.
    valid = m_leaf & (v_pre > 0.15)
    if int(valid.sum()) < 20:
        valid = m_leaf
    if int(valid.sum()) < 20:
        valid = np.ones(gray.shape, dtype=bool)

    y_leaf = gray[valid]

    mean_brightness = float(np.mean(y_leaf))
    brightness_std = float(np.std(y_leaf))
    leaf_contrast = float(np.percentile(y_leaf, 90) - np.percentile(y_leaf, 10))

    gray_u8 = (gray * 255.0).clip(0, 255).astype(np.uint8)
    sobel_x = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y) / 255.0
    edge_leaf = edge[valid]
    edge_thr = float(np.percentile(edge_leaf, 75)) if edge_leaf.size else 0.1
    edge_density = float(np.mean(edge_leaf > max(edge_thr, 0.08))) if edge_leaf.size else 0.0

    # Texture entropy is normalized to [0, 1].
    texture_entropy = _entropy(edge_leaf.clip(0.0, 1.0), bins=32)

    exg = 2.0 * g - r - b
    exg_n = robust_normalize01(exg)
    green_ratio = g / (r + g + b + 1e-6)
    green_ratio_exg = float(np.mean(0.5 * green_ratio[valid] + 0.5 * exg_n[valid]))

    feat = np.asarray(
        [
            mean_brightness,
            brightness_std,
            leaf_contrast,
            edge_density,
            texture_entropy,
            green_ratio_exg,
        ],
        dtype=np.float32,
    )

    stats = {
        "mean_brightness": mean_brightness,
        "brightness_std": brightness_std,
        "leaf_contrast": leaf_contrast,
        "edge_density": edge_density,
        "texture_entropy": texture_entropy,
        "green_ratio_exg": green_ratio_exg,
        "leaf_area_ratio": float(np.mean(m_leaf)),
        "visible_leaf_ratio": float(np.mean(valid)),
        "D_light_mean": float(np.mean(maps["D_light"][m_leaf])) if int(m_leaf.sum()) > 0 else 0.0,
        "P_keep_mean": float(np.mean(maps["P_keep"][m_leaf])) if int(m_leaf.sum()) > 0 else 0.0,
        "E_edit_mean": float(np.mean(maps["E_edit"][m_leaf])) if int(m_leaf.sum()) > 0 else 0.0,
    }
    return feat, stats


def lvf_feature_names() -> List[str]:
    return [
        "mean_brightness",
        "brightness_std",
        "leaf_contrast",
        "edge_density",
        "texture_entropy",
        "green_ratio_exg",
    ]


def route_one_hot(domain: str) -> List[int]:
    route_id = DOMAIN_TO_ROUTE_ID[domain]
    return [1 if i == route_id else 0 for i in range(len(DOMAIN_ORDER))]


def route_embedding(domain: str) -> List[float]:
    """Default open-source embedding for e_r.

    In the paper's downstream network, e_r can be replaced by a trainable
    embedding table. For file exchange, the one-hot route token is used as a
    deterministic embedding.
    """
    return [float(x) for x in route_one_hot(domain)]


def csv_fieldnames() -> List[str]:
    return [
        "image",
        "cluster",
        "weather_domain",
        "route_id",
        "r_sunny",
        "r_cloudy",
        "r_overcast",
        "e_r",
        "mean_brightness",
        "brightness_std",
        "leaf_contrast",
        "edge_density",
        "texture_entropy",
        "green_ratio_exg",
        "leaf_area_ratio",
        "visible_leaf_ratio",
        "D_light_mean",
        "P_keep_mean",
        "E_edit_mean",
        "M_leaf_path",
        "V_pre_path",
        "D_light_path",
        "P_keep_path",
        "E_edit_path",
    ]


def build_csv_row(
    rel_key: str,
    cluster: int,
    domain: str,
    stats: Dict[str, float],
    map_paths: Optional[Dict[str, str]] = None,
) -> Dict[str, str | int]:
    one_hot = route_one_hot(domain)
    row: Dict[str, str | int] = {
        "image": rel_key,
        "cluster": int(cluster),
        "weather_domain": domain,
        "route_id": DOMAIN_TO_ROUTE_ID[domain],
        "r_sunny": one_hot[0],
        "r_cloudy": one_hot[1],
        "r_overcast": one_hot[2],
        "e_r": json.dumps(route_embedding(domain)),
    }
    for key in [
        "mean_brightness",
        "brightness_std",
        "leaf_contrast",
        "edge_density",
        "texture_entropy",
        "green_ratio_exg",
        "leaf_area_ratio",
        "visible_leaf_ratio",
        "D_light_mean",
        "P_keep_mean",
        "E_edit_mean",
    ]:
        row[key] = f"{float(stats.get(key, 0.0)):.6f}"

    map_paths = map_paths or {}
    for name in ["M_leaf", "V_pre", "D_light", "P_keep", "E_edit"]:
        row[f"{name}_path"] = map_paths.get(f"{name}_path", "")
    return row
