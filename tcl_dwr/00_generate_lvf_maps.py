# -*- coding: utf-8 -*-
"""Step 00: Generate pre-LVF maps for TCL-DWR.

Outputs for each UAV patch:
    M_leaf  : binary tea canopy leaf mask
    V_pre   : leaf visibility field
    D_light : light degradation / illumination abnormality map
    P_keep  : structure preservation map
    E_edit  : illumination editing map
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tcl_dwr_utils import (
    generate_lvf_maps,
    list_images,
    read_image_rgb,
    relative_image_key,
    save_lvf_maps,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate M_leaf, V_pre, D_light, P_keep, and E_edit for TCL-DWR.")
    parser.add_argument("--image_dir", required=True, help="Input directory containing 416 x 416 UAV image patches.")
    parser.add_argument("--out_dir", required=True, help="Output directory for LVF maps.")
    parser.add_argument("--min_leaf_area", type=int, default=128, help="Minimum connected leaf component area.")
    parser.add_argument("--morph_kernel", type=int, default=5, help="Morphological kernel size for M_leaf.")
    parser.add_argument("--local_kernel", type=int, default=31, help="Local kernel size for illumination abnormality estimation.")
    parser.add_argument("--no_color", action="store_true", help="Do not save colorized map visualizations.")
    parser.add_argument("--no_overlay", action="store_true", help="Do not save M_leaf overlays on the original images.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_root = Path(args.image_dir)
    images = list_images(image_root)
    if not images:
        raise RuntimeError(f"No images found in: {image_root}")

    for idx, img_path in enumerate(images, 1):
        image_rgb = read_image_rgb(img_path)
        rel_key = relative_image_key(img_path, image_root)
        maps = generate_lvf_maps(
            image_rgb,
            min_leaf_area=args.min_leaf_area,
            morph_kernel=args.morph_kernel,
            local_kernel=args.local_kernel,
        )
        save_lvf_maps(
            maps,
            out_dir=args.out_dir,
            rel_key=rel_key,
            image_rgb=None if args.no_overlay else image_rgb,
            save_color=not args.no_color,
        )

        if idx % 200 == 0 or idx == len(images):
            print(f"[{idx}/{len(images)}] LVF maps generated")

    print(f"Done. LVF maps saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
