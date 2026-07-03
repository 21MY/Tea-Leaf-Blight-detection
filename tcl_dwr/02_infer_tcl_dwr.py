# -*- coding: utf-8 -*-
"""Step 02: Apply the fixed TCL-DWR router to new UAV patches."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from tcl_dwr_utils import (
    DOMAIN_TO_OUTPUT_DIR,
    build_csv_row,
    copy_image,
    csv_fieldnames,
    extract_lvf_features,
    list_images,
    load_or_generate_lvf_maps,
    read_image_rgb,
    relative_image_key,
    safe_name,
    save_lvf_maps,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed TCL-DWR inference on new UAV patches.")
    parser.add_argument("--image_dir", required=True, help="Input directory containing 416 x 416 UAV image patches.")
    parser.add_argument("--router_state", required=True, help="router_state.pkl from 01_calibrate_tcl_dwr.py.")
    parser.add_argument("--map_dir", default=None, help="Existing LVF map directory. If omitted, maps are generated online.")
    parser.add_argument("--out_csv", required=True, help="Output routing CSV.")
    parser.add_argument("--out_map_dir", default=None, help="Optional output directory for generated LVF maps.")
    parser.add_argument("--copy_to", default=None, help="Optional directory to copy routed images into I_S, I_C, and I_O folders.")
    parser.add_argument("--min_leaf_area", type=int, default=128)
    parser.add_argument("--morph_kernel", type=int, default=5)
    parser.add_argument("--local_kernel", type=int, default=31)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.router_state, "rb") as f:
        state = pickle.load(f)

    image_root = Path(args.image_dir)
    images = list_images(image_root)
    if not images:
        raise RuntimeError(f"No images found in: {image_root}")

    rows = []
    for idx, img_path in enumerate(images, 1):
        image_rgb = read_image_rgb(img_path)
        rel_key = relative_image_key(img_path, image_root)

        maps = load_or_generate_lvf_maps(
            image_rgb,
            rel_key=rel_key,
            map_root=args.map_dir,
            min_leaf_area=args.min_leaf_area,
            morph_kernel=args.morph_kernel,
            local_kernel=args.local_kernel,
        )
        feat, stats = extract_lvf_features(image_rgb, maps)
        x = state["scaler"].transform(np.asarray([feat], dtype=np.float32))
        cluster = int(state["kmeans"].predict(x)[0])
        domain = state["mapping"][cluster]

        map_paths = {}
        if args.out_map_dir:
            map_paths = save_lvf_maps(maps, args.out_map_dir, rel_key, image_rgb=image_rgb, save_color=True)
        elif args.map_dir:
            for name in ["M_leaf", "V_pre", "D_light", "P_keep", "E_edit"]:
                map_paths[f"{name}_path"] = f"{name}/{Path(rel_key).with_suffix('.png')}"

        rows.append(build_csv_row(rel_key, cluster, domain, stats, map_paths))

        if args.copy_to:
            dst = Path(args.copy_to) / DOMAIN_TO_OUTPUT_DIR[domain] / safe_name(rel_key)
            copy_image(img_path, dst)

        if idx % 200 == 0 or idx == len(images):
            print(f"[{idx}/{len(images)}] routed")

    write_csv(args.out_csv, rows, csv_fieldnames())
    print(f"Saved routing CSV: {args.out_csv}")
    if args.out_map_dir:
        print(f"Saved LVF maps to: {args.out_map_dir}")
    if args.copy_to:
        print(f"Copied routed images to: {args.copy_to}")


if __name__ == "__main__":
    main()
