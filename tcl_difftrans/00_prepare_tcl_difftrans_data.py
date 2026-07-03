# -*- coding: utf-8 -*-
"""Step 00: Prepare TCL-DiffTrans training and inference metadata from TCL-DWR outputs.

Inputs:
    - image_dir: original 416 x 416 UAV patches
    - routing_csv: routing_labels.csv produced by TCL-DWR
    - lvf_map_dir: LVF maps from TCL-DWR, with subfolders
          M_leaf/, V_pre/, P_keep/, E_edit/

Outputs:
    - cloudy_train.csv: target-domain cloudy prior bank I_c
    - translate_sources.csv: source-domain I_s and I_o for TCL-DiffTrans inference
    - summary.json

This script does not modify the original dataset. It only builds open-source-friendly
CSV metadata that can be used directly by the training and translation scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tcl_difftrans_utils import (
    DEFAULT_PROMPT,
    DOMAIN_TO_ROUTE_ID,
    copy_image,
    read_csv,
    relative_image_key,
    resolve_map_path,
    route_token_to_text,
    safe_name,
    write_csv,
    write_json,
)


FIELDNAMES = [
    "image_rel",
    "image_path",
    "domain",
    "prompt",
    "route_id",
    "route_token",
    "M_leaf_path",
    "V_pre_path",
    "P_keep_path",
    "E_edit_path",
    "strength",
]



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare TCL-DiffTrans CSV metadata from TCL-DWR outputs.")
    parser.add_argument("--image_dir", required=True, help="Root directory of original cropped image patches.")
    parser.add_argument("--routing_csv", required=True, help="routing_labels.csv produced by TCL-DWR.")
    parser.add_argument("--lvf_map_dir", required=True, help="LVF map directory from TCL-DWR.")
    parser.add_argument("--out_dir", required=True, help="Output directory for TCL-DiffTrans CSV metadata.")
    parser.add_argument("--cloudy_prompt", default=DEFAULT_PROMPT, help="Prompt used for cloudy-domain prior learning.")
    parser.add_argument("--sunny_strength", type=float, default=0.35, help="Default img2img strength for sunny -> cloudy translation.")
    parser.add_argument("--overcast_strength", type=float, default=0.42, help="Default img2img strength for overcast -> cloudy translation.")
    parser.add_argument("--copy_to", default=None, help="Optional staging root to copy I_C, I_S, and I_O images.")
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    image_root = Path(args.image_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = read_csv(args.routing_csv)
    cloudy_rows = []
    translate_rows = []
    counts = {"sunny": 0, "cloudy": 0, "overcast": 0}

    for row in rows:
        # Compatible with both TCL-DWR open-source CSV and older routing CSVs.
        domain_raw = row.get("domain") or row.get("weather_domain") or row.get("label") or ""
        domain = domain_raw.strip().lower()
        mapping = {
            "strong light": "sunny",
            "strong_light": "sunny",
            "s": "sunny",
            "sunny": "sunny",
            "cloudy": "cloudy",
            "c": "cloudy",
            "overcast": "overcast",
            "o": "overcast",
        }
        domain = mapping.get(domain, domain)
        if domain not in counts:
            continue

        rel = row.get("image_rel") or row.get("image") or ""
        img_path = image_root / rel
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image for row: {img_path}")

        m_leaf_path = resolve_map_path(args.lvf_map_dir, "M_leaf", rel)
        v_pre_path = resolve_map_path(args.lvf_map_dir, "V_pre", rel)
        p_keep_path = resolve_map_path(args.lvf_map_dir, "P_keep", rel)
        e_edit_path = resolve_map_path(args.lvf_map_dir, "E_edit", rel)
        for p in [m_leaf_path, v_pre_path, p_keep_path, e_edit_path]:
            if not p.exists():
                raise FileNotFoundError(f"Missing LVF map: {p}")

        base = {
            "image_rel": rel,
            "image_path": str(img_path.resolve()),
            "domain": domain,
            "prompt": args.cloudy_prompt,
            "route_id": DOMAIN_TO_ROUTE_ID[domain],
            "route_token": route_token_to_text(domain),
            "M_leaf_path": str(m_leaf_path.resolve()),
            "V_pre_path": str(v_pre_path.resolve()),
            "P_keep_path": str(p_keep_path.resolve()),
            "E_edit_path": str(e_edit_path.resolve()),
            "strength": args.sunny_strength if domain == "sunny" else args.overcast_strength,
        }

        counts[domain] += 1
        if domain == "cloudy":
            base["strength"] = 0.0
            cloudy_rows.append(base)
        else:
            translate_rows.append(base)

        if args.copy_to:
            split_dir = {"cloudy": "I_C", "sunny": "I_S", "overcast": "I_O"}[domain]
            dst = Path(args.copy_to) / split_dir / safe_name(rel)
            copy_image(img_path, dst)

    cloudy_csv = out_root / "cloudy_train.csv"
    source_csv = out_root / "translate_sources.csv"
    write_csv(cloudy_csv, cloudy_rows, FIELDNAMES)
    write_csv(source_csv, translate_rows, FIELDNAMES)

    summary = {
        "cloudy_train_csv": str(cloudy_csv.resolve()),
        "translate_sources_csv": str(source_csv.resolve()),
        "num_cloudy_train": len(cloudy_rows),
        "num_translate_sources": len(translate_rows),
        "counts_by_domain": counts,
        "prompt": args.cloudy_prompt,
        "sunny_strength": args.sunny_strength,
        "overcast_strength": args.overcast_strength,
    }
    write_json(out_root / "summary.json", summary)

    print("TCL-DiffTrans data preparation completed.")
    print(f"  Cloudy prior bank: {len(cloudy_rows)} images -> {cloudy_csv}")
    print(f"  Source-domain translations: {len(translate_rows)} images -> {source_csv}")
    if args.copy_to:
        print(f"  Routed image copies saved to: {args.copy_to}")


if __name__ == "__main__":
    main()
