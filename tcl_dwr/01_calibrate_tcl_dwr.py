# -*- coding: utf-8 -*-
"""Step 01: Calibrate TCL-DWR by unsupervised K-means routing.

The six LVF-guided features follow the paper figure:
    mean brightness, brightness std, leaf contrast, edge density,
    texture entropy, and green ratio/ExG.

K-means produces three weather-domain routes:
    sunny    -> [1, 0, 0]
    cloudy   -> [0, 1, 0]
    overcast -> [0, 0, 1]
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from tcl_dwr_utils import (
    DOMAIN_ORDER,
    DOMAIN_TO_OUTPUT_DIR,
    build_csv_row,
    copy_image,
    csv_fieldnames,
    extract_lvf_features,
    generate_lvf_maps,
    list_images,
    load_or_generate_lvf_maps,
    lvf_feature_names,
    read_image_rgb,
    relative_image_key,
    safe_name,
    save_lvf_maps,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate TCL-DWR with K-means on LVF-guided features.")
    parser.add_argument("--image_dir", required=True, help="Input directory containing 416 x 416 UAV image patches.")
    parser.add_argument("--map_dir", default=None, help="Existing LVF map directory from 00_generate_lvf_maps.py.")
    parser.add_argument("--out_dir", required=True, help="Output directory for router_state.pkl and routing_labels.csv.")
    parser.add_argument("--k", type=int, default=3, help="Number of weather-domain clusters. Keep 3 for TCL-DWR.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_maps", action="store_true", help="Save generated LVF maps under out_dir/lvf_maps when map_dir is not provided.")
    parser.add_argument("--copy_to", default=None, help="Optional directory to copy routed images into I_S, I_C, and I_O folders.")
    parser.add_argument("--min_leaf_area", type=int, default=128)
    parser.add_argument("--morph_kernel", type=int, default=5)
    parser.add_argument("--local_kernel", type=int, default=31)
    return parser.parse_args()


def semantic_mapping(cluster_stats: Dict[int, Dict[str, float]]) -> Dict[int, str]:
    """Map K-means cluster ids to sunny/cloudy/overcast labels.

    sunny:    high brightness and stronger local contrast/edges.
    overcast: low brightness and weak texture/contrast.
    cloudy:   the remaining diffuse-normal weather domain.
    """
    cluster_ids = sorted(cluster_stats.keys())
    if len(cluster_ids) != 3:
        raise ValueError("TCL-DWR expects exactly three clusters: sunny, cloudy, and overcast.")

    sunny_scores = {}
    overcast_scores = {}
    for cid in cluster_ids:
        s = cluster_stats[cid]
        sunny_scores[cid] = (
            1.00 * s["mean_brightness"]
            + 0.35 * s["brightness_std"]
            + 0.35 * s["leaf_contrast"]
            + 0.15 * s["edge_density"]
        )
        overcast_scores[cid] = (
            1.00 * (1.0 - s["mean_brightness"])
            + 0.30 * (1.0 - s["leaf_contrast"])
            + 0.20 * (1.0 - s["edge_density"])
        )

    sunny_id = max(cluster_ids, key=lambda c: sunny_scores[c])
    remaining = [c for c in cluster_ids if c != sunny_id]
    overcast_id = max(remaining, key=lambda c: overcast_scores[c])
    cloudy_id = [c for c in cluster_ids if c not in {sunny_id, overcast_id}][0]

    return {int(sunny_id): "sunny", int(cloudy_id): "cloudy", int(overcast_id): "overcast"}


def main() -> None:
    args = parse_args()
    if args.k != 3:
        raise ValueError("The paper figure uses K-means with K=3. Please keep --k 3.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_map_dir = out_dir / "lvf_maps"

    image_root = Path(args.image_dir)
    images = list_images(image_root)
    if not images:
        raise RuntimeError(f"No images found in: {image_root}")

    feats = []
    stats_rows = []
    image_keys = []
    map_path_rows = []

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

        if args.save_maps or args.map_dir is None:
            map_paths = save_lvf_maps(maps, generated_map_dir, rel_key, image_rgb=image_rgb, save_color=True)
        else:
            map_paths = {
                "M_leaf_path": f"M_leaf/{Path(rel_key).with_suffix('.png')}",
                "V_pre_path": f"V_pre/{Path(rel_key).with_suffix('.png')}",
                "D_light_path": f"D_light/{Path(rel_key).with_suffix('.png')}",
                "P_keep_path": f"P_keep/{Path(rel_key).with_suffix('.png')}",
                "E_edit_path": f"E_edit/{Path(rel_key).with_suffix('.png')}",
            }

        feats.append(feat)
        stats_rows.append(stats)
        image_keys.append(rel_key)
        map_path_rows.append(map_paths)

        if idx % 200 == 0 or idx == len(images):
            print(f"[{idx}/{len(images)}] LVF features extracted")

    X = np.stack(feats, axis=0).astype(np.float32)
    scaler = StandardScaler()
    Xn = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, n_init=20, random_state=args.seed)
    clusters = kmeans.fit_predict(Xn)

    cluster_stats: Dict[int, Dict[str, float]] = {}
    for cid in range(3):
        idxs = np.where(clusters == cid)[0]
        if len(idxs) == 0:
            raise RuntimeError(f"Empty cluster found: {cid}")
        cluster_stats[int(cid)] = {
            name: float(np.mean([stats_rows[i][name] for i in idxs]))
            for name in lvf_feature_names()
        }
        cluster_stats[int(cid)]["count"] = int(len(idxs))

    mapping = semantic_mapping(cluster_stats)

    rows = []
    for img_path, rel_key, cid, stats, map_paths in zip(images, image_keys, clusters, stats_rows, map_path_rows):
        domain = mapping[int(cid)]
        rows.append(build_csv_row(rel_key, int(cid), domain, stats, map_paths))

        if args.copy_to:
            dst = Path(args.copy_to) / DOMAIN_TO_OUTPUT_DIR[domain] / safe_name(rel_key)
            copy_image(img_path, dst)

    csv_path = out_dir / "routing_labels.csv"
    write_csv(csv_path, rows, csv_fieldnames())

    state = {
        "model_name": "TCL-DWR",
        "domain_order": DOMAIN_ORDER,
        "feature_names": lvf_feature_names(),
        "scaler": scaler,
        "kmeans": kmeans,
        "mapping": mapping,
        "cluster_stats": cluster_stats,
        "route_embedding": "one_hot",
    }
    state_path = out_dir / "router_state.pkl"
    with open(state_path, "wb") as f:
        pickle.dump(state, f)

    token_info = {
        "sunny": {"route_id": 0, "r": [1, 0, 0], "output_folder": "I_S"},
        "cloudy": {"route_id": 1, "r": [0, 1, 0], "output_folder": "I_C"},
        "overcast": {"route_id": 2, "r": [0, 0, 1], "output_folder": "I_O"},
    }
    write_json(out_dir / "route_tokens.json", token_info)

    print("Cluster statistics and semantic mapping:")
    for cid in sorted(cluster_stats):
        print(f"  cluster={cid} -> {mapping[cid]}, stats={cluster_stats[cid]}")
    print(f"Saved routing CSV: {csv_path}")
    print(f"Saved router state: {state_path}")
    if args.copy_to:
        print(f"Copied routed images to: {args.copy_to}")


if __name__ == "__main__":
    main()
