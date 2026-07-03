# -*- coding: utf-8 -*-
"""Step 04: Stage TCL-DWR outputs and call route-specific TCL-DiffTrans inference.

This script does not implement a diffusion model. It prepares the routed folders
and calls user-provided external inference commands for sunny->cloudy and
overcast->cloudy translation. Cloudy images are copied directly as I_C.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, List

from tcl_dwr_utils import safe_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply route-specific TCL-DiffTrans inference commands.")
    parser.add_argument("--image_dir", required=True, help="Input image directory.")
    parser.add_argument("--routing_csv", required=True, help="routing CSV from TCL-DWR.")
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument("--sunny_cmd", default="", help="External command for sunny-to-cloudy inference.")
    parser.add_argument("--overcast_cmd", default="", help="External command for overcast-to-cloudy inference.")
    parser.add_argument("--command_help", action="store_true", help="Print command-template placeholders and exit.")
    return parser.parse_args()


def read_groups(csv_path: str | Path) -> DefaultDict[str, List[str]]:
    groups: DefaultDict[str, List[str]] = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row["weather_domain"]].append(row["image"])
    return groups


def stage_images(paths: List[str], image_root: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in paths:
        src = image_root / rel
        if not src.exists():
            print(f"Warning: missing image: {src}")
            continue
        shutil.copy2(src, out_dir / safe_name(rel))


def run_cmd(template: str, input_dir: Path, output_dir: Path, route: str) -> None:
    if not template:
        print(f"No {route} command was provided.")
        print(f"  Staged input: {input_dir}")
        print(f"  Expected output: {output_dir}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = template.format(input_dir=str(input_dir), output_dir=str(output_dir), route=route)
    print(f"Running {route}: {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def main() -> None:
    args = parse_args()
    if args.command_help:
        print("Use these placeholders in command templates:")
        print("  {input_dir}  : staged route-specific input folder")
        print("  {output_dir} : route-specific output folder")
        print("  {route}      : route name, sunny2cloudy or overcast2cloudy")
        print("Example:")
        print("  --sunny_cmd \"python infer.py --input {input_dir} --output {output_dir} --route {route}\"")
        return

    image_root = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    stage_root = out_dir / "_staged_by_tcl_dwr"
    result_root = out_dir / "TC_images"

    groups = read_groups(args.routing_csv)

    sunny_stage = stage_root / "I_S"
    overcast_stage = stage_root / "I_O"
    cloudy_out = result_root / "I_C_pass"

    stage_images(groups["sunny"], image_root, sunny_stage)
    stage_images(groups["overcast"], image_root, overcast_stage)
    stage_images(groups["cloudy"], image_root, cloudy_out)

    run_cmd(args.sunny_cmd, sunny_stage, result_root / "sunny2cloudy", "sunny2cloudy")
    run_cmd(args.overcast_cmd, overcast_stage, result_root / "overcast2cloudy", "overcast2cloudy")

    print("TCL-DiffTrans staging summary:")
    print(f"  sunny images:    {len(groups['sunny'])}")
    print(f"  cloudy images:   {len(groups['cloudy'])}")
    print(f"  overcast images: {len(groups['overcast'])}")
    print(f"Output root: {result_root}")


if __name__ == "__main__":
    main()
