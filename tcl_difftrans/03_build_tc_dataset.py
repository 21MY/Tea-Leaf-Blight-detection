# -*- coding: utf-8 -*-
"""Step 03: Construct the final TC-image dataset D_t.

According to Algorithm 1:
    - C-images remain as the target cloudy domain;
    - S-images and O-images are translated into TC-images by TCL-DiffTrans;
    - the final TC-image dataset D_t is formed by combining the translated images.

For convenience, this script also keeps a pass-through copy of the original cloudy
images, which can be used together with translated TC-images in subsequent DBFNet
training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tcl_difftrans_utils import copy_image, read_csv, safe_name, write_csv



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the final TC-image dataset for downstream DBFNet training.")
    parser.add_argument("--cloudy_csv", required=True, help="cloudy_train.csv from 00_prepare_tcl_difftrans_data.py")
    parser.add_argument("--translation_csv", required=True, help="translation_outputs.csv from 02_translate_to_cloudy.py")
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cloudy_rows = read_csv(args.cloudy_csv)
    trans_rows = read_csv(args.translation_csv)

    merged_rows = []

    cloudy_out = out_dir / "cloudy_pass"
    cloudy_out.mkdir(parents=True, exist_ok=True)
    for row in cloudy_rows:
        src = Path(row["image_path"])
        dst = cloudy_out / safe_name(row["image_rel"])
        copy_image(src, dst)
        merged_rows.append(
            {
                "image_rel": row["image_rel"],
                "source_type": "cloudy_pass",
                "output_path": str(dst.resolve()),
                "domain": "cloudy",
            }
        )

    translate_out = out_dir / "translated_tc"
    translate_out.mkdir(parents=True, exist_ok=True)
    for row in trans_rows:
        src = Path(row["output_path"])
        dst = translate_out / safe_name(row["image_rel"])
        copy_image(src, dst)
        merged_rows.append(
            {
                "image_rel": row["image_rel"],
                "source_type": "translated_tc",
                "output_path": str(dst.resolve()),
                "domain": row["domain"],
            }
        )

    write_csv(
        out_dir / "tc_dataset.csv",
        merged_rows,
        fieldnames=["image_rel", "source_type", "output_path", "domain"],
    )
    print(f"TC-image dataset created at: {out_dir}")
    print(f"  Cloudy pass-through images: {len(cloudy_rows)}")
    print(f"  Translated TC-images: {len(trans_rows)}")
    print(f"  Total D_t size: {len(merged_rows)}")


if __name__ == "__main__":
    main()
