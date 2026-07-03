# TCL-DWR: Tea Canopy Leaf-guided Dynamic Weather Router

This repository provides an open-source implementation of **TCL-DWR**, the weather-domain routing module used for UAV tea leaf image preprocessing.

The implemented pipeline follows the paper figure:

```text
input UAV images
    -> pre-LVF: leaf region extraction
       -> M_leaf, V_pre, D_light, P_keep, E_edit
    -> LVF-guided feature extraction
       -> mean brightness, brightness std, leaf contrast,
          edge density, texture entropy, green ratio/ExG
    -> unsupervised weather routing
       -> K-means (K=3)
       -> sunny / cloudy / overcast route token r
    -> routing outputs
       -> I_S, I_C, I_O and {e_r, M_leaf, V_pre, P_keep, E_edit}
```

## Route definition

| Weather domain | Route token `r` | Output folder | Meaning |
|---|---:|---|---|
| `sunny` | `[1, 0, 0]` | `I_S` | strong-light / high-illumination UAV patches |
| `cloudy` | `[0, 1, 0]` | `I_C` | target diffuse cloudy-domain patches |
| `overcast` | `[0, 0, 1]` | `I_O` | weak-light / overcast UAV patches |

The exported `e_r` is a deterministic one-hot embedding by default. In downstream diffusion or detection models, it can be replaced with a trainable embedding table.

## Installation

```bash
pip install -r requirements.txt
```

## File structure

```text
TCL_DWR_open_source/
├── 00_generate_lvf_maps.py
├── 01_calibrate_tcl_dwr.py
├── 02_infer_tcl_dwr.py
├── 03_build_tcl_difftrans_splits.py
├── 04_apply_tcl_difftrans.py
├── tcl_dwr_utils.py
├── requirements.txt
├── LICENSE
└── README.md
```

## Step 00. Generate LVF maps

```bash
python 00_generate_lvf_maps.py \
  --image_dir ./patches_416 \
  --out_dir ./lvf_maps
```

This step generates:

```text
lvf_maps/
├── M_leaf/
├── V_pre/
├── D_light/
├── P_keep/
├── E_edit/
├── V_pre_color/
├── D_light_color/
├── P_keep_color/
├── E_edit_color/
└── leaf_overlay/
```

## Step 01. Calibrate TCL-DWR by K-means

```bash
python 01_calibrate_tcl_dwr.py \
  --image_dir ./patches_416 \
  --map_dir ./lvf_maps \
  --out_dir ./tcl_dwr_calibration \
  --copy_to ./routed_images
```

This step generates:

```text
tcl_dwr_calibration/
├── routing_labels.csv
├── router_state.pkl
└── route_tokens.json

routed_images/
├── I_S/
├── I_C/
└── I_O/
```

`routing_labels.csv` contains image paths, weather-domain labels, one-hot route tokens, `e_r`, six LVF-guided features, and LVF map paths.

## Step 02. Fixed-router inference on new patches

```bash
python 02_infer_tcl_dwr.py \
  --image_dir ./new_patches_416 \
  --router_state ./tcl_dwr_calibration/router_state.pkl \
  --out_csv ./new_routing.csv \
  --out_map_dir ./new_lvf_maps \
  --copy_to ./new_routed_images
```

## Step 03. Build TCL-DiffTrans training splits

```bash
python 03_build_tcl_difftrans_splits.py \
  --image_dir ./patches_416 \
  --routing_csv ./tcl_dwr_calibration/routing_labels.csv \
  --out_root ./tcl_difftrans_data
```

This creates:

```text
tcl_difftrans_data/
├── sunny2cloudy/trainA
├── sunny2cloudy/trainB
├── overcast2cloudy/trainA
├── overcast2cloudy/trainB
└── cloudy_prior_bank
```

## Step 04. Apply route-specific TCL-DiffTrans inference

This script only stages routed images and calls external inference commands. It does not include the diffusion model itself.

```bash
python 04_apply_tcl_difftrans.py \
  --image_dir ./new_patches_416 \
  --routing_csv ./new_routing.csv \
  --out_dir ./tcl_difftrans_outputs \
  --sunny_cmd "python infer.py --input {input_dir} --output {output_dir} --route {route}" \
  --overcast_cmd "python infer.py --input {input_dir} --output {output_dir} --route {route}"
```

## Notes for manuscript consistency

- Use **TCL-DWR** instead of "dynamic illumination router" when referring to this module.
- Use **sunny / cloudy / overcast** instead of "strong light / cloudy / overcast" in the open-source implementation.
- Use **M_leaf**, **V_pre**, **D_light**, **P_keep**, and **E_edit** as the map names.
- The router is an unsupervised, fixed preprocessing module and does not participate in downstream gradient updates.

## Citation

If this code is useful, please cite the corresponding paper after publication.
