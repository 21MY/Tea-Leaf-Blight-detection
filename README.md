# TCL-DWR + TCL-DiffTrans

Open-source implementation of the cross-weather UAV tea disease image preprocessing pipeline.

This repository combines two modules:

1. **TCL-DWR**: Tea Canopy Leaf-guided Dynamic Weather Router  
   Routes cropped UAV patches into `sunny`, `cloudy`, and `overcast` domains using leaf-region-aware features.

2. **TCL-DiffTrans**: Tea Canopy Leaf-guided Diffusion Translation  
   Learns a cloudy-weather LoRA adapter on `I_C` images and translates `I_S` / `I_O` images into cloudy-domain **TC-images**.

The final output can be used as the translated cloudy-domain dataset for downstream DBFNet training.

---

## Repository structure

```text
TCL_TLB_CrossWeather_open_source/
├── tcl_dwr/
│   ├── 00_generate_lvf_maps.py
│   ├── 01_calibrate_tcl_dwr.py
│   ├── 02_infer_tcl_dwr.py
│   ├── 03_build_tcl_difftrans_splits.py
│   ├── 04_apply_tcl_difftrans.py
│   └── tcl_dwr_utils.py
├── tcl_difftrans/
│   ├── 00_prepare_tcl_difftrans_data.py
│   ├── 01_train_tcl_difftrans.py
│   ├── 02_translate_to_cloudy.py
│   ├── 03_build_tc_dataset.py
│   ├── tcl_difftrans_model.py
│   └── tcl_difftrans_utils.py
├── scripts/
│   ├── train.sh
│   └── infer.sh
├── configs/
│   └── default_config.sh
├── docs/
│   ├── README_TCL_DWR.md
│   ├── README_TCL_DiffTrans.md
│   ├── CHANGES_TCL_DWR.md
│   └── CHANGES_TCL_DIFFTRANS.md
├── environment.yml
├── requirements.txt
├── train.sh
├── infer.sh
├── LICENSE
└── README.md
```

---

## Installation

### Option A: conda environment

```bash
conda env create -f environment.yml
conda activate tcl_crossweather
```

### Option B: pip

```bash
conda create -n tcl_crossweather python=3.10 -y
conda activate tcl_crossweather
pip install -r requirements.txt
```

For CUDA environments, install the PyTorch version matching your server before installing the remaining packages.

---

## Data preparation

Place cropped UAV patches in one folder, for example:

```text
data/patches_416/
├── image_000001.jpg
├── image_000002.jpg
└── ...
```

Recommended patch size: `416 × 416`.

---

## One-command training workflow

Edit paths in `configs/default_config.sh`, or override them in the command line.

```bash
IMAGE_DIR=/path/to/patches_416 \
WORK_DIR=/path/to/work_dirs/tcl_crossweather \
bash train.sh
```

The training script runs the full pipeline:

```text
UAV patches
  -> TCL-DWR LVF maps: M_leaf, V_pre, D_light, P_keep, E_edit
  -> K-means weather routing: I_S, I_C, I_O
  -> TCL-DiffTrans metadata
  -> cloudy-weather LoRA training on I_C
  -> S/O to cloudy translation
  -> final TC-image dataset D_t
```

Final output:

```text
${WORK_DIR}/tc_dataset/
├── cloudy_pass/
├── translated_tc/
└── tc_dataset.csv
```

---

## One-command inference workflow

After training, use the fixed TCL-DWR router and TCL-DiffTrans checkpoint on new UAV patches:

```bash
INFER_IMAGE_DIR=/path/to/new_patches_416 \
WORK_DIR=/path/to/work_dirs/tcl_crossweather \
bash infer.sh
```

The inference script uses:

```text
${WORK_DIR}/tcl_dwr/router_state.pkl
${WORK_DIR}/tcl_difftrans_ckpt/tcl_difftrans_final.pth
```

Inference outputs:

```text
${WORK_DIR}/inference/
├── lvf_maps/
├── routed_images/
├── tcl_difftrans_data/
├── tc_images/
└── tc_dataset/
```

---

## Important configuration variables

All variables are defined in `configs/default_config.sh` and can be overridden from the command line.

| Variable | Meaning |
|---|---|
| `IMAGE_DIR` | Training image patch directory |
| `WORK_DIR` | Working directory for all outputs |
| `PRETRAINED_MODEL` | Stable Diffusion base model |
| `CLOUDY_PROMPT` | Prompt used for cloudy-domain prior learning |
| `IMAGE_SIZE` | Input resolution for diffusion training/inference |
| `TRAIN_BATCH_SIZE` | Diffusion training batch size |
| `EPOCHS` | Number of TCL-DiffTrans training epochs |
| `LR` | Learning rate |
| `LORA_RANK` | LoRA rank |
| `LORA_ALPHA` | LoRA alpha |
| `SUNNY_STRENGTH` | Translation strength for sunny-to-cloudy |
| `OVERCAST_STRENGTH` | Translation strength for overcast-to-cloudy |

---

## Core design

### TCL-DWR

TCL-DWR extracts tea canopy leaf regions and computes six LVF-guided features:

- mean brightness
- brightness std
- leaf contrast
- edge density
- texture entropy
- green ratio / ExG

K-means routes images into:

- `sunny`: `[1, 0, 0]`
- `cloudy`: `[0, 1, 0]`
- `overcast`: `[0, 0, 1]`

### TCL-DiffTrans

TCL-DiffTrans uses a frozen Stable Diffusion backbone and trains only:

- cloudy-weather LoRA adapter
- route token encoder
- LVF condition encoder

LoRA is inserted into the U-Net attention layers:

- query projection
- value projection
- output projection

The key projection remains frozen.

The training loss is:

```text
L_total = L_diff + λ1 L_rec + λ2 L_keep + λ3 L_edit
```

where:

- `L_diff`: diffusion denoising loss
- `L_rec`: leaf reconstruction loss on `M_leaf`
- `L_keep`: structure preservation loss on `P_keep`
- `L_edit`: weather editing loss on `E_edit`

---

## Notes before GitHub release

1. Replace the copyright placeholder in `LICENSE`:

```text
Copyright (c) [Your Name or Institution]
```

2. Add sample images only if they are permitted for public release.
3. Do not upload private model checkpoints or unpublished datasets unless they are cleared for release.
4. The current code is a clean open-source research baseline aligned with the paper mechanism. It is not claimed to be a byte-for-byte copy of a private experimental codebase.

---

## Citation

Please cite the corresponding paper when using this code.
