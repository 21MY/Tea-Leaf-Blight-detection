# TCL-DiffTrans Open-Source Baseline

This repository provides an open-source implementation of **TCL-DiffTrans** (**T**ea **C**anopy **L**eaf-guided **Diff**usion **Trans**lation), designed for cross-weather generative translation of UAV tea images.

The code follows the paper description in Section **2.4.2 TCL-DiffTrans model**:

- **source domain inputs**: `I_S` (sunny) and `I_O` (overcast)
- **target cloudy prior bank**: `I_C` (cloudy)
- **base model**: frozen **Stable Diffusion**
- **trainable part**: a **cloudy-weather LoRA adapter** inserted into the **query**, **value**, and **output** projections of the U-Net attention layers; the **key** projection remains frozen
- **extra conditions**:
  - text prompt
  - weather routing token `r`
  - LVF conditions from TCL-DWR: `M_leaf`, `V_pre`, `P_keep`, `E_edit`
- **output**: translated **TC-images** in the cloudy domain

This package is meant to be a **practical and reproducible research baseline**. It is not claimed to be the exact private training code used in the manuscript.

---

## 1. Repository contents

```text
TCL_DiffTrans_open_source/
├── 00_prepare_tcl_difftrans_data.py
├── 01_train_tcl_difftrans.py
├── 02_translate_to_cloudy.py
├── 03_build_tc_dataset.py
├── tcl_difftrans_model.py
├── tcl_difftrans_utils.py
├── requirements.txt
├── LICENSE
├── CHANGES_FROM_ORIGINAL.md
└── README.md
```

### File summary

- **00_prepare_tcl_difftrans_data.py**  
  Build `cloudy_train.csv` and `translate_sources.csv` from TCL-DWR outputs.

- **01_train_tcl_difftrans.py**  
  Train the cloudy-weather LoRA adapter using the cloudy prior bank `I_C`.

- **02_translate_to_cloudy.py**  
  Translate `I_S` and `I_O` into cloudy-domain `TC-images`.

- **03_build_tc_dataset.py**  
  Construct the final `D_t` dataset by combining translated images and cloudy pass-through images.

- **tcl_difftrans_model.py**  
  Core model components: route token encoder, LVF condition encoder, and LoRA setup.

- **tcl_difftrans_utils.py**  
  Shared utilities: dataset loading, LVF map handling, loss definitions, and checkpoint helpers.

---

## 2. Required inputs from TCL-DWR

Before using this repository, you should first run **TCL-DWR** and obtain:

1. `routing_labels.csv`
2. LVF map folders:
   - `M_leaf/`
   - `V_pre/`
   - `P_keep/`
   - `E_edit/`

These are the outputs of the `2.4.1 TCL-DWR model` stage.

---

## 3. Installation

```bash
conda create -n tcl_difftrans python=3.10 -y
conda activate tcl_difftrans
pip install -r requirements.txt
```

Recommended GPU environment:

- PyTorch with CUDA
- diffusers
- transformers
- peft
- accelerate

---

## 4. Workflow

### Step 0. Prepare TCL-DiffTrans metadata

```bash
python 00_prepare_tcl_difftrans_data.py \
  --image_dir ./patches_416 \
  --routing_csv ./tcl_dwr_outputs/routing_labels.csv \
  --lvf_map_dir ./tcl_dwr_outputs/lvf_maps \
  --out_dir ./tcl_difftrans_data
```

This creates:

- `tcl_difftrans_data/cloudy_train.csv`
- `tcl_difftrans_data/translate_sources.csv`
- `tcl_difftrans_data/summary.json`

### Step 1. Train the cloudy-weather LoRA adapter

```bash
python 01_train_tcl_difftrans.py \
  --train_csv ./tcl_difftrans_data/cloudy_train.csv \
  --pretrained_model_name_or_path runwayml/stable-diffusion-v1-5 \
  --output_dir ./tcl_difftrans_ckpt \
  --image_size 416 \
  --train_batch_size 2 \
  --epochs 10 \
  --learning_rate 1e-4 \
  --lambda_rec 1.0 \
  --lambda_keep 1.0 \
  --lambda_edit 1.0
```

Outputs:

- `tcl_difftrans_ckpt/tcl_difftrans_final.pth`
- intermediate checkpoints under `tcl_difftrans_ckpt/checkpoints/`
- preview images under `tcl_difftrans_ckpt/previews/`

### Step 2. Translate sunny / overcast images to cloudy TC-images

```bash
python 02_translate_to_cloudy.py \
  --source_csv ./tcl_difftrans_data/translate_sources.csv \
  --pretrained_model_name_or_path runwayml/stable-diffusion-v1-5 \
  --checkpoint ./tcl_difftrans_ckpt/tcl_difftrans_final.pth \
  --output_dir ./tcl_difftrans_results \
  --image_size 416 \
  --num_inference_steps 25 \
  --guidance_scale 6.5
```

Outputs:

- `tcl_difftrans_results/sunny2cloudy/`
- `tcl_difftrans_results/overcast2cloudy/`
- `tcl_difftrans_results/translation_outputs.csv`

### Step 3. Build the final TC-image dataset `D_t`

```bash
python 03_build_tc_dataset.py \
  --cloudy_csv ./tcl_difftrans_data/cloudy_train.csv \
  --translation_csv ./tcl_difftrans_results/translation_outputs.csv \
  --out_dir ./tc_dataset
```

Outputs:

- `tc_dataset/cloudy_pass/`
- `tc_dataset/translated_tc/`
- `tc_dataset/tc_dataset.csv`

---

## 5. Model design implemented here

### 5.1 Frozen Stable Diffusion backbone

The Stable Diffusion backbone is loaded and kept frozen:

- VAE: frozen
- text encoder: frozen
- U-Net backbone: frozen except LoRA parameters

### 5.2 Cloudy-weather LoRA adapter

LoRA is inserted into the following U-Net attention projections:

- `to_q`
- `to_v`
- `to_out.0`

The **key projection is not adapted**, following the manuscript description.

### 5.3 Route token encoder

The routing token from TCL-DWR is encoded as:

- sunny: `[1, 0, 0]`
- cloudy: `[0, 1, 0]`
- overcast: `[0, 0, 1]`

A learnable embedding is generated and appended to the prompt hidden states.

### 5.4 LVF condition encoder and gating

The LVF condition encoder takes four maps as input:

- `M_leaf`
- `V_pre`
- `P_keep`
- `E_edit`

It produces:

1. a condition token `c_LVF`
2. a spatial gating signal `G`

The gating signal is used to preserve non-target regions and reduce structural drift.

---

## 6. Losses

The training loss follows the paper description:

### Diffusion denoising loss

```text
L_diff = E_{t,ε}[ || ε - ε_θ(z_t, c_text, c_LVF, r) ||_2^2 ]
```

### Leaf reconstruction loss

```text
L_rec = || M_leaf ⊙ (I_pred - I_gt) ||_1
```

### Structure preservation loss

```text
L_keep = || P_keep ⊙ (∇I_pred - ∇I_gt) ||_1
```

### Weather editing loss

```text
L_edit = || E_edit ⊙ (I_pred - I_gt) ||_1
```

### Total loss

```text
L_total = L_diff + λ1 L_rec + λ2 L_keep + λ3 L_edit
```

---

## 7. Notes

1. This implementation uses **diffusers** because it is much easier to maintain and extend than the early original Stable Diffusion repository.
2. The repository is designed for **research reproducibility** and **open-source release**.
3. You can directly integrate the generated `TC-images` into downstream **DBFNet** training.
4. If needed, this baseline can be further extended with:
   - ControlNet
   - stronger prompt engineering
   - route-specific schedulers
   - multi-scale LVF conditioning

---

## 8. Citation

If you use this code, please cite the corresponding paper and clearly indicate that this repository is the open-source implementation of the **TCL-DiffTrans** baseline.
