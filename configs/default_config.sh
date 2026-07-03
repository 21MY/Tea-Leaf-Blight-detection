#!/usr/bin/env bash
# Default configuration for TCL-DWR + TCL-DiffTrans.
# You can override any variable before running train.sh / infer.sh, for example:
#   IMAGE_DIR=/path/to/patches WORK_DIR=/path/to/work bash scripts/train.sh

# Input cropped UAV image patches. Recommended patch size: 416 x 416.
: "${IMAGE_DIR:=./data/patches_416}"

# Working directory for all intermediate outputs.
: "${WORK_DIR:=./work_dirs/tcl_crossweather}"

# Stable Diffusion base model used by TCL-DiffTrans.
: "${PRETRAINED_MODEL:=runwayml/stable-diffusion-v1-5}"

# Main prompt used to learn and generate the cloudy target domain.
: "${CLOUDY_PROMPT:=tea leaf blight under cloudy weather}"

# TCL-DWR outputs.
: "${LVF_DIR:=${WORK_DIR}/tcl_dwr/lvf_maps}"
: "${DWR_DIR:=${WORK_DIR}/tcl_dwr}"
: "${ROUTING_CSV:=${DWR_DIR}/routing_labels.csv}"
: "${ROUTER_STATE:=${DWR_DIR}/router_state.pkl}"

# TCL-DiffTrans outputs.
: "${DIFFTRANS_DATA_DIR:=${WORK_DIR}/tcl_difftrans_data}"
: "${DIFFTRANS_CKPT_DIR:=${WORK_DIR}/tcl_difftrans_ckpt}"
: "${DIFFTRANS_RESULT_DIR:=${WORK_DIR}/tcl_difftrans_results}"
: "${TC_DATASET_DIR:=${WORK_DIR}/tc_dataset}"

# Training hyperparameters.
: "${IMAGE_SIZE:=416}"
: "${TRAIN_BATCH_SIZE:=2}"
: "${EPOCHS:=10}"
: "${MAX_TRAIN_STEPS:=0}"
: "${LR:=1e-4}"
: "${LORA_RANK:=8}"
: "${LORA_ALPHA:=16}"
: "${LAMBDA_REC:=1.0}"
: "${LAMBDA_KEEP:=1.0}"
: "${LAMBDA_EDIT:=1.0}"

# Inference hyperparameters.
: "${NUM_INFERENCE_STEPS:=25}"
: "${GUIDANCE_SCALE:=6.5}"
: "${SUNNY_STRENGTH:=0.35}"
: "${OVERCAST_STRENGTH:=0.42}"
