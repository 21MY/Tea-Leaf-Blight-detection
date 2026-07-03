#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/configs/default_config.sh"

# Inference input can be different from training IMAGE_DIR.
: "${INFER_IMAGE_DIR:=${IMAGE_DIR}}"
: "${INFER_WORK_DIR:=${WORK_DIR}/inference}"
: "${INFER_LVF_DIR:=${INFER_WORK_DIR}/lvf_maps}"
: "${INFER_ROUTING_CSV:=${INFER_WORK_DIR}/routing_labels.csv}"
: "${INFER_DATA_DIR:=${INFER_WORK_DIR}/tcl_difftrans_data}"
: "${INFER_RESULT_DIR:=${INFER_WORK_DIR}/tc_images}"

echo "[1/4] Route new UAV patches with the fixed TCL-DWR router"
python "${ROOT_DIR}/tcl_dwr/02_infer_tcl_dwr.py" \
  --image_dir "${INFER_IMAGE_DIR}" \
  --router_state "${ROUTER_STATE}" \
  --out_csv "${INFER_ROUTING_CSV}" \
  --out_map_dir "${INFER_LVF_DIR}" \
  --copy_to "${INFER_WORK_DIR}/routed_images"

echo "[2/4] Prepare inference metadata for TCL-DiffTrans"
python "${ROOT_DIR}/tcl_difftrans/00_prepare_tcl_difftrans_data.py" \
  --image_dir "${INFER_IMAGE_DIR}" \
  --routing_csv "${INFER_ROUTING_CSV}" \
  --lvf_map_dir "${INFER_LVF_DIR}" \
  --out_dir "${INFER_DATA_DIR}" \
  --cloudy_prompt "${CLOUDY_PROMPT}" \
  --sunny_strength "${SUNNY_STRENGTH}" \
  --overcast_strength "${OVERCAST_STRENGTH}"

echo "[3/4] Translate source-domain images into TC-images"
python "${ROOT_DIR}/tcl_difftrans/02_translate_to_cloudy.py" \
  --source_csv "${INFER_DATA_DIR}/translate_sources.csv" \
  --pretrained_model_name_or_path "${PRETRAINED_MODEL}" \
  --checkpoint "${DIFFTRANS_CKPT_DIR}/tcl_difftrans_final.pth" \
  --output_dir "${INFER_RESULT_DIR}" \
  --image_size "${IMAGE_SIZE}" \
  --num_inference_steps "${NUM_INFERENCE_STEPS}" \
  --guidance_scale "${GUIDANCE_SCALE}" \
  --sunny_strength "${SUNNY_STRENGTH}" \
  --overcast_strength "${OVERCAST_STRENGTH}" \
  --lora_rank "${LORA_RANK}" \
  --lora_alpha "${LORA_ALPHA}"

echo "[4/4] Build inference TC dataset metadata"
python "${ROOT_DIR}/tcl_difftrans/03_build_tc_dataset.py" \
  --cloudy_csv "${INFER_DATA_DIR}/cloudy_train.csv" \
  --translation_csv "${INFER_RESULT_DIR}/translation_outputs.csv" \
  --out_dir "${INFER_WORK_DIR}/tc_dataset"

echo "Done. Inference outputs: ${INFER_WORK_DIR}"
