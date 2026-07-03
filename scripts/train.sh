#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/configs/default_config.sh"

mkdir -p "${WORK_DIR}"

echo "[1/5] Generate TCL-DWR LVF maps"
python "${ROOT_DIR}/tcl_dwr/00_generate_lvf_maps.py" \
  --image_dir "${IMAGE_DIR}" \
  --out_dir "${LVF_DIR}"

echo "[2/5] Calibrate TCL-DWR router"
python "${ROOT_DIR}/tcl_dwr/01_calibrate_tcl_dwr.py" \
  --image_dir "${IMAGE_DIR}" \
  --map_dir "${LVF_DIR}" \
  --out_dir "${DWR_DIR}" \
  --copy_to "${DWR_DIR}/routed_images"

echo "[3/5] Prepare TCL-DiffTrans metadata"
python "${ROOT_DIR}/tcl_difftrans/00_prepare_tcl_difftrans_data.py" \
  --image_dir "${IMAGE_DIR}" \
  --routing_csv "${ROUTING_CSV}" \
  --lvf_map_dir "${LVF_DIR}" \
  --out_dir "${DIFFTRANS_DATA_DIR}" \
  --cloudy_prompt "${CLOUDY_PROMPT}" \
  --sunny_strength "${SUNNY_STRENGTH}" \
  --overcast_strength "${OVERCAST_STRENGTH}"

echo "[4/5] Train TCL-DiffTrans cloudy-weather LoRA adapter"
python "${ROOT_DIR}/tcl_difftrans/01_train_tcl_difftrans.py" \
  --train_csv "${DIFFTRANS_DATA_DIR}/cloudy_train.csv" \
  --pretrained_model_name_or_path "${PRETRAINED_MODEL}" \
  --output_dir "${DIFFTRANS_CKPT_DIR}" \
  --image_size "${IMAGE_SIZE}" \
  --train_batch_size "${TRAIN_BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --max_train_steps "${MAX_TRAIN_STEPS}" \
  --learning_rate "${LR}" \
  --lora_rank "${LORA_RANK}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lambda_rec "${LAMBDA_REC}" \
  --lambda_keep "${LAMBDA_KEEP}" \
  --lambda_edit "${LAMBDA_EDIT}"

echo "[5/5] Translate S/O images into cloudy-domain TC-images"
python "${ROOT_DIR}/tcl_difftrans/02_translate_to_cloudy.py" \
  --source_csv "${DIFFTRANS_DATA_DIR}/translate_sources.csv" \
  --pretrained_model_name_or_path "${PRETRAINED_MODEL}" \
  --checkpoint "${DIFFTRANS_CKPT_DIR}/tcl_difftrans_final.pth" \
  --output_dir "${DIFFTRANS_RESULT_DIR}" \
  --image_size "${IMAGE_SIZE}" \
  --num_inference_steps "${NUM_INFERENCE_STEPS}" \
  --guidance_scale "${GUIDANCE_SCALE}" \
  --sunny_strength "${SUNNY_STRENGTH}" \
  --overcast_strength "${OVERCAST_STRENGTH}" \
  --lora_rank "${LORA_RANK}" \
  --lora_alpha "${LORA_ALPHA}"

python "${ROOT_DIR}/tcl_difftrans/03_build_tc_dataset.py" \
  --cloudy_csv "${DIFFTRANS_DATA_DIR}/cloudy_train.csv" \
  --translation_csv "${DIFFTRANS_RESULT_DIR}/translation_outputs.csv" \
  --out_dir "${TC_DATASET_DIR}"

echo "Done. Final TC-image dataset: ${TC_DATASET_DIR}"
