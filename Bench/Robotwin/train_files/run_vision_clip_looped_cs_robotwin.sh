#!/bin/bash
# HIVE-Bench: RobotWin multi-task training with a pluggable vision encoder + CLIP text.
# Run from the HIVE-Bench root. An optional first argument overrides YAML trajectory count.

# 修改 train_dataset 选择训练集，留空沿用 YAML。Clean 每任务有 50 条，默认全部使用。
# 原始 HIVE 12 任务  robotwin_all
# OpenMOSS 12 任务   robotwin_v3_clean_12  | robotwin_v3_random_12 | robotwin_v3_full_12
# OpenMOSS 50 任务   robotwin_v3_clean_50  | robotwin_v3_random_50 | robotwin_v3_full
train_dataset="robotwin_v3_clean_50"          # 默认 robotwin_all，混合全部 50 个任务填 robotwin_v3_full

Framework_name=VisionCLIPLoopedGR00T
freeze_module_list='text_encoder,vision_encoder'
DIT_TYPE=DiT-B
VISION_MODEL=${VISION_MODEL:-}
vision_model_args=()
if [[ -n "${VISION_MODEL}" ]]; then
  vision_model_args+=(--framework.vision_model "${VISION_MODEL}")
fi
config_yaml=./Bench/Robotwin/train_files/vision_clip_looped_cs_robotwin.yaml
# attention_modulation=$(python -c \
#   'import sys; from omegaconf import OmegaConf; print(OmegaConf.load(sys.argv[1]).framework.action_model.attention_modulation)' \
#   "${config_yaml}") || exit 1
# case "${attention_modulation}" in
#   gated|xsa_self_gated_cross|xsa_self|none) ;;
#   *) echo "Unsupported attention_modulation: ${attention_modulation}" >&2; exit 1 ;;
# esac
attention_modulation=none
mode=${MODE:-s1}  # none | s1 | s2
run_root_dir=./playground/Checkpoints/CLIPLoopedCS/RoboTwin_clean
# With no override, YAML remains the source of truth (500 trajectories by default).
num_trajectories=${1:-${NUM_TRAJECTORIES:-}}
trajectory_subset_seed=${TRAJECTORY_SUBSET_SEED:-}
data_override_args=()
if [[ -n "${num_trajectories}" ]]; then
  data_override_args+=(--datasets.vla_data.max_trajectories "${num_trajectories}")
fi
if [[ -n "${trajectory_subset_seed}" ]]; then
  data_override_args+=(--datasets.vla_data.trajectory_subset_seed "${trajectory_subset_seed}")
fi
run_id="dinov2_looped_cs_${mode}_2-4-2_${DIT_TYPE}_60k"
use_condition_view_embedding=true
if [[ "${use_condition_view_embedding}" == true ]]; then
  run_id+="_view_embedding"
fi
export CUDA_VISIBLE_DEVICES=4,5,6,7
train_compute_dtype=bf16
if [[ "${train_compute_dtype}" == bf16 ]]; then
  run_id+="_action_bf16"
fi
image_preprocess=worker_fast
# if [[ "${image_preprocess}" != legacy ]]; then
#   run_id+="_${image_preprocess}"
# fi
DATA_MIX="${DATA_MIX:-$train_dataset}"
if [[ -n "${DATA_MIX}" ]]; then
  data_override_args+=(--datasets.vla_data.data_mix "${DATA_MIX}")
  run_id+="_${DATA_MIX}"
fi
output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"
accelerate launch \
  --config_file Policy/hivebench/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 4 \
  --main_process_port 29513 \
  Policy/hivebench/training/train.py \
  --config_yaml "${config_yaml}" \
  --datasets.vla_data.image_preprocess "${image_preprocess}" \
  --framework.action_model.train_compute_dtype "${train_compute_dtype}" \
  --framework.name "${Framework_name}" \
  --framework.use_condition_view_embedding "${use_condition_view_embedding}" \
  --framework.action_model.action_model_type "${DIT_TYPE}" \
  --framework.action_model.attention_modulation "${attention_modulation}" \
  --framework.action_model.correction_mode "${mode}" \
  "${vision_model_args[@]}" \
  "${data_override_args[@]}" \
  --trainer.freeze_modules "${freeze_module_list}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}"
