#!/bin/bash
# HIVE-Bench: Train VisionGR00T on RoboTwin

# 修改 train_dataset 选择训练集，留空沿用 YAML。Clean 每任务有 50 条，默认全部使用。
# 原始 HIVE 12 任务  robotwin_all
# OpenMOSS 12 任务   robotwin_v3_clean_12  | robotwin_v3_random_12 | robotwin_v3_full_12
# OpenMOSS 50 任务   robotwin_v3_clean_50  | robotwin_v3_random_50 | robotwin_v3_full
train_dataset=""          # 默认 robotwin_all，混合全部 50 个任务填 robotwin_v3_full

Framework_name=VisionGR00T
freeze_module_list='vision_encoder'
DIT_TYPE="DiT-B"
VISION_MODEL=${VISION_MODEL:-}
vision_model_args=()
if [[ -n "${VISION_MODEL}" ]]; then
  vision_model_args+=(--framework.vision_model "${VISION_MODEL}")
fi
num_trajectories=${1:-${NUM_TRAJECTORIES:-500}}
trajectory_subset_seed=${TRAJECTORY_SUBSET_SEED:-42}
run_root_dir=./playground/Checkpoints
run_id=test

export CUDA_VISIBLE_DEVICES=0,1,2,3

data_override_args=()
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
  --main_process_port 29506 \
  Policy/hivebench/training/train.py \
  --config_yaml ./Bench/Robotwin/train_files/vision_robotwin.yaml \
  --framework.name "${Framework_name}" \
  --framework.action_model.action_model_type "${DIT_TYPE}" \
  "${data_override_args[@]}" \
  "${vision_model_args[@]}" \
  --datasets.vla_data.max_trajectories "${num_trajectories}" \
  --datasets.vla_data.trajectory_subset_seed "${trajectory_subset_seed}" \
  --trainer.freeze_modules "${freeze_module_list}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}"
