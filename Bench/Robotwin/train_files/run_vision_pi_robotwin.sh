#!/usr/bin/env bash
set -euo pipefail

# 从 HIVE-Bench 根目录运行；不同 encoder 保持原生预处理和完整视觉深度。
vision_model="dinov2"
run_root_dir=./playground/Checkpoints/PI/RoboTwin
freeze_module_list="vision_encoder"
interleave_self_attention="${INTERLEAVE_SELF_ATTENTION:-false}"
interleave_self_attention="${interleave_self_attention,,}"
case "${interleave_self_attention}" in
  false) attention_mode=cross ;;
  true) attention_mode=interleave ;;
  *)
    echo "INTERLEAVE_SELF_ATTENTION must be true or false." >&2
    exit 1
    ;;
esac
# 两种动作专家使用不同目录，避免配置和 checkpoint 混写。
run_id="${vision_model}_${attention_mode}"

data_override_args=()
num_trajectories="${1:-${NUM_TRAJECTORIES:-}}"
if [[ -n "${num_trajectories}" ]]; then
  data_override_args+=(--datasets.vla_data.max_trajectories "${num_trajectories}")
fi
if [[ -n "${TRAJECTORY_SUBSET_SEED:-}" ]]; then
  data_override_args+=(--datasets.vla_data.trajectory_subset_seed "${TRAJECTORY_SUBSET_SEED}")
fi
if [[ -n "${DATA_MIX:-}" ]]; then
  data_override_args+=(--datasets.vla_data.data_mix "${DATA_MIX}")
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3

output_dir="${run_root_dir}/${run_id}"
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"

accelerate launch \
  --config_file Policy/hivebench/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 4 \
  --main_process_port 29507 \
  Policy/hivebench/training/train.py \
  --config_yaml Bench/Robotwin/train_files/vision_pi_robotwin.yaml \
  --framework.name VisionPI \
  --framework.vision_model "${vision_model}" \
  --framework.action_model.diffusion_model_cfg.interleave_self_attention "${interleave_self_attention}" \
  --trainer.freeze_modules "${freeze_module_list}" \
  "${data_override_args[@]}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}"
