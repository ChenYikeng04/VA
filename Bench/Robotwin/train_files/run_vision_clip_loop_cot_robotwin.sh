#!/bin/bash
# Optional first argument overrides the number of trajectories per task.
set -e
script_path=$(realpath "${BASH_SOURCE[0]}")
project_root=$(cd "$(dirname "${script_path}")/../../.." && pwd)
cd "${project_root}"
export PYTHONPATH="${project_root}:${project_root}/Policy${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

config_yaml=./Bench/Robotwin/train_files/vision_clip_loop_cot_robotwin.yaml
# attention_modulation=$(python -c \
#   'import sys; from omegaconf import OmegaConf; print(OmegaConf.load(sys.argv[1]).framework.action_model.attention_modulation)' \
#   "${config_yaml}")
attention_modulation=none
run_root_dir=./playground/Checkpoints/CLIPLoopCoT/RoboTwin
run_id="dinov2_loop_cot_layer16_${attention_modulation}"
override_args=()
if [[ -n "${VISION_MODEL:-}" ]]; then
  override_args+=(--framework.vision_model "${VISION_MODEL}")
fi
num_trajectories=${1:-${NUM_TRAJECTORIES:-}}
if [[ -n "${num_trajectories}" ]]; then
  override_args+=(--datasets.vla_data.max_trajectories "${num_trajectories}")
fi
if [[ -n "${TRAJECTORY_SUBSET_SEED:-}" ]]; then
  override_args+=(--datasets.vla_data.trajectory_subset_seed "${TRAJECTORY_SUBSET_SEED}")
fi
output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}"
cp "${script_path}" "${output_dir}/"
accelerate launch \
  --config_file Policy/hivebench/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 4 \
  --main_process_port 29501 \
  Policy/hivebench/training/train.py \
  --config_yaml "${config_yaml}" \
  "${override_args[@]}" \
  --framework.action_model.attention_modulation "${attention_modulation}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}"
