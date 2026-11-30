#!/bin/bash
# FUTURE_TOKEN_ACCESS: latest_only or all_groups. First argument: trajectories per task.
set -e
script_path=$(realpath "${BASH_SOURCE[0]}")
project_root=$(cd "$(dirname "${script_path}")/../../.." && pwd)
cd "${project_root}"
export PYTHONPATH="${project_root}:${project_root}/Policy${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

config_yaml=./Bench/Robotwin/train_files/vision_clip_loop_cot_action_only_robotwin.yaml
read -r vision_model future_token_access < <(
  python - "${config_yaml}" <<'PY'
import sys
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
print(cfg.framework.vision_model, cfg.framework.action_model.future_token_access)
PY
)
future_token_access=${FUTURE_TOKEN_ACCESS:-${future_token_access}}
vision_model=${VISION_MODEL:-${vision_model}}
run_root_dir=./playground/Checkpoints/CLIPLoopCoTActionOnly/RoboTwin
run_id="${vision_model//\//_}_loop_cot_action_only_layer16_none_future_${future_token_access}"
override_args=()
num_trajectories=${1:-${NUM_TRAJECTORIES:-}}
if [[ -n "${num_trajectories}" ]]; then
  override_args+=(--datasets.vla_data.max_trajectories "${num_trajectories}")
fi
if [[ -n "${TRAJECTORY_SUBSET_SEED:-}" ]]; then
  override_args+=(--datasets.vla_data.trajectory_subset_seed "${TRAJECTORY_SUBSET_SEED}")
fi
train_compute_dtype="${ACTION_TRAIN_COMPUTE_DTYPE:-legacy}"
if [[ "${train_compute_dtype}" == bf16 ]]; then
  run_id+="_action_bf16"
fi
output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}"
cp "${script_path}" "${output_dir}/"
accelerate launch \
  --config_file Policy/hivebench/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes "${NUM_PROCESSES:-4}" \
  --main_process_port "${MAIN_PROCESS_PORT:-29501}" \
  Policy/hivebench/training/train.py \
  --config_yaml "${config_yaml}" \
  --framework.action_model.train_compute_dtype "${train_compute_dtype}" \
  --framework.vision_model "${vision_model}" \
  --framework.action_model.future_token_access "${future_token_access}" \
  "${override_args[@]}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}"
