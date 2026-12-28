#!/bin/bash
# First argument: trajectories per task.
set -e

# 修改 train_dataset 选择训练集，留空沿用 YAML。Clean 每任务有 50 条，默认全部使用。
# 原始 HIVE 12 任务  robotwin_all
# OpenMOSS 12 任务   robotwin_v3_clean_12  | robotwin_v3_random_12 | robotwin_v3_full_12
# OpenMOSS 50 任务   robotwin_v3_clean_50  | robotwin_v3_random_50 | robotwin_v3_full
train_dataset=""          # 默认 robotwin_all，混合全部 50 个任务填 robotwin_v3_full

script_path=$(realpath "${BASH_SOURCE[0]}")
project_root=$(cd "$(dirname "${script_path}")/../../.." && pwd)
cd "${project_root}"
export PYTHONPATH="${project_root}:${project_root}/Policy${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=4,5,6,7

config_yaml=./Bench/Robotwin/train_files/vision_clip_loop_cot_action_only_robotwin.yaml
vision_model=dinov2
dit_type=DiT-S
loop_split="[4,6,2]"
per_device_batch_size=32

# Edit the defaults after :- or override them with environment variables.
history_attention=${HISTORY_ATTENTION:-false}              # false: joint CoT, true: HistoryAttn
history_mode=${HISTORY_MODE:-delta}                         # state | delta
history_detach=${HISTORY_DETACH:-false}                     # detach stored history only
history_independent_qkv=${HISTORY_INDEPENDENT_QKV:-false}   # HistoryAttn only

if [[ "$history_mode" == joint ]]; then
  history_attention=false
  history_mode=state
fi

case "${history_attention}:${history_mode}" in
  false:state) family=CLIPLoopCoTActionOnly ;;
  false:delta) family=CLIPLoopCoTActionOnlyDelta ;;
  true:state)  family=CLIPLoopCoTHistoryAttn ;;
  true:delta)  family=CLIPLoopCoTHistoryAttnDelta ;;
  *) echo "Invalid history_attention or history_mode: $history_attention / $history_mode" >&2; exit 1 ;;
esac
if [[ "$history_attention" == true ]]; then
  if [[ "$history_detach" == true || "$history_independent_qkv" == true ]]; then
    family="CLIPLoopCoTHistoryAttnVariants/${history_mode}_detach-${history_detach}_indqkv-${history_independent_qkv}"
  fi
else
  if [[ "$history_independent_qkv" != false ]]; then
    echo "history_independent_qkv requires history_attention=true" >&2
    exit 1
  fi
  if [[ "$history_detach" == true ]]; then
    family="CLIPLoopCoTActionOnlyVariants/${history_mode}_detach-true"
  fi
fi
for flag in "$history_detach" "$history_independent_qkv"; do
  if [[ "$flag" != true && "$flag" != false ]]; then
    echo "Expected true or false for history flags, got: $flag" >&2
    exit 1
  fi
done
run_root_dir="./playground/Checkpoints/${family}/RoboTwin"

loop_split=${loop_split//[[:space:]]/}
IFS=, read -r pre_layers core_layers coda_layers <<< "${loop_split:1:-1}"
num_layers=$((pre_layers + core_layers + coda_layers))
run_id="${vision_model//\//_}_LoopCoT_${pre_layers}-${core_layers}-${coda_layers}_${dit_type}_80k"
override_args=()
num_trajectories=${1:-${NUM_TRAJECTORIES:-}}
if [[ -n "${num_trajectories}" ]]; then
  override_args+=(--datasets.vla_data.max_trajectories "${num_trajectories}")
fi
if [[ -n "${TRAJECTORY_SUBSET_SEED:-}" ]]; then
  override_args+=(--datasets.vla_data.trajectory_subset_seed "${TRAJECTORY_SUBSET_SEED}")
fi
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
  override_args+=(--datasets.vla_data.data_mix "${DATA_MIX}")
  run_id+="_${DATA_MIX}"
fi
output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}"
cp "${script_path}" "${output_dir}/"
accelerate launch \
  --config_file Policy/hivebench/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 4 \
  --main_process_port 29503 \
  Policy/hivebench/training/train.py \
  --config_yaml "${config_yaml}" \
  --datasets.vla_data.image_preprocess "${image_preprocess}" \
  --framework.action_model.train_compute_dtype "${train_compute_dtype}" \
  --framework.vision_model "${vision_model}" \
  --framework.action_model.action_model_type "${dit_type}" \
  --framework.action_model.history_attention "${history_attention}" \
  --framework.action_model.history_mode "${history_mode}" \
  --framework.action_model.history_detach "${history_detach}" \
  --framework.action_model.history_independent_qkv "${history_independent_qkv}" \
  --framework.action_model.loop_split "${loop_split}" \
  --framework.action_model.diffusion_model_cfg.num_layers "${num_layers}" \
  --datasets.vla_data.per_device_batch_size "${per_device_batch_size}" \
  "${override_args[@]}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}"
