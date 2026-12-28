#!/usr/bin/env bash
set -euo pipefail

# 从 HIVE-Bench 根目录运行；逐层视觉条件拼接冻结 CLIP 的文本 tokens。

# 修改 train_dataset 选择训练集，留空沿用 YAML。Clean 每任务有 50 条，默认全部使用。
# 原始 HIVE 12 任务  robotwin_all
# OpenMOSS 12 任务   robotwin_v3_clean_12  | robotwin_v3_random_12 | robotwin_v3_full_12
# OpenMOSS 50 任务   robotwin_v3_clean_50  | robotwin_v3_random_50 | robotwin_v3_full
train_dataset=""          # 默认 robotwin_all，混合全部 50 个任务填 robotwin_v3_full

vision_model=dinov2
run_root_dir=./playground/Checkpoints/CLIP_PI/RoboTwin
freeze_module_list="text_encoder,vision_encoder"

interleave_self_attention=true
interleave_self_attention="${interleave_self_attention,,}"
case "${interleave_self_attention}" in
  false) attention_mode=cross ;;
  true) attention_mode=interleave ;;
  *)
    echo "INTERLEAVE_SELF_ATTENTION must be true or false." >&2
    exit 1
    ;;
esac

run_id="${vision_model//\//_}_${attention_mode}_self2cross_linear_per_block"

data_override_args=()
num_trajectories="${1:-${NUM_TRAJECTORIES:-}}"
if [[ -n "${num_trajectories}" ]]; then
  data_override_args+=(--datasets.vla_data.max_trajectories "${num_trajectories}")
fi
if [[ -n "${TRAJECTORY_SUBSET_SEED:-}" ]]; then
  data_override_args+=(--datasets.vla_data.trajectory_subset_seed "${TRAJECTORY_SUBSET_SEED}")
fi
DATA_MIX="${DATA_MIX:-$train_dataset}"
if [[ -n "${DATA_MIX}" ]]; then
  data_override_args+=(--datasets.vla_data.data_mix "${DATA_MIX}")
  run_id+="_${DATA_MIX}"
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3

output_dir="${run_root_dir}/${run_id}"
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"

accelerate launch \
  --config_file Policy/hivebench/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 4 \
  --main_process_port 29508 \
  Policy/hivebench/training/train.py \
  --config_yaml Bench/Robotwin/train_files/vision_clip_pi_robotwin.yaml \
  --framework.name VisionCLIPPI \
  --framework.vision_model "${vision_model}" \
  --framework.action_model.diffusion_model_cfg.interleave_self_attention "${interleave_self_attention}" \
  --trainer.freeze_modules "${freeze_module_list}" \
  "${data_override_args[@]}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}"
