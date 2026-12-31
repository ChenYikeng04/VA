#!/usr/bin/env bash
# Run from the HIVE-Bench root. The optional first argument caps trajectories per task.
set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
config_yaml=Bench/Robotwin/train_files/vision_clip_looped_agvq_robotwin.yaml
dataset=${DATA_MIX:-robotwin_v3_clean_50}
vision=${VISION_MODEL:-dinov2}
dit=${DIT_TYPE:-DiT-B}
split=${LOOP_SPLIT:-[2,4,2]}
split=${split//[[:space:]]/}
IFS=, read -r pre core post <<< "${split:1:-1}"
loops=${NUM_LOOPS:-4}
steps=${MAX_TRAIN_STEPS:-60000}
enabled=${AGVQ_ENABLED:-true}
mode=${AGVQ_QUERY_MODE:-current}
start=${AGVQ_START_LOOP:-2}
visual_only=${AGVQ_VISUAL_ONLY:-true}

tag=${mode}_R${start}
if [[ $visual_only == false ]]; then tag+=_full; fi
if [[ $enabled == false ]]; then tag=off; fi
root=./playground/Checkpoints/CLIPLoopedAGVQ/RoboTwin
run_id=${RUN_ID:-${vision##*/}_agvq_${tag}_${pre}-${core}-${post}_${dit}_L${loops}_${steps}_${dataset}}
mkdir -p "$root/$run_id"
cp "$0" "$root/$run_id/"

accelerate launch \
  --config_file Policy/hivebench/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes "${#gpus[@]}" --main_process_port "${MAIN_PROCESS_PORT:-29518}" \
  Policy/hivebench/training/train.py --config_yaml "$config_yaml" \
  --run_root_dir "$root" --run_id "$run_id" \
  --datasets.vla_data.data_mix "$dataset" \
  --datasets.vla_data.max_trajectories "${1:-${NUM_TRAJECTORIES:-500}}" \
  --datasets.vla_data.trajectory_subset_seed "${TRAJECTORY_SUBSET_SEED:-42}" \
  --datasets.vla_data.image_preprocess "${IMAGE_PREPROCESS:-worker_fast}" \
  --framework.vision_model "$vision" \
  --framework.action_model.action_model_type "$dit" \
  --framework.action_model.train_compute_dtype "${TRAIN_COMPUTE_DTYPE:-bf16}" \
  --framework.action_model.loop_split "$split" \
  --framework.action_model.diffusion_model_cfg.num_layers "$((pre + core + post))" \
  --framework.action_model.num_loops "$loops" \
  --framework.action_model.action_guided_query "$enabled" \
  --framework.action_model.agvq_query_mode "$mode" \
  --framework.action_model.agvq_start_loop "$start" \
  --framework.action_model.agvq_visual_only "$visual_only" \
  --trainer.max_train_steps "$steps" --trainer.save_interval "$steps" \
  --trainer.num_warmup_steps "${NUM_WARMUP_STEPS:-$((steps / 20))}"
