#!/usr/bin/env bash
# RoboTwin 2.0，50 任务，每个环境每任务 100 个有效回合，单轮，seed=0。
# 直接运行开始评估。追加 --dry-run 预览，--self-test 自检，--prepare-cache 只准备场景。
set -euo pipefail

# ==================== 评估配置 ====================
# 支持绝对路径、相对 HIVE-Bench 根目录的路径，或包含 pytorch_model.pt 的目录。
checkpoint="playground/Checkpoints/CLIPGR00T/RoboTwin_clean/dinov2_gr00t_layer8_DiT-B_30k_action_bf16_robotwin_v3_clean_50/final_model/pytorch_model.pt"
gpus="4,5,6,7"     # 多张 GPU 用逗号分隔
eval_mode="clean"  # clean (seen) | random (unseen) | full (依次运行两者)

# 四卡实测配置。workers 和 replicas 均为所有 GPU 的总数。
workers=24            # 并发仿真进程数
replicas=4            # 模型副本数
save_videos=true      # true 保存视频，false 关闭
episode_shard_size=3  # 每个分片的回合数
# =======================================================

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo_root="$(cd -- "${script_dir}/../../.." && pwd -P)"
kit_dir="${ROBOSCOPE_PATH:-$(dirname -- "${repo_root}")/RoboScope-Kit}"
export HIVE_ROBOSCOPE_RUNTIME="${HIVE_ROBOSCOPE_RUNTIME:-$(dirname -- "${kit_dir}")/roboscope-hive-runtime}"
export PYTHONDONTWRITEBYTECODE=1

# 与 eval_12_tasks_roboscope.sh 一样，也可以在命令行首位指定权重。
if [[ $# -gt 0 && "$1" != -* ]]; then
    checkpoint="$1"
    shift
fi
case "$save_videos" in
    true)  video_args=(--save-videos) ;;
    false) video_args=() ;;
    *) echo "save_videos 必须为 true 或 false" >&2; exit 2 ;;
esac

exec "${HIVE_ROBOSCOPE_RUNTIME}/.venv/bin/python" -B -u "${script_dir}/roboscope_official.py" \
    --checkpoint "$checkpoint" --gpus "$gpus" --mode "$eval_mode" \
    --workers "$workers" --replicas "$replicas" \
    --episode-shard-size "$episode_shard_size" "${video_args[@]}" "$@"
