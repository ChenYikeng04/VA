#!/usr/bin/env bash
# Evaluate HIVE checkpoints through the separately deployed RoboScope runtime.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo_root="$(cd -- "${script_dir}/../../.." && pwd -P)"
kit_dir="${ROBOSCOPE_PATH:-$(dirname -- "${repo_root}")/RoboScope-Kit}"
export HIVE_ROBOSCOPE_RUNTIME="${HIVE_ROBOSCOPE_RUNTIME:-$(dirname -- "${kit_dir}")/roboscope-hive-runtime}"
export PYTHONDONTWRITEBYTECODE=1
python="${HIVE_ROBOSCOPE_RUNTIME}/.venv/bin/python"
evaluation="${kit_dir}/examples/hivebench/run.py"
for arg in "$@"; do
    case "${arg}" in
        --help|-h|--dry-run|--prepare-cache|--self-test) exec "${python}" -B "${evaluation}" "$@" ;;
        --) break ;;
    esac
done

exec "${python}" -B -u "${HIVE_ROBOSCOPE_RUNTIME}/robotwin_videos.py" --run-eval "${evaluation}" "$@"
