#!/usr/bin/env bash
# Use the same task list as training and the existing RoboScope runtime.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
loader="${here}/../../../Policy/hivebench/dataloader"
tasks="$(PYTHONPATH="${loader}" python3 -B -c '
from gr00t_lerobot.mixtures import ROBOTWIN_TASKS
if len(set(ROBOTWIN_TASKS)) != 50 or len(ROBOTWIN_TASKS) != 50:
    raise ValueError("Expected 50 distinct RoboTwin tasks")
print(",".join(ROBOTWIN_TASKS))
')"
exec bash "${here}/eval_12_tasks_roboscope.sh" --tasks "${tasks}" "$@"
