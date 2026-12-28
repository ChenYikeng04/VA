"""Run HIVE's existing RoboScope launcher with RoboTwin 2.0's 50-task settings."""

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "Policy/hivebench/dataloader"))
from gr00t_lerobot.mixtures import ROBOTWIN_TASKS

TRIALS = 100
SUITES = {"clean": ("demo_clean", "seen"), "random": ("demo_randomized", "unseen")}
ALIASES = {"demo_clean": "clean", "demo_randomized": "random", "randomized": "random", "both": "full"}


def parse_args():
    parser = argparse.ArgumentParser(
        prog="eval_50_tasks_roboscope_official.sh",
        description="50 tasks, 100 trials per task per environment, one repeat, seed 0.",
    )
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the checkpoint in the Bash script")
    parser.add_argument("--gpus", help="Comma-separated GPU IDs, e.g. 0,1,2,3")
    parser.add_argument("-m", "--mode", "--suite", choices=[*SUITES, "full", *ALIASES],
                        help="clean uses seen, random uses unseen, full runs both")
    parser.add_argument("--output-dir", "--log-dir", type=Path, help="New or empty results directory")
    action = parser.add_mutually_exclusive_group()
    for name in ("dry-run", "self-test", "prepare-cache"):
        action.add_argument("--" + name, dest="action", action="store_const", const="--" + name)
    parser.add_argument("--save-videos", action=argparse.BooleanOptionalAction, default=False)
    for name in ("bf16", "autotune"):
        parser.add_argument("--" + name, action="store_true")
    for name in ("workers", "replicas", "num-loops", "episode-shard-size"):
        parser.add_argument("--" + name, type=int)
    args = parser.parse_args()
    if not (args.checkpoint and args.gpus and args.mode):
        parser.error("Run the Bash entry point to supply the checkpoint, GPUs and evaluation mode")
    args.mode = ALIASES.get(args.mode, args.mode)
    args.checkpoint = (ROOT / args.checkpoint.expanduser()).resolve()
    if args.checkpoint.is_dir():
        args.checkpoint /= "pytorch_model.pt"
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    devices = [device.strip() for device in args.gpus.split(",")]
    if not all(devices) or len(devices) != len(set(devices)):
        parser.error("Provide a list of distinct GPU IDs")
    args.gpus = ",".join(devices)
    if args.replicas is None:
        args.replicas = len(devices)
    if args.workers is None:
        args.workers = 2 * args.replicas
    return args


def configure_runtime(folder, runtime, checkpoint, instruction):
    # The HIVE runner reads instruction_limit from its runtime and instruction_type
    # from <hive_root>/Bench/Robotwin/eval_files/deploy_policy.yml. Keep both local
    # to the run so concurrent suites never edit a shared file.
    hive = folder / "hive"
    deployment = hive / HERE.relative_to(ROOT) / "deploy_policy.yml"
    deployment.parent.mkdir(parents=True)
    policy = yaml.safe_load((HERE / "deploy_policy.yml").read_text())
    policy["instruction_type"] = instruction
    deployment.write_text(yaml.safe_dump(policy, sort_keys=False))
    (hive / "Policy").symlink_to(ROOT / "Policy", target_is_directory=True)
    (folder / "configs").mkdir()
    for name in (".venv", "cache", "source-snapshot.json", "robotwin_videos.py"):
        (folder / name).symlink_to(runtime / name)
    config = json.loads((runtime / "config.json").read_text())
    config.update(hive_root=str(hive), checkpoint=str(checkpoint), instruction_limit=TRIALS)
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def run_suite(args, suite, instruction, settings, output):
    runtime = Path(os.environ["HIVE_ROBOSCOPE_RUNTIME"]).resolve()
    configure_runtime(settings, runtime, args.checkpoint, instruction)
    command = [
        "bash", str(HERE / "eval_12_tasks_roboscope.sh"), str(args.checkpoint),
        "--tasks", ",".join(ROBOTWIN_TASKS), "--mode", suite, "--gpus", args.gpus,
        "--episodes", str(TRIALS), "--repeats", "1", "--seed", "0",
        "--output-dir", str(output),
    ]
    for key in ("workers", "replicas", "num_loops", "episode_shard_size", "bf16", "save_videos", "autotune"):
        value = getattr(args, key)
        if value is not None and value is not False:
            command.append("--" + key.replace("_", "-"))
            if value is not True:
                command.append(str(value))
    env = dict(os.environ, HIVE_ROBOSCOPE_RUNTIME=str(settings))
    plan = json.loads(subprocess.check_output([*command, "--dry-run"], env=env, text=True))
    if (plan["tasks"] != list(ROBOTWIN_TASKS) or plan["suite"] != suite
            or plan["episodes_per_repeat"] != TRIALS or plan["repeats"] != 1):
        raise RuntimeError(f"Unexpected RoboScope plan for {suite}: {plan}")
    plan.update(instruction_type=instruction, instruction_limit=TRIALS, seed=0, save_videos=args.save_videos)
    if args.episode_shard_size is not None:
        plan["episode_shard_size"] = args.episode_shard_size
    (settings / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"{suite}  instruction_type={instruction}  instruction_limit={TRIALS}  "
          f"tasks={len(plan['tasks'])}  episodes={TRIALS}  repeats=1  seed=0  total={plan['total_episodes']}")
    if args.action == "--self-test":
        subprocess.run([*command, "--self-test"], env=env, stdout=subprocess.DEVNULL, check=True)
        report = json.loads((output / "self-test.json").read_text())
        if report["task_count"] != len(ROBOTWIN_TASKS):
            raise RuntimeError(f"Unexpected task count in RoboScope self-test: {report}")
        print(f"{suite}  RoboScope self-test passed ({report['task_count']} tasks)")
    elif args.action != "--dry-run":
        subprocess.run(command + ([args.action] if args.action else []), env=env, check=True)


def summarize(folder, modes):
    # Keep the native per-suite artifacts and report unweighted task and suite means.
    scores = {}
    for mode in modes:
        source = folder / SUITES[mode][0] / "summary.tsv"
        with source.open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        if (len(rows) != len(ROBOTWIN_TASKS) or {row["task"] for row in rows} != set(ROBOTWIN_TASKS)
                or any(int(row["episodes"]) != TRIALS or not 0 <= int(row["successes"]) <= TRIALS for row in rows)):
            raise ValueError(f"Expected {TRIALS} results for each of the 50 tasks in {source}")
        scores[mode] = {row["task"]: 100 * int(row["successes"]) / TRIALS for row in rows}
    with (folder / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        columns = [f"{SUITES[m][0]}_{SUITES[m][1]}_pct" for m in modes]
        if len(modes) == 2:
            columns.append("average_pct")
        writer.writerow(["task", *columns])
        for task in [*ROBOTWIN_TASKS, "Mean"]:
            values = [sum(s.values()) / len(s) if task == "Mean" else s[task] for s in scores.values()]
            if len(values) == 2:
                values.append(sum(values) / 2)
            writer.writerow([task, *(f"{v:.2f}" for v in values)])
    print("  ".join(f"{name}={value:.2f}" for name, value in zip(columns, values)))


def main():
    args = parse_args()
    if len(ROBOTWIN_TASKS) != 50 or len(set(ROBOTWIN_TASKS)) != 50:
        raise ValueError("Expected exactly 50 distinct RoboTwin tasks in the HIVE training registry")
    modes = list(SUITES) if args.mode == "full" else [args.mode]
    default = args.checkpoint.parent / "robotwin_auto_eval" / (
        f"{args.checkpoint.stem}_50tasks_{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    output = (args.output_dir or default).expanduser().resolve()
    print(f"checkpoint={args.checkpoint}\ngpus={args.gpus}  mode={args.mode}  "
          f"total_episodes={len(modes) * len(ROBOTWIN_TASKS) * TRIALS}")
    if not args.autotune:
        print(f"replicas={args.replicas}  workers={args.workers}")
    print(f"save_videos={str(args.save_videos).lower()}  episode_shard_size={args.episode_shard_size or 'runtime default'}")
    if not args.action:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(f"Use an empty output directory: {output}")
        print(f"output={output}")
    with TemporaryDirectory(prefix="hive-robotwin50-") as tmp:
        # Dry runs and runtime checks leave no artifacts in the checkpoint directory.
        folder = Path(tmp) if args.action else output
        for mode in modes:
            suite, instruction = SUITES[mode]
            run_suite(args, suite, instruction, folder / "settings" / suite, folder / suite)
    if not args.action:
        summarize(output, modes)


if __name__ == "__main__":
    main()
