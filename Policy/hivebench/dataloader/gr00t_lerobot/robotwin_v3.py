"""Read OpenMOSS RoboTwin LeRobot v3 directly, with one HIVE dataset per task.

The release packs tasks alphabetically in blocks of 50/500 episodes. task_index
identifies the sentence at a particular frame, not the manipulation task.
All task views share the split's Arrow buffers. Only sampled video frames are decoded.
"""

import json
import os
from pathlib import Path

import av
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .datasets import LeRobotSingleDataset
from .mixtures import ROBOTWIN_TASKS
from .robotwin_modality import MODALITY_JSON
from .schema import LeRobotModalityMetadata

DEFAULT_ROOT = Path("playground/Datasets/OpenMOSS-RoboTwin-v3")
EPISODES_PER_TASK = {"clean": 50, "random": 500}
CAMERAS = [v["original_key"] for v in MODALITY_JSON["video"].values()]


def resolve_root(data_cfg):
    """Use the release root for v3 recipes even with a legacy launcher YAML."""
    root = Path(data_cfg.data_root_dir)
    if root == Path("playground/RoboTwin_LeRobot_HeadCam"):
        root = Path(os.environ.get("ROBOTWIN_V3_ROOT", DEFAULT_ROOT))
    return root.expanduser().resolve()


def _check(condition, message):
    if not condition:
        raise ValueError(f"OpenMOSS RoboTwin v3: {message}")


class OpenMOSSSplit:
    def __init__(self, path: Path):
        self.path = path
        self.per_task = EPISODES_PER_TASK[path.name]
        self.info = json.loads((path / "meta/info.json").read_text())
        n = len(ROBOTWIN_TASKS) * self.per_task
        _check(self.info["codebase_version"] == "v3.0" and self.info["fps"] == 50, path)
        _check(self.info["total_episodes"] == n and len(ROBOTWIN_TASKS) == 50, path)
        cols = ["episode_index", "length", "dataset_from_index", "dataset_to_index"]
        cols += [
            f"videos/{cam}/{key}"
            for cam in CAMERAS
            for key in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
        ]
        meta = pq.read_table(path / "meta/episodes", columns=cols).sort_by("episode_index")
        self.starts = meta["dataset_from_index"].to_numpy()
        self.lengths = meta["length"].to_numpy()
        ends = meta["dataset_to_index"].to_numpy()
        _check(
            np.array_equal(meta["episode_index"].to_numpy(), np.arange(n))
            and (self.lengths > 0).all()
            and np.array_equal(ends, self.lengths.cumsum())
            and np.array_equal(self.starts, ends - self.lengths),
            f"invalid episode boundaries in {path}",
        )
        self.videos = {}
        for cam in CAMERAS:
            prefix = f"videos/{cam}/"
            offsets, stops = [
                np.rint(meta[prefix + k].to_numpy() * self.info["fps"]).astype(np.int64)
                for k in ("from_timestamp", "to_timestamp")
            ]
            chunks, files = (meta[prefix + k].to_numpy() for k in ("chunk_index", "file_index"))
            _check(np.array_equal(stops - offsets, self.lengths), f"wrong video spans for {cam}")
            paths = {}
            for chunk, file in set(zip(chunks, files, strict=True)):
                p = path / self.info["video_path"].format(video_key=cam, chunk_index=chunk, file_index=file)
                if not p.is_file():
                    raise FileNotFoundError(p)
                paths[chunk, file] = p
            self.videos[cam] = ([paths[c, f] for c, f in zip(chunks, files, strict=True)], offsets)

        # Parquet and each camera are sharded independently. Row offsets in
        # meta/episodes are global within the split, even at a shard boundary.
        shards = sorted(str(p) for p in path.glob("data/chunk-*/file-*.parquet"))
        self.frames = pq.read_table(shards).combine_chunks()
        _check(len(self.frames) == ends[-1] == self.info["total_frames"], f"frame count in {path}")
        _check(
            np.array_equal(self.frames["index"].to_numpy(), np.arange(len(self.frames)))
            and np.array_equal(self.frames["episode_index"].to_numpy(), np.repeat(np.arange(n), self.lengths))
            and np.array_equal(
                self.frames["frame_index"].to_numpy(),
                np.arange(len(self.frames)) - np.repeat(self.starts, self.lengths),
            ),
            f"out-of-order rows in {path}",
        )
        _check(
            np.allclose(
                self.frames["timestamp"].to_numpy(),
                self.frames["frame_index"].to_numpy() / self.info["fps"],
                rtol=0,
                atol=1e-5,
            ),
            f"frame timestamps off the 50 Hz grid in {path}",
        )
        self.joints = {}
        for col in ("observation.state", "action"):
            values = self.frames[col].chunk(0)
            _check(pc.all(pc.equal(pc.list_value_length(values), 14)).as_py(), col)
            self.joints[col] = values.flatten().to_numpy().reshape(-1, 14)
            _check(np.isfinite(self.joints[col]).all(), f"non-finite {col}")
        # Check interior transitions without assuming the terminal command is a repeated state.
        mismatched = np.any(self.joints["action"][:-1] != self.joints["observation.state"][1:], axis=1)
        mismatched[ends[:-1] - 1] = False
        _check(not mismatched.any(), f"unexpected state/action alignment in {path}")
        self.tasks = (
            pq.read_table(path / "meta/tasks.parquet").to_pandas().reset_index().set_index("task_index")
        )
        ids = self.frames["task_index"].to_numpy()
        _check(
            np.array_equal(self.tasks.index.to_numpy(), np.arange(len(self.tasks)))
            and ids.min() >= 0
            and ids.max() < len(self.tasks)
            and self.tasks["task"].notna().all()
            and self.tasks["task"].ne("").all(),
            f"invalid language references in {path}",
        )


def _decode_frames(path, indices, fps):
    """Seek to a preceding keyframe and accept only the requested presentation timestamps."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        ticks = 1 / (stream.time_base * fps)
        _check(stream.average_rate == fps and stream.start_time == 0 and ticks.denominator == 1, path)
        pts = [int(i) * int(ticks) for i in indices]
        wanted = set(pts)
        last = max(pts)
        container.seek(min(pts), stream=stream, backward=True)
        images = {}
        for frame in container.decode(video=0):
            if frame.pts in wanted:
                images[frame.pts] = frame.to_ndarray(format="rgb24")
                if len(images) == len(wanted):
                    return np.stack([images[t] for t in pts])
            if frame.pts > last:
                break
    raise ValueError(f"Missing video timestamps {wanted - images.keys()} in {path}")


class OpenMOSSRobotwinDataset(LeRobotSingleDataset):
    def __init__(self, *, source, task, **kwargs):
        self.source = source
        self.task = task
        if kwargs.get("delete_pause_frame"):
            raise ValueError("OpenMOSS v3 preserves all frames. Set delete_pause_frame=false.")
        super().__init__(dataset_path=source.path, **kwargs)
        self._lerobot_version = "v3.0"

    @property
    def dataset_name(self):
        return self.task

    def _get_lerobot_modality_meta(self):
        return LeRobotModalityMetadata.model_validate(MODALITY_JSON)

    def _get_lerobot_info_meta(self):
        return self.source.info

    def _get_tasks(self):
        return self.source.tasks

    def _get_trajectories(self):
        count = self.source.per_task
        first = ROBOTWIN_TASKS.index(self.task) * count
        ids = np.arange(first, first + count)
        return ids, self.source.lengths[ids]

    def _get_all_steps(self):
        # Compact in-memory indices. Do not write HIVE caches to the shared release.
        episode_ids = np.repeat(self.trajectory_ids, self.trajectory_lengths)
        starts = self.trajectory_lengths.cumsum() - self.trajectory_lengths
        steps = np.arange(len(episode_ids)) - np.repeat(starts, self.trajectory_lengths)
        return np.column_stack((episode_ids, steps)).astype(np.int32)

    def _get_statistics(self, le_modality_meta):
        if self._action_mode != "abs":
            raise ValueError("OpenMOSS v3 recipes use the original absolute joint targets (action_mode=abs).")
        result = {}
        for key, values in self.source.joints.items():
            # A trajectory cap applies separately to each task and split.
            rows = np.concatenate(
                [
                    values[start : start + length]
                    for start, length in zip(
                        self.source.starts[self.trajectory_ids], self.trajectory_lengths, strict=True
                    )
                ]
            )
            stats = {k: getattr(rows, k)(axis=0).tolist() for k in ("min", "max", "mean", "std")}
            stats["q01"], stats["q99"] = np.quantile(rows, [0.01, 0.99], axis=0).tolist()
            result[key] = stats
        return result

    def get_trajectory_data_lerobot_v3(self, trajectory_id):
        if self.curr_traj_id == trajectory_id and self.curr_traj_data is not None:
            return self.curr_traj_data
        start = self.source.starts[trajectory_id]
        length = self.source.lengths[trajectory_id]
        frame = self.source.frames.slice(start, length).to_pandas(use_threads=False)
        self.curr_traj_id, self.curr_traj_data = trajectory_id, frame
        return frame

    def get_video_path(self, trajectory_id, key):
        original = self.lerobot_modality_meta.video[key].original_key
        return self.source.videos[original][0][trajectory_id]

    def get_video(self, trajectory_id, key, base_index):
        camera = key.removeprefix("video.")
        original = self.lerobot_modality_meta.video[camera].original_key
        paths, offsets = self.source.videos[original]
        steps = np.clip(self.delta_indices[key] + base_index, 0, self.source.lengths[trajectory_id] - 1)
        return _decode_frames(paths[trajectory_id], offsets[trajectory_id] + steps, self.source.info["fps"])
