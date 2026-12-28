"""CPU regression checks for the read-only OpenMOSS RoboTwin v3 loader."""

import os
import unittest
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from hivebench.dataloader.gr00t_lerobot.mixtures import ROBOTWIN_HIVE_TASKS, ROBOTWIN_TASKS
from hivebench.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES
from hivebench.dataloader.gr00t_lerobot.robotwin_v3 import DEFAULT_ROOT
from hivebench.dataloader.lerobot_datasets import get_vla_dataset
from omegaconf import OmegaConf

ROOT = Path(os.environ.get("ROBOTWIN_V3_ROOT", DEFAULT_ROOT)).resolve()
TRAIN = Path(__file__).resolve().parents[2] / "Bench/Robotwin/train_files"


class RoboTwinRecipes(unittest.TestCase):
    def test_legacy_and_native_are_separate(self):
        legacy = DATASET_NAMED_MIXTURES["robotwin_all"]
        self.assertEqual(len(legacy), 12)
        self.assertTrue(all(name.startswith("Randomized/") for name, _, _ in legacy))
        for tasks in (ROBOTWIN_TASKS, ROBOTWIN_HIVE_TASKS):
            size = len(tasks)
            for split in ("clean", "random"):
                recipe = DATASET_NAMED_MIXTURES[f"robotwin_v3_{split}_{size}"]
                self.assertEqual(recipe, [(f"{split}/{task}", 1.0, "robotwin") for task in tasks])
            full = DATASET_NAMED_MIXTURES[f"robotwin_v3_full_{size}"]
            self.assertEqual([w for _, w, _ in full], [0.1] * size + [1.0] * size)
        self.assertEqual(
            DATASET_NAMED_MIXTURES["robotwin_v3_full"], DATASET_NAMED_MIXTURES["robotwin_v3_full_50"]
        )


@unittest.skipUnless((ROOT / "random/meta/tasks.parquet").is_file(), "Set ROBOTWIN_V3_ROOT to the release")
class OpenMOSSAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = OmegaConf.load(TRAIN / "vision_clip_loop_cot_robotwin.yaml").datasets.vla_data
        cfg.data_mix = "robotwin_v3_full_12"
        cfg.data_root_dir = str(ROOT)
        cfg.max_trajectories = 2
        cfg.trajectory_subset_seed = 42
        cfg.include_state = True
        cls.data = get_vla_dataset(cfg)

    def test_per_task_limits_and_sharing(self):
        self.assertEqual(len(self.data.datasets), 24)
        self.assertEqual(len({id(d.source) for d in self.data.datasets}), 2)
        for d in self.data.datasets:
            count = 50 if d.dataset_path.name == "clean" else 500
            first = ROBOTWIN_TASKS.index(d.dataset_name) * count
            expected = np.sort(np.random.default_rng(42).permutation(count)[:2]) + first
            np.testing.assert_array_equal(d.trajectory_ids, expected)
            self.assertEqual(len(d), d.trajectory_lengths.sum())

    def test_original_frames_commands_text_and_padding(self):
        # Use a later task where the video shards differ from the data shard.
        d = self.data.datasets[-1]
        ep = int(d.trajectory_ids[-1])
        root = d.dataset_path
        meta = pq.read_table(root / "meta/episodes", filters=[("episode_index", "=", ep)]).to_pylist()[0]
        parquet = (
            root
            / "data"
            / f"chunk-{meta['data/chunk_index']:03d}"
            / f"file-{meta['data/file_index']:03d}.parquet"
        )
        rows = pq.read_table(parquet, filters=[("episode_index", "=", ep)]).to_pydict()
        text = pq.read_table(root / "meta/tasks.parquet").sort_by("task_index")["task"]
        order = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13]
        n = meta["length"]
        t = next(
            i
            for i in range(1, n - 16)
            if rows["task_index"][i] != rows["task_index"][0]
            and rows["action"][i] != rows["observation.state"][i]
        )
        for index in (t, n - 1):
            raw = d.get_step_data(ep, index)
            self.assertEqual(raw[d.modality_keys["language"][0]], [text[rows["task_index"][index]].as_py()])
            for mode, col, horizon in (("state", "observation.state", 1), ("action", "action", 16)):
                actual = np.concatenate([raw[k] for k in d.modality_keys[mode]], axis=1)
                expected = np.asarray(rows[col])[np.minimum(index + np.arange(horizon), n - 1)][:, order]
                np.testing.assert_array_equal(actual, expected)
            for key in d.modality_keys["video"]:
                cam = key.split(".")[-1]
                prefix = f"videos/observation.images.{cam}/"
                path = (
                    root
                    / prefix
                    / f"chunk-{meta[prefix + 'chunk_index']:03d}"
                    / f"file-{meta[prefix + 'file_index']:03d}.mp4"
                )
                self.assertEqual(d.get_video_path(ep, cam), path)
                with av.open(str(path)) as reader:
                    stream = reader.streams.video[0]
                    stream.thread_count = 1
                    target = round((meta[prefix + "from_timestamp"] + rows["timestamp"][index]) * 50)
                    tick = int(1 / (50 * stream.time_base))
                    reader.seek(max(target - 2, 0) * tick, stream=stream, backward=True)
                    frame = next(f for f in reader.decode(video=0) if f.pts >= target * tick)
                    self.assertEqual(frame.pts, target * tick)
                    np.testing.assert_array_equal(raw[key][0], frame.to_ndarray(format="rgb24"))
                if index == n - 1:
                    np.testing.assert_array_equal(raw[key][1], raw[key][0])
            sample = d._pack_sample(d.transforms(raw))
            self.assertEqual(sample["action"].shape, (16, 14))
            self.assertEqual(sample["state"].shape, (1, 14))
            self.assertEqual([im.size for im in sample["image"]], [(224, 224)] * 3)
            self.assertEqual(bool(sample["future_valid"].all()), index == t)


if __name__ == "__main__":
    unittest.main()
