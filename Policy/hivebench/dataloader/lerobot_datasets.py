# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Fangjing Wang/ SUST University] in [2025]. 
# Modification: [return raw data and suport multi-dataset mixture].
# Modified by [Jinhui YE/ HKUST University] in [2025]. 
# Modification: [suport topdowm processing, suport param from config].

from copy import deepcopy
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from hivebench.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, LeRobotMixtureDataset
from hivebench.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES, ROBOT_TYPE_CONFIG_MAP, ROBOT_TYPE_TO_EMBODIMENT_TAG
from hivebench.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag

def collate_fn(batch):
    return batch


def collate_processed_images(batch, *, processor):
    num_views = len(batch[0]["image"])
    pixels = torch.empty((len(batch), num_views, 3, 224, 224), dtype=torch.float32)
    samples_per_chunk = 2
    for start in range(0, len(batch), samples_per_chunk):
        samples = batch[start:start + samples_per_chunk]
        images = [image for sample in samples for image in sample["image"]]
        values = processor(images=images, return_tensors="pt")["pixel_values"]
        pixels[start:start + len(samples)].copy_(values.unflatten(0, (len(samples), num_views)))

    result = {
        "pixel_values": pixels,
        "lang": [sample["lang"] for sample in batch],
        "action": torch.from_numpy(np.stack([sample["action"] for sample in batch])),
    }
    if "state" in batch[0]:
        result["state"] = torch.from_numpy(np.stack([sample["state"] for sample in batch]))
    return result


class FutureVisionLeRobotSingleDataset(LeRobotSingleDataset):
    def get_step_data(self, trajectory_id: int, base_index: int) -> dict:
        data = super().get_step_data(trajectory_id, base_index)
        offset = self.data_cfg.get("future_obs_offset", 15)
        length = self.trajectory_lengths[self.get_trajectory_index(trajectory_id)]
        data["_future_valid"] = np.full(
            len(self.modality_keys["video"]), 0 <= base_index + offset < length, dtype=np.bool_,
        )
        return data

    def _pack_sample(self, data: dict) -> dict:
        sample = super()._pack_sample(data)
        sample["future_image"] = [
            Image.fromarray(data[key][1]).resize((224, 224))
            for key in self.modality_keys["video"]
        ]
        sample["future_valid"] = data["_future_valid"]
        return sample


def make_LeRobotSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
) -> LeRobotSingleDataset:
    """
    Make a LeRobotSingleDataset object.

    :param data_root_dir: The root directory of the dataset.
    :param data_name: The name of the dataset.
    :param robot_type: The robot type config to use.
    :param crop_obs_camera: Whether to crop the observation camera images.
    :return: A LeRobotSingleDataset object.
    """
    
    data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
    modality_config = data_config.modality_config()
    transforms = data_config.transform()
    dataset_path = data_root_dir / data_name
    if robot_type not in ROBOT_TYPE_TO_EMBODIMENT_TAG:
        print(f"Warning: Robot type {robot_type} not found in ROBOT_TYPE_TO_EMBODIMENT_TAG, using {EmbodimentTag.NEW_EMBODIMENT} as default")
        embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    else:
        embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[robot_type]
    
    video_backend = data_cfg.get("video_backend", "decord") if data_cfg else "torchvision_av"
    dataset_cls = LeRobotSingleDataset
    if data_cfg and data_cfg.get("load_future_observations", False):
        modality_config = deepcopy(modality_config)
        modality_config["video"].delta_indices = [0, data_cfg.get("future_obs_offset", 15)]
        modality_config["video"].modality_keys = list(data_cfg.camera_keys)
        dataset_cls = FutureVisionLeRobotSingleDataset
    return dataset_cls(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        video_backend=video_backend, # decord is more efficiency | torchvision_av for video.av1
        delete_pause_frame=delete_pause_frame,
        data_cfg=data_cfg,
    )

def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    **kwargs: dict,
) -> LeRobotMixtureDataset:
    """
    Get a LeRobotMixtureDataset object.
    """
    data_root_dir = data_cfg.data_root_dir
    data_mix = data_cfg.data_mix
    delete_pause_frame = data_cfg.get("delete_pause_frame", False)
    mixture_spec = DATASET_NAMED_MIXTURES[data_mix]
    included_datasets, filtered_mixture_spec = set(), []
    for d_name, d_weight, robot_type in mixture_spec:  
        dataset_key = (d_name, robot_type)  
        if dataset_key in included_datasets:
            print(f"Skipping Duplicate Dataset: `{(d_name, d_weight, robot_type)}`")
            continue

        included_datasets.add(dataset_key)
        filtered_mixture_spec.append((d_name, d_weight, robot_type))

    dataset_mixture = []
    for d_name, d_weight, robot_type in filtered_mixture_spec:
        dataset_mixture.append((make_LeRobotSingleDataset(Path(data_root_dir), d_name, robot_type, delete_pause_frame=delete_pause_frame, data_cfg=data_cfg), d_weight))

    return LeRobotMixtureDataset(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=seed,
        data_cfg=data_cfg,
        **kwargs,
    )


