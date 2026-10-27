# Copyright 2025 HIVE-Bench community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License").
"""Standalone LoopCD server, copied from server_policy.py."""

import argparse
import json
import logging
from pathlib import Path

from hivebench.model.modules.action_model.loopcd_guidance import (
    LOOPCD_DEFAULTS, add_loopcd_arguments, resolve_loopcd_options,
)


class LoopCDPolicy:
    def __init__(self, policy, defaults):
        self.policy = policy
        self.defaults = defaults

    def predict_action(self, **kwargs):
        return self.policy.predict_action(**{**self.defaults, **kwargs})


def inference_settings(args, default_loops):
    loops = default_loops if args.num_loops is None else args.num_loops
    options = {name: getattr(args, name) for name in LOOPCD_DEFAULTS}
    active = resolve_loopcd_options(loops, **options)
    return {
        "num_loops": loops, **options,
        "effective_mode": options["loopcd_mode"] if active else "none",
        "adaptive_metric": "relative_gap",
    }


def checkpoint_loops(checkpoint):
    """Read the same saved YAML location as the model loader, without loading weights."""
    from omegaconf import OmegaConf

    checkpoint = Path(checkpoint).expanduser().resolve()
    for directory in (checkpoint.parent, checkpoint.parent.parent):
        if (directory / "config.yaml").is_file() and (directory / "dataset_statistics.json").is_file():
            config = OmegaConf.load(directory / "config.yaml")
            if config.framework.name != "VisionCLIPLoopedGR00T":
                raise ValueError("The LoopCD evaluation server requires VisionCLIPLoopedGR00T.")
            return config.framework.action_model.num_loops
    raise FileNotFoundError(f"Missing config.yaml and dataset_statistics.json for {checkpoint}")


def main(args):
    if args.print_inference_config:
        print(json.dumps(inference_settings(args, checkpoint_loops(args.ckpt_path)), sort_keys=True))
        return

    import torch
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    from hivebench.model.framework.base_framework import baseframework

    vla = baseframework.from_pretrained(args.ckpt_path)
    if not hasattr(vla.action_model.model, "collect_loop_states"):
        raise ValueError("The LoopCD evaluation server requires a looped action head.")
    settings = inference_settings(args, vla.action_model.model.num_loops)
    if args.use_bf16:
        vla = vla.to(torch.bfloat16)
    vla = vla.to("cuda").eval()
    defaults = {name: settings[name] for name in ("num_loops", *LOOPCD_DEFAULTS)}
    logging.info("LoopCD inference: %s", json.dumps(settings, sort_keys=True))
    WebsocketPolicyServer(
        policy=LoopCDPolicy(vla, defaults), host="0.0.0.0", port=args.port,
        idle_timeout=args.idle_timeout, metadata={"framework": "HIVE-Bench", "inference": settings},
    ).serve_forever()


def build_argparser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--idle_timeout", type=int, default=1800)
    parser.add_argument("--print-inference-config", action="store_true", help="Validate metadata without loading weights")
    add_loopcd_arguments(parser)
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(build_argparser().parse_args())
