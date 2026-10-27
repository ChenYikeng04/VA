"""Inference options and continuous-velocity Adaptive strength for LoopCD."""

import math
from numbers import Real


LOOPCD_DEFAULTS = {
    "loopcd_mode": "none",
    "loopcd_reference_loop": 1,
    "loopcd_strength_type": "fixed",
    "loopcd_strength": 0.0,
    "loopcd_strength_max": 0.2,
    "loopcd_adaptive_scale": 0.05,
}


def resolve_loopcd_options(num_loops, **overrides):
    """Validate options; return None when the original inference path applies."""
    unknown = overrides.keys() - LOOPCD_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown LoopCD options: {sorted(unknown)}")
    options = {**LOOPCD_DEFAULTS, **overrides}
    if options["loopcd_mode"] not in ("none", "hidden", "velocity"):
        raise ValueError("loopcd_mode must be none, hidden, or velocity.")
    if options["loopcd_strength_type"] not in ("fixed", "adaptive"):
        raise ValueError("loopcd_strength_type must be fixed or adaptive.")
    for name in ("loopcd_strength", "loopcd_strength_max", "loopcd_adaptive_scale"):
        value = options[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    if options["loopcd_adaptive_scale"] == 0:
        raise ValueError("loopcd_adaptive_scale must be positive.")
    reference = options["loopcd_reference_loop"]
    if type(num_loops) is not int or num_loops < 1:
        raise ValueError("num_loops must be a positive integer.")
    if type(reference) is not int or reference < 1:
        raise ValueError("loopcd_reference_loop must be a positive integer.")
    strength = options["loopcd_strength_max" if options["loopcd_strength_type"] == "adaptive" else "loopcd_strength"]
    if options["loopcd_mode"] == "none" or num_loops == 1 or strength == 0:
        return None
    if reference >= num_loops:
        raise ValueError("Active LoopCD requires 1 <= loopcd_reference_loop < num_loops.")
    return options


def compute_adaptive_strength(v_final, v_reference, strength_max, adaptive_scale):
    """Per-sample relative velocity disagreement, not token probability margin."""
    final, reference = v_final.float(), v_reference.float()
    diff_rms = (final - reference).square().mean((1, 2), keepdim=True).sqrt()
    base_rms = final.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    return strength_max * (diff_rms / (diff_rms + adaptive_scale * base_rms))


def add_loopcd_arguments(parser):
    """Use the same defaults in the standalone evaluation server and CLI."""
    parser.add_argument("--num-loops", type=int, help="Core loops (default: checkpoint setting)")
    choices = {"loopcd_mode": ("none", "hidden", "velocity"), "loopcd_strength_type": ("fixed", "adaptive")}
    for name, default in LOOPCD_DEFAULTS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=type(default), default=default,
            choices=choices.get(name), help=f"{name} (default: {default})",
        )
