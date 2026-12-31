"""Parameter-free correction supervision for adjacent RoboTwin action predictions."""

import torch


def _group_sum(x, segment_size):
    # [transition, batch, time, action] -> [transition, batch, segment, actuator]
    segments = x.unflatten(-2, (-1, segment_size))
    groups = segments.split((6, 6, 1, 1), dim=-1)  # Left/right arms, then left/right grippers.
    return torch.stack([group.sum(dim=(-2, -1)) for group in groups], dim=-1)


def compute_correction_loss(predictions, target, mode, segment_size=4):
    """Keep the previous exit fixed for each comparison, preserving the recurrent graph."""
    previous = torch.stack(predictions[:-1]).detach().float()
    current = torch.stack(predictions[1:]).float()
    update = current - previous
    direction = _group_sum(-2 * (target.float() - previous) * update, segment_size)
    step = _group_sum(update.square(), segment_size)
    delta = direction + step  # Change in squared error, new minus old.

    # Hinge independently per draw and group, preserving FM's per-element weighting.
    dims = (1, 2, 3)
    if mode == "none":
        pair_loss = direction.new_zeros(len(predictions) - 1)
    else:
        penalty = {"s1": direction, "s2": delta}[mode]
        pair_loss = penalty.relu().sum(dims) / target.numel()

    # Match the receiving exit's weight in final + mean(intermediate) FM.
    loss = pair_loss[-1] + pair_loss[:-1].sum() / len(pair_loss)
    with torch.no_grad():
        stats = {
            "correction_loss": pair_loss.detach(),
            "wrong_direction_rate": (direction > 0).float().mean(dims),
            "harm_rate": (delta > 0).float().mean(dims),
            "overshoot_rate": ((direction < 0) & (delta > 0)).float().mean(dims),
            "positive_gain": (-delta).relu().sum(dims) / target.numel(),
            "negative_gain": delta.relu().sum(dims) / target.numel(),
            "update_mse": step.sum(dims) / target.numel(),
        }
        metrics = {
            f"loop_{i}_{i + 1}/{name}": value
            for name, values in stats.items()
            for i, value in enumerate(values, start=1)
        }
    return loss, metrics
