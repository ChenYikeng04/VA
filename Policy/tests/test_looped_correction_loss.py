"""CPU checks for local correction losses and the shared LoopedGR00T graph."""

import unittest
from pathlib import Path

import torch
from hivebench.model.modules.action_model.looped_correction_loss import compute_correction_loss
from hivebench.model.modules.action_model.LoopedGR00T_ActionHeader import LoopedFlowmatchingActionHead
from omegaconf import OmegaConf


def make_head(mode, weight=0.5):
    root = Path(__file__).resolve().parents[2]
    cfg = OmegaConf.load(root / "Bench/Robotwin/train_files/vision_clip_looped_cs_robotwin.yaml")
    action = cfg.framework.action_model
    if mode is None:
        del action.correction_mode
    else:
        action.correction_mode = mode
    action.correction_weight = weight
    action.hidden_size = 16
    action.num_target_vision_tokens = 2
    action.num_inference_timesteps = 2
    action.diffusion_model_cfg.update(
        input_embedding_dim=16, num_attention_heads=2, attention_head_dim=8, cross_attention_dim=16,
    )
    return LoopedFlowmatchingActionHead(cfg)


class CorrectionLossTest(unittest.TestCase):
    def test_direction_overshoot_and_stopped_reference(self):
        # One draw per example, constant within each group. Include the hinge boundaries.
        x = torch.tensor([0., 0.5, 1., 1.5, 2., 3., -1.])
        current = x[:, None, None].expand(-1, 16, 14).requires_grad_()
        prev = torch.zeros_like(current, requires_grad=True)
        target = torch.ones_like(current)
        for mode, total, slopes in (
            ("s1", 2., [0, 0, 0, 0, 0, 0, -2]),
            ("s2", 6., [0, 0, 0, 0, 0, 4, -4]),
        ):
            loss, stats = compute_correction_loss([prev, current], target, mode)
            torch.testing.assert_close(loss, torch.tensor(total / len(x)))
            loss.backward()
            self.assertIsNone(prev.grad)
            expected = torch.tensor(slopes)[:, None, None].expand_as(current) / target.numel()
            torch.testing.assert_close(current.grad, expected)
            current.grad = None
            self.assertAlmostEqual(stats["loop_1_2/harm_rate"].item(), 2 / 7)
            self.assertAlmostEqual(stats["loop_1_2/overshoot_rate"].item(), 1 / 7)

    def test_group_before_hinge_and_hinge_before_reduction(self):
        prev = torch.zeros(2, 16, 14)
        current = torch.ones_like(prev)
        current[0, :4, :6] = -1  # One bad arm segment, unaffected by other groups or draw 2.
        current[0, 4:8, 12] = -1  # One bad gripper segment.
        current[0, 8, 6] = -1  # Outweighed by the other 23 elements of the same arm segment.
        for mode, penalty in (("s1", 2), ("s2", 3)):
            loss, stats = compute_correction_loss([prev, current], torch.ones_like(prev), mode)
            self.assertAlmostEqual(loss.item(), penalty * (24 + 4) / prev.numel())
            self.assertEqual(stats["loop_1_2/wrong_direction_rate"].item(), 2 / 32)

    def test_exit_weighting_and_recurrent_gradients(self):
        torch.manual_seed(42)
        condition, actions = torch.randn(2, 6, 16), torch.randn(2, 16, 14)
        for mode in ("s1", "s2"):
            head = make_head(mode)
            core, decoded = [], []
            last_core = head.model.transformer_blocks[head.model.pre + head.model.core - 1]
            with (
                last_core.register_forward_hook(lambda m, x, y, outputs=core: outputs.append(y)),
                head.action_decoder.register_forward_hook(lambda m, x, y, outputs=decoded: outputs.append(y)),
            ):
                out = head(condition, actions, return_loss_metrics=True)
            stats = out["loss_metrics"]
            pairs = [stats[f"loop_{i}_{i + 1}/correction_loss"] for i in range(1, 4)]
            expected = (pairs[0] + pairs[1]) / 3 + pairs[2]
            self.assertGreater(expected.item(), 0)
            torch.testing.assert_close(out["loss_total"], out["action_loss"] + 0.5 * expected)
            self.assertTrue(all(not v.requires_grad for v in stats.values()))
            correction = out["loss_total"] - out["action_loss"]
            first, hidden = torch.autograd.grad(correction, (decoded[0], core[0]))
            self.assertEqual(first.count_nonzero().item(), 0)
            self.assertGreater(hidden.norm().item(), 0)

    def test_baseline_gradients_and_inference(self):
        torch.manual_seed(42)
        condition, actions = torch.randn(2, 6, 16), torch.randn(2, 16, 14)
        baseline = make_head(None)
        for mode, weight in (("none", 0.5), ("s1", 0.), ("s2", 0.), ("s1", 0.5), ("s2", 0.5)):
            head = make_head(mode, weight)
            head.load_state_dict(baseline.state_dict(), strict=True)
            with torch.random.fork_rng(devices=[]):
                fm = baseline.train()(condition, actions)
            with torch.random.fork_rng(devices=[]):
                out = head.train()(condition, actions, return_loss_metrics=True)
            torch.testing.assert_close(out["action_loss"], fm, rtol=0, atol=0)
            if mode == "none" or weight == 0:
                expected = torch.autograd.grad(fm, tuple(baseline.parameters()), allow_unused=True)
                actual = torch.autograd.grad(out["loss_total"], tuple(head.parameters()), allow_unused=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            with torch.random.fork_rng(devices=[]):
                reference = baseline.eval().predict_action(condition)
            torch.testing.assert_close(head.eval().predict_action(condition), reference, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
