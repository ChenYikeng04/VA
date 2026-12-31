"""CPU checks for the Looped and AGVQ action-loss diagnostics."""

import unittest

import torch
from omegaconf import OmegaConf

from hivebench.model.modules.action_model.LoopedGR00T_ActionHeader import LoopedFlowmatchingActionHead


def make_head(guided=False, loops=4, deep_supervision=True):
    config = dict(
        action_model_type="DiT-B", loop_split=[2, 4, 2], num_loops=loops, attention_modulation="none",
        action_guided_query=guided, agvq_start_loop=2, agvq_query_mode="current", agvq_visual_only=True,
        deep_supervision=deep_supervision, action_dim=3, action_horizon=4, future_action_window_size=3,
        state_dim=0, hidden_size=16, num_target_vision_tokens=2, add_pos_embed=False,
        num_inference_timesteps=2, noise_beta_alpha=1.5, noise_beta_beta=1.0, noise_s=0.999,
        num_timestep_buckets=1000,
        diffusion_model_cfg=dict(
            num_layers=8, input_embedding_dim=16, num_attention_heads=2, attention_head_dim=8,
            interleave_self_attention=True, cross_attention_dim=16, positional_embeddings=None,
        ),
    )
    return LoopedFlowmatchingActionHead(OmegaConf.create({"framework": {"action_model": config}, "trainer": {}}))


class LoopedLossMetricsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.condition = torch.randn(2, 6, 16)
        self.actions = torch.randn(2, 4, 3)

    def test_metrics_match_each_exit_and_preserve_gradients(self):
        for guided in (False, True):
            with self.subTest(guided=guided):
                head = make_head(guided)
                # Replay the same noise, flow time and dropout masks on both paths.
                with torch.random.fork_rng(devices=[]):
                    velocity = self.actions - torch.randn_like(self.actions)
                with torch.random.fork_rng(devices=[]):
                    original = head(self.condition, self.actions, num_visual_tokens=4)
                    grads = torch.autograd.grad(original, tuple(head.parameters()))

                exits = []
                with head.action_decoder.register_forward_hook(lambda _, args, y: exits.append(y[:, -4:].detach())):
                    out = head(self.condition, self.actions, num_visual_tokens=4, return_loss_metrics=True)
                self.assertEqual(len(exits), 4)
                metrics = out["loss_metrics"]
                self.assertEqual(set(metrics), {f"exit_{i}/action_loss" for i in range(1, 5)})
                for i, prediction in enumerate(exits, 1):
                    value = metrics[f"exit_{i}/action_loss"]
                    self.assertFalse(value.requires_grad)
                    torch.testing.assert_close(value, (prediction - velocity).square().mean(), rtol=0, atol=0)
                self.assertIs(out["loss_total"], out["action_loss"])
                torch.testing.assert_close(out["action_loss"], original, rtol=0, atol=0)
                actual = torch.autograd.grad(out["loss_total"], tuple(head.parameters()))
                torch.testing.assert_close(actual, grads, rtol=0, atol=0)

    def test_single_decoded_exit_uses_actual_loop_number(self):
        for loops, deep in ((1, True), (3, False)):
            with self.subTest(loops=loops, deep_supervision=deep):
                head = make_head(loops=loops, deep_supervision=deep)
                out = head(self.condition, self.actions, return_loss_metrics=True)
                key = f"exit_{loops}/action_loss"
                self.assertEqual(list(out["loss_metrics"]), [key])
                torch.testing.assert_close(out["loss_metrics"][key], out["action_loss"], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
