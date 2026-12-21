"""CPU regression tests for the action-only CoT history buffer."""

import unittest
from itertools import pairwise

import torch

from hivebench.model.modules.action_model.LoopCoTActionOnlyGR00T_ActionHeader import LoopCoTActionOnlyDiT


def make_model(**kwargs):
    return LoopCoTActionOnlyDiT(
        global_token_count=32, action_horizon=16, group_pe_scale=0.2,
        loop_split=(2, 2, 2), num_loops=4, num_layers=6, attention_modulation="none",
        interleave_self_attention=True, cross_attention_dim=16, positional_embeddings=None,
        num_attention_heads=2, attention_head_dim=8, dropout=0.0, **kwargs,
    )


class ActionHistoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.inputs = (torch.randn(2, 48, 16), torch.randn(2, 5, 16), torch.tensor([100, 500]))

    def trace(self, model):
        # With a single cross/self pair in the Core, these hooks fire once per round.
        states, rounds = [], []
        first, last = model.transformer_blocks[model.pre:model.pre + model.core]
        with (
            first.register_forward_pre_hook(lambda _, args: states.append(args[0])),
            last.register_forward_pre_hook(lambda _, args: rounds.append(args)),
        ):
            exits = model(*self.inputs, return_exits=True)
        return states, rounds, torch.stack(exits)

    def test_joint_snapshots_and_gradients(self):
        for mode in ("state", "delta"):
            with self.subTest(mode=mode):
                model = make_model(history_mode=mode)
                self.assertFalse(model.history_detach)
                states, rounds, outputs = self.trace(model)
                self.assertEqual(len(rounds), 4)
                self.assertIsNone(rounds[0][-1])
                snapshots = []
                for i in range(1, 4):
                    current = states[i][:, -16:]
                    snapshots.append(current if mode == "state" else current - states[i - 1][:, -16:])
                    history = rounds[i][-1]
                    self.assertTrue(history.requires_grad)
                    torch.testing.assert_close(history, torch.cat(snapshots, dim=1), rtol=0, atol=0)

                # Check both ends of the first difference, including the direct -G0 path.
                actual = torch.autograd.grad(rounds[1][-1].sum(), states[:2], retain_graph=True)
                expected = torch.autograd.grad(snapshots[0].sum(), states[:2], retain_graph=True)
                torch.testing.assert_close(actual, expected)

                detached = make_model(history_mode=mode, history_detach=True)
                detached.load_state_dict(model.state_dict(), strict=True)
                active, stored, other = self.trace(detached)
                torch.testing.assert_close(outputs, other, rtol=0, atol=0)
                self.assertTrue(all(not args[-1].requires_grad for args in stored[1:]))
                # Detaching the buffer must leave the recurrent state and attention trainable.
                key = detached.transformer_blocks[detached.pre + 1].attn1.to_k.weight
                for grad in torch.autograd.grad(other[-1, :, -16:, 0].sum(), (active[0], key)):
                    self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_joint_delta_attention(self):
        model = make_model(history_mode="delta")
        block = model.transformer_blocks[model.pre + 1]
        q, k, v = [], [], []
        with (
            block.attn1.to_q.register_forward_pre_hook(lambda _, args: q.append(args[0])),
            block.attn1.to_k.register_forward_pre_hook(lambda _, args: k.append(args[0])),
            block.attn1.to_v.register_forward_pre_hook(lambda _, args: v.append(args[0])),
        ):
            _, rounds, _ = self.trace(model)
        self.assertEqual([x.size(1) for x in q], [48] * 4)
        for projections in (k, v):
            self.assertEqual([x.size(1) for x in projections], [48, 64, 80, 96])
        for i, (active, mask, _, _, temb, pos, history) in enumerate(rounds[1:], 1):
            end = 32 + 16 * i
            expected_mask = torch.zeros(1, 1, 48, end + 16)
            expected_mask[:, :, :32, 32:end] = -torch.inf
            torch.testing.assert_close(mask, expected_mask)
            packed = torch.cat((active[:, :32], history, active[:, 32:]), dim=1)
            z = block.norm1(packed, temb)
            torch.testing.assert_close(v[i], z)
            torch.testing.assert_close(k[i], z + pos * z.square().mean(-1, keepdim=True).sqrt())
            torch.testing.assert_close(q[i], torch.cat((k[i][:, :32], k[i][:, end:]), dim=1))

    def test_history_attention_preserves_relative_delta(self):
        for independent in (False, True):
            with self.subTest(independent=independent):
                model = make_model(history_attention=True, history_mode="delta", history_independent_qkv=independent)
                states, rounds, _ = self.trace(model)
                actions = [x[:, -16:] for x in states]
                expected = [(b - a) / a.square().mean(-1, keepdim=True).sqrt() for a, b in pairwise(actions)]
                torch.testing.assert_close(rounds[-1][-1], torch.cat(expected, dim=1))

    def test_mode_compatibility(self):
        state = make_model()
        delta = make_model(history_mode="delta")
        legacy = make_model(history_mode="joint")
        delta.load_state_dict(state.state_dict(), strict=True)
        legacy.load_state_dict(state.state_dict(), strict=True)
        torch.testing.assert_close(state(*self.inputs), legacy(*self.inputs), rtol=0, atol=0)
        torch.testing.assert_close(state(*self.inputs, num_loops=1), delta(*self.inputs, num_loops=1))
        with self.assertRaisesRegex(ValueError, "history_mode"):
            make_model(history_mode="unknown")
        with self.assertRaisesRegex(ValueError, "history_independent_qkv"):
            make_model(history_independent_qkv=True)


if __name__ == "__main__":
    unittest.main()
