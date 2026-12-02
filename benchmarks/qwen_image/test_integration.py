"""CPU coverage of the actual Diffusers joint-attention path and optimizer wiring on a tiny synthetic backbone."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from attention import QwenDispatch, apply_unpadded, route_qwen_attention
from diffusers import QwenImageTransformer2DModel
from torch.nn.functional import scaled_dot_product_attention
from train import init_lora


def dense_oracle(method, q, k, v, density, grouping=None):
    return scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)


class TestQwenIntegration(unittest.TestCase):
    def test_masked_values_and_gradients(self):
        torch.manual_seed(1)
        q, k, v = [torch.randn(1, 6, 2, 128, requires_grad=True) for _ in range(3)]
        mask = torch.tensor([True, False, True, True, False, True]).reshape(1, 1, 1, 6)
        with patch("attention.apply_method", dense_oracle):
            observed = apply_unpadded("stub", q, k, v, mask, 0.25)
        expected = scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
        ).transpose(1, 2) * mask.reshape(1, 6, 1, 1)
        torch.testing.assert_close(observed, expected)
        for a, b in zip(
            torch.autograd.grad(observed.sum(), (q, k, v)),
            torch.autograd.grad(expected.sum(), (q, k, v)),
            strict=True,
        ):
            torch.testing.assert_close(a, b)

    def test_native_joint_attention_dispatch_and_lora(self):
        torch.manual_seed(10)
        tr = QwenImageTransformer2DModel(
            num_layers=2,
            attention_head_dim=128,
            num_attention_heads=2,
            in_channels=64,
            out_channels=16,
            joint_attention_dim=128,
            axes_dims_rope=[16, 56, 56],
        ).to(torch.bfloat16)
        hidden = torch.randn(1, 4, 64, dtype=torch.bfloat16)
        text = torch.randn(1, 3, 128, dtype=torch.bfloat16)
        kwargs = {
            "hidden_states": hidden,
            "timestep": torch.tensor([0.4], dtype=torch.bfloat16),
            "encoder_hidden_states": text,
            "encoder_hidden_states_mask": None,
            "img_shapes": [[(1, 2, 2)]],
            "return_dict": False,
        }
        with torch.no_grad():
            expected = tr(**kwargs)[0]
        params, _ = init_lora(tr, rank=2, seed=11)
        tr.enable_gradient_checkpointing()
        opt = torch.optim.AdamW(params, lr=0.001)
        with tempfile.TemporaryDirectory() as tmp:
            dispatch = QwenDispatch(
                "fake-cpu-oracle", 0.25, Path(tmp) / "capture.pt", "random-miniature", 2
            )
            dispatch.fixture_sigma = 0.4
            with patch("attention.apply_method", dense_oracle), route_qwen_attention(tr, dispatch):
                observed = tr(**kwargs)[0]
                torch.testing.assert_close(observed, expected, rtol=0.02, atol=0.02)
                self.assertEqual(dispatch.calls, 2)
                observed.float().square().mean().backward()
                self.assertTrue(
                    all(p.grad is not None and p.grad.isfinite().all() for p in params)
                )
                opt.step()
                self.assertGreaterEqual(dispatch.calls, 4)
                capture = torch.load(dispatch.fixture_path, weights_only=True)
                self.assertEqual(capture["metadata"]["layer"], 1)
                self.assertFalse(capture["q"].requires_grad)


if __name__ == "__main__":
    unittest.main()
