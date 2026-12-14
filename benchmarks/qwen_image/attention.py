"""Route the joint Qwen image/text attention kernel, preserving the native projections, RoPE and output paths."""

from contextlib import contextmanager
from pathlib import Path

import torch


def apply_unpadded(method, query, key, value, mask, density, grouping=None):
    assert query.shape == key.shape == value.shape and query.ndim == 4
    assert query.shape[0] == 1, "The single-prompt study has batch size one."
    if mask is None:
        return apply_method(method, query, key, value, density, grouping)
    assert mask.shape == (1, 1, 1, query.shape[1]) and mask.dtype == torch.bool
    # Qwen supplies a key validity mask. Invalid text slots are padding and never contribute to the loss.
    positions = mask[0, 0, 0].nonzero(as_tuple=True)[0]
    assert positions.numel() > 0
    args = [x.index_select(1, positions) for x in (query, key, value)]
    output = apply_method(method, *args, density, grouping)
    return torch.zeros_like(query).index_copy(1, positions, output)


def apply_method(method, query, key, value, density, grouping=None):
    q, k, v = (x.contiguous() for x in (query, key, value))
    if method == "vc":
        from nunchux.attnbwd.backends.vc_triton import vc_attention

        return vc_attention(q, k, v, block_size=128)
    if method == "vc-cuda":
        from nunchux.attnbwd.vc import vc_attention

        # The fp64 forward model overflows on Qwen's largest scores; the FP8 kernel rescales.
        return vc_attention(q, k, v, grouping=grouping, fwd="cuda")
    if method == "fa4":
        from flash_attn.cute import flash_attn_func

        return flash_attn_func(q, k, v, causal=False)[0]
    from proposal_baselines import baseline_attention

    return baseline_attention(method, q, k, v, density=density)


class QwenDispatch:
    def __init__(self, method, density, fixture_path, model_revision, expected_layers):
        self.method = method
        self.density = density
        self.fixture_path = Path(fixture_path)
        self.revision = model_revision
        self.expected_layers = expected_layers
        self.calls = 0
        self.fixture_sigma = None
        self.groupings = None  # vc-cuda: one reused value grouping per layer
        if method == "vc-cuda":
            from nunchux.attnbwd.vc import ValueGrouping

            self.groupings = [ValueGrouping(kernel=True) for _ in range(expected_layers)]

    def __call__(
        self, query, key, value, *, attn_mask, dropout_p, is_causal, backend, parallel_config
    ):
        assert not is_causal and dropout_p == 0 and parallel_config is None
        assert query.shape[-1] == 128 and query.dtype == key.dtype == value.dtype == torch.bfloat16
        layer = self.calls % self.expected_layers
        if self.fixture_sigma is not None and layer == self.expected_layers // 2:
            # This phase is the initial training forward, after rotary embeddings and before any update.
            assert attn_mask is None, "The single prompt should already have its padding removed."
            positions = (
                torch.linspace(0, key.shape[1] - 1, min(512, key.shape[1]), device=key.device)
                .round()
                .long()
            )
            fixture = {
                name: x.detach().index_select(1, positions)[:, :, :4, :].cpu().contiguous()
                for name, x in (("q", query), ("k", key), ("v", value))
            }
            fixture["metadata"] = {
                "model": "Qwen/Qwen-Image",
                "model_revision": self.revision,
                "layer": layer,
                "step": 0,
                "sigma": self.fixture_sigma,
                "unmasked_tokens": key.shape[1],
                "selected_indices": positions.cpu().tolist(),
                "heads": list(range(min(key.shape[2], 4))),
                "stream_order": "text first, then image",
                "method": self.method,
            }
            torch.save(fixture, self.fixture_path)
            self.fixture_sigma = None
        self.calls += 1
        grouping = self.groupings[layer] if self.groupings else None
        return apply_unpadded(self.method, query, key, value, attn_mask, self.density, grouping)


@contextmanager
def route_qwen_attention(transformer, dispatch):
    # The pinned native processor applies Q/K normalization, rotary embeddings, joint concatenation and
    # image/text output projections. Swapping only its dispatch function keeps those operations intact.
    # Each study process owns one pipeline and never runs another Qwen transformer concurrently.
    from diffusers.models.transformers import transformer_qwenimage as impl

    blocks = transformer.transformer_blocks
    assert len(blocks) == dispatch.expected_layers
    assert all(
        type(block.attn.processor) is impl.QwenDoubleStreamAttnProcessor2_0 for block in blocks
    )
    previous = impl.dispatch_attention_fn
    impl.dispatch_attention_fn = dispatch
    try:
        yield
    finally:
        impl.dispatch_attention_fn = previous
