import math

import torch
from _pisa_gate import gate_kept

from nunchux.attnbwd.backends._pisa_reference import pisa_forward
from nunchux.attnbwd.backends.pisa_cuda import pisa_cuda_backward

HEAD_WIDTH = 128
DENSITY = 0.25
ORDER = 2
SCALE = 1 / math.sqrt(HEAD_WIDTH)


class SinglePassPiSA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value):
        kept = gate_kept(query, key, value, SCALE, DENSITY).contiguous()
        output, lse = pisa_forward(query.float(), key.float(), value.float(), kept, SCALE, ORDER)
        output = output.to(query.dtype).contiguous()
        ctx.save_for_backward(query, key, value, output, lse.contiguous(), kept)
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        query, key, value, output, lse, kept = ctx.saved_tensors
        return pisa_cuda_backward(
            query,
            key,
            value,
            output,
            output_gradient.contiguous(),
            lse,
            kept,
            scale=SCALE,
            order=ORDER,
            single_pass=True,
        )


def pisa_attention(query, key, value):
    """The team kernel takes square operands. Each evaluation block uses the same learned memory."""
    assert key.shape == value.shape and query.shape[0] == key.shape[0]
    assert query.shape[2:] == key.shape[2:] and query.shape[-1] == HEAD_WIDTH
    assert query.dtype == key.dtype == value.dtype == torch.bfloat16
    assert key.shape[1] % 512 == 0 and query.shape[1] % key.shape[1] == 0
    blocks = [
        SinglePassPiSA.apply(block.contiguous(), key.contiguous(), value.contiguous())
        for block in query.split(key.shape[1], dim=1)
    ]
    return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=1)


if __name__ == "__main__":
    torch.manual_seed(22026)
    shape = (1, 512, 2, HEAD_WIDTH)
    query, key, value = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    ]
    upstream = torch.randn_like(query)
    output = pisa_attention(query, key, value)
    measured = torch.autograd.grad(output, (query, key, value), upstream)
    kept = gate_kept(query.detach(), key.detach(), value.detach(), SCALE, DENSITY)
    assert kept.shape == (2, 2, 1)
    reference_inputs = [tensor.detach().float().requires_grad_() for tensor in (query, key, value)]
    reference, _ = pisa_forward(*reference_inputs, kept, SCALE, ORDER)
    assert torch.equal(output, reference.to(torch.bfloat16))
    expected = torch.autograd.grad(reference, reference_inputs, upstream.float())
    for name, actual, oracle in zip(("dQ", "dK", "dV"), measured, expected, strict=True):
        relative_l2 = (actual.float() - oracle).norm() / oracle.norm()
        print(f"{name} relative L2 error against fp32 autograd: {relative_l2.item():.6f}")
        assert relative_l2.item() < 0.02
    with torch.no_grad():
        doubled = pisa_attention(torch.cat((query, query), dim=1), key, value)
        assert torch.equal(doubled, torch.cat((output, output), dim=1))
    print("PASS: true single-pass PiSA CUDA backward and two-block evaluation")
