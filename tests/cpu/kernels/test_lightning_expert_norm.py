"""Prevent one autograd output handle from absorbing all three expert branches."""

import pytest
import torch
from torch import nn

from halo.kernels import lightning_expert_norm as kernel


class NemotronHRMSNorm(nn.Module):
    native_rms_casting_mode = "gemma"
    variance_epsilon = 1e-5

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2688, dtype=torch.bfloat16), requires_grad=False)


@pytest.mark.parametrize("rows", [1, 11, 128])
def test_replay_three_views(monkeypatch, rows):
    rng = torch.Generator().manual_seed(516)
    norm = NemotronHRMSNorm()
    x = torch.randn(2, rows, 2688, generator=rng).bfloat16().requires_grad_()
    norm.weight.copy_(torch.randn(2688, generator=rng))
    witness = tuple(torch.randn(x.shape, generator=rng).bfloat16() for _ in range(4))
    monkeypatch.setattr(kernel, "_ready", {x.device})

    def join(value, weight, inv, residual, routed, gate, shared):
        for seen, expected in zip((residual, routed, gate, shared), witness, strict=True):
            assert torch.equal(seen, expected)
        rstd = inv.view(*x.shape[:-1], 1)
        dy = ((shared + routed) + gate).float() * weight.float()
        normalized = value.float() * rstd
        dot = (dy * normalized).sum(-1, keepdim=True)
        dx = rstd / 2688 * (2688 * dy - normalized * dot)
        return residual + dx.bfloat16()

    monkeypatch.setattr(kernel, "_join", join)
    outs = kernel.expert_inputs(x, norm)
    assert [z.output_nr for z in outs] == [0, 1, 2, 3]
    assert len({z.data_ptr() for z in outs[1:]}) == 1
    expected = torch.nn.functional.rms_norm(x, (2688,), norm.weight, norm.variance_epsilon)
    assert all(torch.equal(z, expected) for z in outs[1:])
    grad = torch.autograd.grad(outs, x, witness)[0]
    skip, routed, gate, shared = witness
    ref = skip + torch.autograd.grad(expected, x, (shared + routed) + gate)[0]
    torch.testing.assert_close(grad, ref, rtol=0.016, atol=0.016)
    with pytest.raises(RuntimeError, match="frozen native Lightning"):
        kernel.expert_inputs(x.detach(), norm)
    norm.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="frozen native Lightning"):
        kernel.expert_inputs(x, norm)


def test_replay_requires_all_gradients():
    x = torch.zeros(2, 2688, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="four contiguous"):
        kernel._join(x, x[0], None, x, x, None, x)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
