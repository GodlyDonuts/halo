"""Test the frozen four-tap projection's autograd edges and refusal policy on CPU."""

import pytest
import torch

from halo.kernels import mamba_split_conv as split


def _inputs():
    rng = torch.Generator().manual_seed(761)
    return tuple(
        torch.randn(shape, generator=rng, dtype=torch.bfloat16) for shape in ((2, 128, 10304), (6144, 4), (6144,))
    )


def _convolve(x, weight, bias, activation):
    assert activation == "silu"
    return (x.transpose(1, 2).contiguous() + bias * weight[:, 3]).transpose(1, 2)


def test_projected_forward_and_input_gradient(monkeypatch):
    z, weight, bias = _inputs()
    z.requires_grad_()
    monkeypatch.setattr(split, "_warmed", {z.device})
    fields = split.projected_conv(z, weight, bias, _convolve)
    gate, x, dt = z.split((4096, 6144, 64), -1)
    y = _convolve(x.transpose(1, 2), weight, bias, activation="silu").transpose(1, 2)
    expected = gate, *y.split((4096, 1024, 1024), -1), dt
    for a, b in zip(fields, expected, strict=True):
        assert a.stride() == b.stride()
        assert torch.equal(a, b)
    seen = []

    class Launch:
        def __getitem__(self, grid):
            assert grid == (8, 41, 2)

            def apply(base, w, offset, g, h, b, c, d, out, length, rows, width, **opts):
                assert (base.data_ptr(), base.stride()) == (x.data_ptr(), x.stride())
                assert w.data_ptr() == weight.data_ptr() and offset.data_ptr() == bias.data_ptr()
                assert (length, rows, width) == (128, 16, 256)
                assert opts == {"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False}
                seen.append(grid)
                out.copy_(torch.cat((g, h, b, c, d), -1))

            return apply

    monkeypatch.setattr(split, "_projected_dx", Launch())
    grads = [torch.full_like(y, j + 1, memory_format=torch.contiguous_format) for j, y in enumerate(fields)]
    (observed,) = torch.autograd.grad(fields, z, grads)
    (expected_grad,) = torch.autograd.grad(expected, z, grads)
    assert seen == [(8, 41, 2)] and torch.equal(observed, expected_grad)


def test_split_conv_requires_frozen_warmed_inputs(monkeypatch):
    z, w, b = _inputs()
    monkeypatch.setattr(split, "_warmed", set())
    with pytest.raises(RuntimeError, match="warmed"):
        split.projected_conv(z, w, b, _convolve)
    with pytest.raises(RuntimeError, match="Hopper"):
        split.warm_projected_conv(z.device)
    monkeypatch.setattr(split, "_warmed", {z.device})
    for args in (
        (z, w.clone().requires_grad_(), b),
        (z, w, b.clone().requires_grad_()),
        (z, w, None),
        (z[..., :-1], w, b),
        (z.transpose(0, 1), w, b),
        (z.float(), w, b),
        (z, w[:, :3], b),
    ):
        with pytest.raises(RuntimeError, match="frozen"):
            split.projected_conv(*args, _convolve)
    with pytest.raises(RuntimeError, match="channel-last"):
        split.projected_conv(z, w, b, lambda x, *a, **kw: x.contiguous())


def test_split_conv_backward_rejects_incomplete_or_misaligned_rows(monkeypatch):
    z, w, b = _inputs()
    monkeypatch.setattr(split, "_projected_dx", None)
    x = z[..., 4096:10240]
    grads = [z.new_empty((2, 128, n)) for n in (4096, 4096, 1024, 1024, 64)]
    for src in (x.contiguous(), x[:, :127], z[..., 4097:10241]):
        with pytest.raises(RuntimeError, match="aligned"):
            split._launch(src, w, b, grads)
    for invalid in [None, grads[2].float(), grads[2].transpose(0, 1), grads[2][:, :, :1].expand_as(grads[2])]:
        with pytest.raises(RuntimeError, match="aligned"):
            split._launch(x, w, b, [*grads[:2], invalid, *grads[3:]])


def test_gate_lands_once_in_private_projection(monkeypatch):
    z, weight, bias = _inputs()
    monkeypatch.setattr(split, "GATE_VIEW", True)
    monkeypatch.setattr(split, "_warmed", {z.device})
    z.requires_grad_()
    parts = split.projected_conv(z, weight, bias, _convolve)
    grads = [split.gate_gradient(parts[0]).fill_(7)]
    grads.extend(torch.full_like(x, i + 1, memory_format=torch.contiguous_format) for i, x in enumerate(parts[1:]))
    owner = grads[0]._base
    assert owner is not None and owner.shape == z.shape
    assert owner.data_ptr() != z.data_ptr()
    for wrong in (grads[0].contiguous(), z.detach()[..., :4096], torch.empty_like(z)[..., :4096], owner[..., 1:4097]):
        with pytest.raises(RuntimeError, match="original gate view"):
            split._destination(wrong, 2, 128)

    class Launch:
        def __getitem__(self, grid):
            assert grid == (8, 25, 2)

            def apply(x, w, offset, gate, h, b, c, d, out, length, rows, width, **opts):
                assert gate is None and out is owner
                out[..., 4096:].copy_(torch.cat((h, b, c, d), dim=-1))

            return apply

    monkeypatch.setattr(split, "_projected_dx", Launch())
    (observed,) = torch.autograd.grad(parts, z, grads)
    assert observed.data_ptr() == owner.data_ptr()
    assert torch.equal(observed, torch.cat(grads, -1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
