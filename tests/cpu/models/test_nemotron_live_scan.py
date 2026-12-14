"""Exercise projection aliases, saved tensor hooks, and scan materialization in a retained mixer."""

from contextlib import nullcontext

import pytest
import torch

from halo.models.families import nemotron_live_scan as live


class _Queue:
    def __init__(self):
        self.device = torch.device("cpu")
        self.step = 0
        self.shape = (2, 3, 20)
        self.pending = {}

    def begin(self, index):
        assert index == len(self.pending)

    def publish(self, index, t):
        assert index not in self.pending and t.shape == self.shape and t.is_contiguous() and not t.requires_grad
        self.pending[index] = t.clone()

    def take(self, index):
        assert index == len(self.pending) - 1
        if index == 0:
            self.step += 1
        return self.pending.pop(index)


def _operands(x, b, c, dt, decay):
    return x * dt, x * decay, b.clone(), c.clone()


def _layer(projected, other, frame=None):
    gate, conv, step = projected.split([8, 8, 4], -1)
    values = conv.square()
    dt = step.sum(-1, keepdim=True).mul(0.125)
    decay = dt.sin()
    inputs = (values, values, values, dt, decay)
    with torch.no_grad():
        diag, summary, _, packed = _operands(*inputs)
    if frame is not None:
        frame.prepare(inputs, diag, summary, packed)
    first = other.transpose(1, 2) * diag.transpose(1, 2)
    second = other.flatten(0, 1) * summary.flatten(0, 1)
    third = (other * packed) + (other.transpose(1, 2) * packed.transpose(1, 2)).transpose(1, 2)
    if frame is not None:
        frame.finish_scan()
    return first.transpose(1, 2) + second.view_as(values) + third + values + dt + gate.square()


def test_projection_and_scan_rebuild_once(monkeypatch):
    calls = []

    def prepare(*args):
        calls.append(1)
        return _operands(*args)

    monkeypatch.setattr(live, "_prepare_scan", prepare)
    pool = _Queue()
    a = torch.linspace(-1, 1, 120, dtype=torch.bfloat16).view(pool.shape)
    b = torch.linspace(1, -1, 48, dtype=torch.bfloat16).view(2, 3, 8)
    for step in range(2):
        outputs = []
        frames = []
        for use in (False, True):
            x = a.clone().requires_grad_()
            y = b.clone().requires_grad_()
            z = y
            for i in range(3):
                frame = live.LiveScan(pool, i) if use else None
                with frame.capture() if use else nullcontext():
                    z = _layer(x * 0.5, z, frame)
                if use:
                    frames.append(frame)
            outputs.append((z.detach(), *torch.autograd.grad(z.sum(), (x, y))))
        for ref, current in zip(*outputs, strict=True):
            assert torch.equal(ref.view(torch.int16), current.view(torch.int16))
        assert not pool.pending and pool.step == step + 1 and len(calls) == 3 * pool.step
        assert all(f.inputs is None and not f.live and not f.rebuilt for f in frames)


def test_live_scan_checks_saved_version_and_lifetime():
    pool = _Queue()
    frame = live.LiveScan(pool, 0)
    value = torch.ones(8)
    saved = frame.pack(value)
    value.add_(1)
    with pytest.raises(RuntimeError, match="changed before backward"):
        frame.unpack(saved)
    x = torch.ones(pool.shape, dtype=torch.bfloat16)
    ignored = frame.pack(x)
    assert not pool.pending and frame.unpack(ignored).data_ptr() == x.data_ptr()
    alias = x[..., :8]
    ticket = frame.pack(alias)
    with pytest.raises(RuntimeError, match="Stale"):
        frame.unpack(ticket)
    x.mul_(0)
    frame.closed = True
    with pytest.raises(RuntimeError, match="changed after capture"):
        frame.unpack(ticket)


def test_live_scan_rejects_partial_rebuild():
    frame = live.LiveScan(_Queue(), 0)
    values = [torch.ones((2, 3, 8), dtype=torch.bfloat16) for _ in range(5)]
    frame.prepare(values, *_operands(*values)[:2], values[2])
    with pytest.raises(RuntimeError, match="duplicate"):
        frame.prepare(values, *values[:3])
    with pytest.raises(RuntimeError, match="consumers"):
        frame.finish_scan()


@pytest.mark.parametrize("omit_summary", [False, True])
def test_inline_scan_keeps_only_the_shared_basis(omit_summary):
    pool = _Queue()
    frame = live.LiveScan(pool, 0)
    x = torch.ones(pool.shape, dtype=torch.bfloat16)
    diag, summary, c = [torch.ones((2, 3, 8), dtype=torch.bfloat16) for _ in range(3)]
    with frame.capture():
        ticket = frame.pack(x[..., :8])
        frame.prepare((), diag, None if omit_summary else summary, c, inline=True)
        for t in (diag,) if omit_summary else (diag, summary):
            with pytest.raises(RuntimeError, match="expanded input"):
                frame.pack(t)
        first = frame.pack(c)
        with pytest.raises(RuntimeError, match="same C basis"):
            frame.finish_scan()
        second = frame.pack(c.transpose(1, 2))
        frame.finish_scan()
    assert frame.inputs is None and frame.basis_saves == 2
    assert frame.unpack(second).data_ptr() == c.data_ptr()
    c.zero_()
    with pytest.raises(RuntimeError, match="changed"):
        frame.unpack(first)
    assert torch.equal(frame.unpack(ticket), x[..., :8])
    assert not frame.live and not frame.rebuilt


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
