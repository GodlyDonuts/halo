"""Keep the adjacent E4M3 cast local to one cold expert or replayed backward."""

from types import SimpleNamespace

import pytest
import torch

from halo.kernels.lowp import lightning_rows as rows


def _data():
    x = torch.randn((12, 1856), dtype=torch.bfloat16)
    return x, x.to(torch.float8_e4m3fn), torch.ones(x.size(0))


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_joined_both_directions(mode, monkeypatch):
    monkeypatch.setattr(rows, "JOINED_ROWS", mode)
    with rows.expert_rows(False):
        if mode & 1:
            value, codes, scales = _data()
            rows.current_rows(False).publish(value, codes, scales)
            c, s = rows.current_rows(False).take(value.detach())
            assert c is codes and s is scales
    a, b = SimpleNamespace(), SimpleNamespace()
    with rows.expert_rows(True):
        if mode & 2:
            a.joined_rows = b.joined_rows = rows.current_rows(True)
    value, codes, scales = _data()
    with rows.backward_rows(b, True):
        if mode & 2:
            rows.current_rows(True).publish(value, codes, scales)
    with rows.backward_rows(a, False):
        if mode & 2:
            c, s = rows.current_rows(True).take(value.contiguous())
            assert c is codes and s is scales
    with pytest.raises(RuntimeError, match="phase"):
        rows.current_rows(True)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_joined_repr_version(index):
    data = _data()
    exchange = rows.RowExchange(True)
    exchange.publish(*data)
    data[index].zero_()
    with pytest.raises(RuntimeError, match="changed"):
        exchange.take(data[0])


def test_joined_ownership_and_order(monkeypatch):
    monkeypatch.setattr(rows, "JOINED_ROWS", 3)
    value, codes, scales = _data()
    with pytest.raises(RuntimeError, match="Missing W2"):
        with rows.expert_rows(False):
            pass
    with rows.expert_rows(True):
        exchange = rows.current_rows(True)
        ctx = SimpleNamespace(joined_rows=exchange)
        with pytest.raises(RuntimeError, match="nested"):
            with exchange.bind():
                pass
        with pytest.raises(RuntimeError, match="phase"):
            rows.current_rows(False)
    with pytest.raises(RuntimeError, match="out of order"):
        rows.backward_rows(ctx, False)
    with rows.backward_rows(ctx, True):
        exchange.publish(value, codes, scales)
        with pytest.raises(RuntimeError, match="producer"):
            exchange.publish(value, codes, scales)
    with pytest.raises(RuntimeError, match="changed"):
        exchange.take(value.clone())
    with rows.backward_rows(ctx, False):
        exchange.take(value)
    with pytest.raises(RuntimeError, match="repeated"):
        exchange.take(value)


def test_joined_two_autograd_nodes(monkeypatch):
    monkeypatch.setattr(rows, "JOINED_ROWS", 2)
    consumed = []

    class _Up(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.joined_rows = rows.current_rows(True)
            return x.clone()

        @staticmethod
        def backward(ctx, dz):
            with rows.backward_rows(ctx, False):
                codes, scales = rows.current_rows(True).take(dz)
                consumed.append((codes, scales))
            return dz.clone()

    class _Down(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.joined_rows = rows.current_rows(True)
            return x.clone()

        @staticmethod
        def backward(ctx, dy):
            dz = dy.clone()
            with rows.backward_rows(ctx, True):
                rows.current_rows(True).publish(dz, dz.to(torch.float8_e4m3fn), torch.ones(dz.size(0)))
            return dz

    value = _data()[0].requires_grad_()
    outputs = []
    for _ in range(5):
        with rows.expert_rows(True):
            outputs.append(_Down.apply(_Up.apply(value)))
    for i, out in enumerate(reversed(outputs), start=1):
        upstream = torch.randn_like(value)
        (adj,) = torch.autograd.grad(out, value, upstream)
        assert len(consumed) == i and torch.equal(upstream, adj)
        a, s = consumed[-1]
        assert torch.equal(a.view(torch.uint8), adj.to(torch.float8_e4m3fn).view(torch.uint8))
        assert torch.equal(s, torch.ones(adj.size(0)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
