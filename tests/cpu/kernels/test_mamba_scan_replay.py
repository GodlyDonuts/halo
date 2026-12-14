"""Admission, ownership and gradient links on the compact Lightning scan cache."""

from dataclasses import replace

import pytest
import torch

from halo.kernels.mamba_scan_replay import ScanPacket


def sample(batch=1):
    def data(*shape):
        return torch.zeros((batch, 1, *shape), dtype=torch.bfloat16)

    return ScanPacket(
        data(128, 64, 64),
        data(8, 128, 8, 64).transpose(2, 3),
        data(8, 128, 512).flatten(0, 2),
        data(8, 128, 128),
        data(8, 128, 128),
    )


def args(packet):
    batch = packet.off.size(0)
    x = packet.diagonal.flatten(1, 2).clone().requires_grad_()
    dt = torch.ones(batch, 128, 64, requires_grad=True)
    rate = torch.ones(batch, 64, 1, 128, requires_grad=True)
    prefix = torch.ones_like(rate, requires_grad=True)
    bases = tuple(t.transpose(2, 3).clone().requires_grad_() for t in (packet.basis_b, packet.basis_c))
    return x, dt, rate, torch.ones(64), prefix, bases, (x.detach(), dt.detach(), rate.detach())


@pytest.mark.parametrize("batch", [1, 2])
def test_cache_restores_primal_storage_and_gradient_edges(batch):
    packet = sample(batch)
    state = {}
    with torch.no_grad():
        packet.store(state)
        with pytest.raises(RuntimeError, match="first-pass"):
            packet.store(state)
    operands = args(packet)
    diag, off, direct, edge = ScanPacket.replay(state, *operands)
    assert diag.data_ptr() == packet.diagonal.data_ptr()
    assert off.data_ptr() == packet.off.data_ptr()
    assert not state
    assert all(t.requires_grad for t in (diag, off, direct, edge))
    assert direct.shape == operands[0].shape and edge.shape == off.shape
    with pytest.raises(RuntimeError, match="Missing"):
        ScanPacket.replay(state, *operands)


def test_cache_rejects_changed_slot_and_invalid_operands():
    p = sample()
    state = {}
    with pytest.raises(RuntimeError, match="first-pass"):
        p.store(state)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="first-pass"):
            replace(p, history=p.history.float()).store(state)
        p.store(state)
        p.basis_c.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        ScanPacket.replay(state, *args(p))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
