"""Gate derivative and storage lifetime for the native FP8 Lightning checkpoint path."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.families import nemotron_expert_tape as tape
from halo.kernels import routed_down_replay as replay


def test_fixed_dropout_gate_identity():
    rng = torch.Generator().manual_seed(419)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    raw = sample(17, 96)
    raw[0].zero_()
    raw.requires_grad_()
    gates = sample(17).sigmoid().requires_grad_()
    x = raw.relu().square()
    mask = (sample(*x.shape) > -1.5).double() / 0.95
    base = x @ sample(96, 128)
    adapter = ((x * mask) @ sample(96, 32)) @ sample(32, 128)
    loss = ((base + 2 * adapter) * gates[:, None] * sample(17, 128)).sum()
    dx, dg = torch.autograd.grad(loss, (raw, gates))
    torch.testing.assert_close((raw * dx).sum(1) / (2 * gates), dg, rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize(
    "batch,length", [(1, 8192), (17, 1024), (9, 2048), (4, 4096), (2, 8192), (1, 16384), (2, 16384), (1, 32768)]
)
def test_scratch_only_replay(monkeypatch, batch, length):
    stream = SimpleNamespace(cuda_stream=18)
    for name in ("QAT_RELU2_GATE", "QAT_FP8", "PACKED_ROUTED_DROPOUT", "IMPLICIT_W2", "COLD_DOWN_A", "DIRECT_DOWN_A"):
        monkeypatch.setattr(replay, name, True)
    monkeypatch.setattr(replay, "_FUSED_NATIVE_DROPOUT", False)
    monkeypatch.setattr(replay, "is_hopper_grouped_lora_device", lambda device: True)
    monkeypatch.setattr(replay, "warm_pinned_down_activation_adjoint", lambda device, packed: None)
    monkeypatch.setattr(replay, "warm_relu_squared", lambda device: None)
    monkeypatch.setattr(replay, "_HIDDEN", 1)
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda model: None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setenv("HALO_NEMOTRON_RESIDENT_MAMBA", "1")
    slots = 1 if batch * length == 32768 else 2

    def build():
        return replay.PinnedRoutedDownArena(
            torch.device("cpu"),
            23,
            share_staging=True,
            slots=slots,
            mixed=True,
            sequence_tokens=length,
            batch_size=batch,
        )

    monkeypatch.setenv("HALO_NEMOTRON_RESIDENT_W2", "1")
    with pytest.raises(ValueError, match="replaces W2"):
        build()
    monkeypatch.delenv("HALO_NEMOTRON_RESIDENT_W2")
    arena = build()
    assert not arena._host and not arena._host_index and not arena._retained and not arena.reproject
    assert arena._cold is arena._replay and len(arena._cold) == slots
    arena.expert_adjoints = 0
    for step in range(2):
        ticket = torch.arange(23) + 23 * step
        for layer in range(23):
            t = ticket[layer]
            buf = arena.cold_buffer(layer)
            arena.publish(layer, buf, replay._Frame(t, t, t))
            arena.cold_consumer_finished(layer)
        with pytest.raises(RuntimeError, match="out-of-order"):
            arena.take(21, ticket[21], ticket[21])
        for layer in reversed(range(23)):
            t = ticket[layer]
            buf, hidden = arena.take(layer, t, t)
            assert torch.equal(hidden, t)
            assert arena.gradient_slot(layer, step, buf).data_ptr() == buf.data_ptr()
            arena.expert_adjoints += 1
            arena.release_after_router_adjoint(layer, step)
            arena.note_down_adjoint(layer, step, True)
            with pytest.raises(RuntimeError, match="stale"):
                arena.release_after_router_adjoint(layer, step)
        assert arena.down_adjoints == 23 * (step + 1)


@pytest.mark.parametrize("gate,slots,allowed", [(True, 23, True), (True, 22, False), (False, 23, False)])
def test_long_mask_tape(monkeypatch, gate, slots, allowed):
    monkeypatch.setattr(tape, "QAT_RELU2_GATE", gate)
    monkeypatch.setattr(tape, "_RESIDENT", slots)

    def allocate(device, shape, layers, *, resident_tail, slots):
        assert layers == slots == 23 and resident_tail and device.type == "cuda"
        return shape[0] * 2 * slots

    monkeypatch.setattr(tape, "CheckpointInputOffload", allocate)
    args = (torch.device("cuda:0"), 32768, 23, 6, 1856)
    if allowed:
        assert tape.make_pool(*args) == 32768 * 23 * 6 * (2688 + 1856) // 8
    else:
        with pytest.raises(ValueError, match="Unexpected resident"):
            tape.make_pool(*args)


@pytest.mark.parametrize("sparse", [False, True])
def test_selected_expert_derivative(monkeypatch, sparse):
    """The input derivative must cover the selected sigmoid entries in original routing order."""
    monkeypatch.setattr(tape, "_SPARSE_DX", sparse)
    rng = torch.Generator().manual_seed(822)
    x = torch.randn(9, 32, generator=rng).bfloat16().requires_grad_()
    w = torch.randn(128, 32, generator=rng).bfloat16()
    scores = (x.float() @ w.float().T).sigmoid()
    ids = scores.detach().topk(6, sorted=False).indices
    probs = scores.gather(1, ids)
    frame = SimpleNamespace(ids=ids, selected=probs.detach())
    dy = torch.randn(probs.shape, generator=rng)
    ref = torch.autograd.grad(probs, x, dy)[0]
    calls = []

    def selected(ds, choices, weight):
        calls.append(choices)
        return (weight[choices].float() * ds.unsqueeze(-1)).sum(1).bfloat16()

    monkeypatch.setattr(tape, "selected_rows", selected)
    out = tape._GateEdge.apply(x, w, frame)
    result = torch.autograd.grad(out, x, dy)[0]
    torch.testing.assert_close(result, ref, rtol=0, atol=0)
    assert len(calls) == int(sparse)
    if sparse:
        torch.testing.assert_close(calls[0], ids)


@pytest.mark.parametrize(
    "fp8, k, layers, width", [(False, 6, 23, 1856), (True, 5, 23, 1856), (True, 6, 22, 1856), (True, 6, 23, 2048)]
)
def test_sparse_launch_rejects_incompatible_router(monkeypatch, fp8, k, layers, width):
    monkeypatch.setattr(tape, "_SPARSE_DX", True)
    monkeypatch.setattr(tape, "_RESIDENT", 0)
    monkeypatch.setattr(tape, "QAT_FP8", fp8)
    with pytest.raises(ValueError, match="Sparse router gradients"):
        tape.make_pool(torch.device("cuda:0"), 16384, layers, k, width)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
