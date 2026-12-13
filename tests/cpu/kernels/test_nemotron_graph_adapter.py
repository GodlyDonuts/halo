"""Check the live Philox reservation and the retained A/B schedule without a GPU."""

import ctypes

import pytest
import torch

from halo.kernels import native_philox, routed_a_adjoint, routed_gather_dropout, routed_up_projection


def _reserve(status, seed, offset, intra):
    def reserve(_index, advance, seed_ptr, offset_ptr, intra_ptr, _message, _size):
        assert advance > 0 and advance % 4 == 0
        for pointer, value in ((seed_ptr, seed), (offset_ptr, offset), (intra_ptr, intra)):
            if pointer is not None:
                ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint64))[0] = value
        return status

    return reserve


def test_reservation_words_and_addresses():
    seed = 2**64 - 17
    offset = 2**32 - 4
    eager = _reserve(0, seed, offset, 0)
    assert native_philox.reserve_graph_philox(eager, 0, 8) == (seed, offset, None)
    assert native_philox.reserve_native_philox(eager, 0, 8) == (seed, offset)
    graph = _reserve(1, 2**47, 2**47 + 8, 12)
    assert native_philox.reserve_graph_philox(graph, 0, 8) == (2**47, 2**47 + 8, 12)
    with pytest.raises(RuntimeError, match="status"):
        native_philox.reserve_native_philox(graph, 0, 8)


@pytest.mark.parametrize("words", [(1, 0, 8, 4), (1, 8, 12, 0), (1, 8, 16, 2), (0, 1, 9, 0), (-1, 1, 8, 0)])
def test_invalid_graph_words(words):
    with pytest.raises(RuntimeError, match="Philox"):
        native_philox.reserve_graph_philox(_reserve(*words), 0, 4)


@pytest.mark.parametrize("tokens", [2048, 4096])
@pytest.mark.parametrize("up", [True, False])
def test_graph_adapter_schedule(monkeypatch, tokens, up):
    rows = 6 * tokens
    width = 2688 if up else 1856
    x = torch.empty((tokens if up else rows, width), dtype=torch.bfloat16)
    order = torch.empty(rows, dtype=torch.int64) if up else None
    w = x.new_empty((128, width, 32))
    counts = torch.empty(128, dtype=torch.int32)
    schedule = torch.empty(256, dtype=torch.int32)
    threads = 132 * 2048
    seen = []

    def reserve(_reserve_fn, _index, advance):
        assert advance == 4 * ((rows * width + 4 * threads - 1) // (4 * threads))
        seen.append("reserve")
        return 16, 24, 0

    def launch(source, ordered, clean, weight, offsets, n, seed, offset, bits, *, intragraph):
        assert source is x and ordered is order and weight is w and offsets is counts
        assert up == (clean is not None)
        assert bits.shape == (rows, width // 8) and bits.dtype == torch.uint8
        assert (n, seed, offset, intragraph) == (threads, 16, 24, 0)
        seen.append("project")
        return x.new_empty((rows, 32))

    mod = routed_gather_dropout
    monkeypatch.setattr(mod, "_graph_reservations", {x.device: (threads, None)})
    monkeypatch.setattr(mod, "_note_graph", lambda *args: None)
    monkeypatch.setattr(mod, "reserve_graph_philox", reserve)
    monkeypatch.setattr(mod, "_launch_cold_a", launch)
    with pytest.raises(ValueError, match="Expected warmed"):
        mod.graph_adapter(x, order, w[:1], counts)
    assert not seen
    clean, h, mask = mod.graph_adapter(x, order, w, counts)
    assert clean.shape == (rows, width) and (clean is x) != up
    assert h.shape == (rows, 32)
    assert seen == ["reserve", "project"]

    adj = routed_a_adjoint
    monkeypatch.setattr(adj, "_warmed", {(x.device, width)})
    monkeypatch.setattr(adj, "QAT_GRAPH_A", True)
    monkeypatch.setattr(adj, "_report", lambda *args: None)
    monkeypatch.setattr(adj, "_launch", lambda *args: args[-1])
    for bad in (None, schedule[:128], schedule.to(torch.int64)):
        with pytest.raises(ValueError, match="Expected warmed"):
            adj.direct_a_gradient(x, order, mask, h, counts, schedule=bad)
    assert adj.direct_a_gradient(x, order, mask, h, counts, schedule=schedule) is schedule


def test_graph_w2_keeps_the_native_activation_dtype(monkeypatch):
    mod = routed_up_projection
    raw = torch.tensor([[-2.0, 0.5, 3.0]], dtype=torch.bfloat16)
    expected = raw.relu().square()
    native = mod.relu_squared

    def activation(value):
        assert not torch.is_autocast_enabled(value.device.type)
        return native(value)

    class ReachedAdapter(Exception):
        pass

    def adapter(source, order, weight, offsets):
        assert order is None and torch.is_autocast_enabled(source.device.type)
        torch.testing.assert_close(source, expected, rtol=0, atol=0)
        raise ReachedAdapter

    monkeypatch.setattr(mod, "QAT_GRAPH_A", True)
    monkeypatch.setattr(mod, "relu_squared", activation)
    monkeypatch.setattr(mod, "graph_adapter", adapter)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ReachedAdapter):
        mod.routed_down_projection(raw, None, None, None, None, 0.05, 2.0, activate_inside=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
