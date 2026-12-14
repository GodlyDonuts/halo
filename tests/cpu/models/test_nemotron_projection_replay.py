#!/usr/bin/env python
"""Exercise the sparse projection queue with BF16 tensors and synchronous stand-ins for copy streams."""

from contextlib import nullcontext

import pytest
import torch

from halo.models.families import nemotron_projection_replay as replay


class _Stream:
    def wait_event(self, event):
        assert event.stream is not None


class _Event:
    def record(self, stream):
        self.stream = stream


@pytest.mark.parametrize("shape", [(2, 16384), (1, 32768)])
def test_sparse_projection_queue(shape, monkeypatch):
    count = 23
    producer = _Stream()
    original = torch.empty
    monkeypatch.setattr(replay, "INPUT_COLUMNS", 4)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: producer)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **k: original(*a, **k))
    queue = replay.ProjectionReplay(tuple(range(count)), shape, torch.device("cpu"), resident=True, spill=True)
    assert tuple(queue.cpu) == (2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18, 20)
    for update in range(2):
        values = []
        for i in range(count):
            queue.begin(i)
            x = torch.full(queue.shape, i + count * update, dtype=torch.bfloat16)
            queue.publish(i, x)
            values.append(x)
        assert not queue.pending
        with pytest.raises(RuntimeError, match="Out-of-order"):
            queue.take(2)
        for i in reversed(range(count)):
            y = queue.take(i)
            assert torch.equal(y, values[i])
            assert (y.data_ptr() != values[i].data_ptr()) == (i in queue.cpu)
        assert not queue.pending and not queue.ready and queue.index == 0 and queue.step == update + 1


def test_exchange_rejects_partial_or_short_schedules():
    with pytest.raises(ValueError, match="all 23"):
        replay.spill_indices((1, 16384), tuple(range(23)))
    with pytest.raises(ValueError, match="all 23"):
        replay.spill_indices((2, 16384), tuple(range(21)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
