"""Validate the complete pointer table before any guarded in-place write."""

import pytest
import torch

from halo.kernels import nemotron_grouped_lora as grouped
from halo.kernels.nemotron_clip import _check, _round_scale, guard_clip, local_clip_norm


def test_gradient_spans():
    x = torch.empty(64, dtype=torch.bfloat16)
    a, b = x[:32], x[32:]
    assert _check([b, a], x.device) == [b.data_ptr(), 32, a.data_ptr(), 32]
    for bad in [[], [x, a], [x[:48], b], [x, x], [x[1:]], [x.float()], [x[::2]], [x[:0]]]:
        with pytest.raises(ValueError):
            _check(bad, x.device)
    with pytest.raises(ValueError):
        _check([x.requires_grad_(True)], x.device)


def test_guarded_clip_requires_initialized_hopper():
    with pytest.raises(RuntimeError, match="single-Hopper"):
        guard_clip([torch.ones(10, dtype=torch.bfloat16)], torch.tensor(1.0), torch.tensor(0.0))


def test_gradient_scalar_promotion():
    x = torch.arange(-4096, 4096, dtype=torch.float32).bfloat16()
    scalar = torch.tensor(1.2818).reciprocal()
    rounded = _round_scale(x, scalar)
    expected = x.clone()
    torch._foreach_mul_([expected], scalar)
    assert torch.equal((x.float() * (scalar.bfloat16().float() if rounded else scalar)).bfloat16(), expected)
    with pytest.raises(RuntimeError, match="distinguish"):
        _round_scale(x, torch.tensor(1.0))


def test_clip_is_warmed_through_prebuilt_qat_bank(monkeypatch):
    seen = []
    gpu = torch.device("cuda:0")
    monkeypatch.setattr(grouped, "is_hopper_grouped_lora_device", lambda device: True)
    monkeypatch.setattr(grouped, "_warmed_devices", {gpu})
    monkeypatch.setattr(grouped, "warm_guarded_clip", seen.append)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    grouped.warm_nemotron_grouped_lora(torch.device("cuda"))
    assert seen == [gpu]


def test_local_fold_requires_a_warmed_single_rank():
    with pytest.raises(RuntimeError, match="local norm folding"):
        local_clip_norm([torch.ones(17, dtype=torch.bfloat16)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
