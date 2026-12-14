"""The experimental diagonal schedule is limited to packed Lightning prefix gradients."""

import pytest
import torch

from halo.kernels import mamba_diagonal_adjoint as bands


class _Calls:
    def __init__(self):
        self.launched = []

    def __getitem__(self, grid):
        def launch(*args, **options):
            self.launched.append((grid, args, options))

        return launch


def _operands(batch, chunks):
    def sample(*dims, dtype=torch.bfloat16):
        return torch.empty((batch, chunks, *dims), dtype=dtype)

    b, c = (sample(8, 128, 128).transpose(2, 3) for _ in range(2))
    x = sample(64, 128, 64).transpose(2, 3)
    grad = sample(128, 64, 64)
    prefix = torch.empty((batch, 64, chunks, 128), dtype=torch.float32)
    return b, c, prefix, x, grad


@pytest.mark.parametrize("batch,chunks", [(1, 2), (2, 3)])
@pytest.mark.parametrize("turned", [False, True])
def test_diagonal_launch(monkeypatch, batch, chunks, turned):
    monkeypatch.setattr(bands, "_TURN_DX", turned)
    monkeypatch.setattr(bands, "_is_hopper", lambda device: True)
    monkeypatch.setattr(bands, "_record_bands", lambda *_: None)
    calls = _Calls()
    for name in ("_tile_owner_kernel", "_basis_gradient_kernel", "_sum_rates"):
        monkeypatch.setattr(bands, name, calls)
    args = _operands(batch, chunks)
    db, dc, dr, dx = bands.mamba_diagonal_adjoint(*args, prefix=True)
    assert len(calls.launched) == 3
    grid, inputs, opts = calls.launched[0]
    assert grid == (batch * chunks * 8 * 4,)
    assert inputs[-1] is turned and inputs[8] is None and inputs[9] is True
    assert inputs[2] is args[2] and inputs[4] is args[4] and inputs[6] is dx
    assert opts == {
        "num_warps": 8,
        "enable_fp_fusion": False,
        "num_stages": 1 if turned else 2,
        **({"maxnreg": 128} if turned else {}),
    }
    assert db.shape == dc.shape == args[0].shape
    assert db.dtype == dc.dtype == dr.dtype == torch.float32
    assert dr.shape == args[2].shape and dx.shape == args[3].shape and dx.dtype == torch.bfloat16


def test_reject_noncompact_diagonal(monkeypatch):
    monkeypatch.setattr(bands, "_TURN_DX", True)
    monkeypatch.setattr(bands, "_is_hopper", lambda device: True)
    b, c, rate, x, grad = _operands(1, 1)
    with pytest.raises(ValueError, match="matching scan gradients"):
        bands.mamba_diagonal_adjoint(b, c, rate, x, grad, prefix=False)
    for incoming, prefix in ((grad.float(), False), (grad.float(), True)):
        with pytest.raises(ValueError, match="needs packed BF16"):
            bands.mamba_diagonal_adjoint(b, c, rate, x, incoming, prefix=prefix)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
