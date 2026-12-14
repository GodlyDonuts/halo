"""Check BF16 scaling in the two native Lightning B-gradient GEMMs."""

import pytest
import torch

from halo.kernels.mamba_lora_residual import _rank_gradients


@pytest.mark.parametrize("columns", [2688, 10304])
@pytest.mark.parametrize("strided", [False, True])
def test_rank_alpha(columns, strided):
    generator = torch.Generator().manual_seed(127)

    def draw(m, n):
        return torch.randn(m, n, dtype=torch.bfloat16, generator=generator) * (1.0 / 32.0)

    dy = draw(128, columns + int(strided) * 64)[:, :columns]
    dy[:1].zero_()
    hidden = draw(128, 32)
    adapter = draw(columns, 32)
    saved = [t.clone() for t in (dy, hidden, adapter)]
    scaled = dy * 2.0
    reference = scaled @ adapter, scaled.T @ hidden
    got = _rank_gradients(hidden, adapter, dy)
    for value, expected in zip(got, reference, strict=True):
        assert torch.equal(value.view(torch.int16), expected.view(torch.int16))
    for t, snapshot in zip((dy, hidden, adapter), saved, strict=True):
        assert torch.equal(t, snapshot)
        assert all(v.data_ptr() != t.data_ptr() for v in got)


@pytest.mark.parametrize(
    "rows,cols,rank,dtype",
    [
        (128, 2688, 16, torch.bfloat16),
        (127, 2688, 32, torch.bfloat16),
        (128, 10305, 32, torch.bfloat16),
        (128, 10304, 32, torch.float16),
    ],
)
def test_invalid_rank_alpha(rows, cols, rank, dtype):
    with pytest.raises(ValueError, match="rank-32"):
        _rank_gradients(
            torch.empty((rows, rank), dtype=dtype),
            torch.empty((cols, rank), dtype=dtype),
            torch.empty((rows, cols), dtype=dtype),
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
