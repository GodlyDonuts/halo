"""Check the chunk-size policy against the Liger rounding rule."""

import pytest
import triton

from halo.model_loading.liger.cross_entropy import frozen_head_chunk_multiplier


@pytest.mark.parametrize("rows", (1024, 1101, 4096, 8192, 16384, 32768, 65536))
def test_lightning_chunk_widening_respects_logits_budget(rows):
    width, vocab, itemsize = 2688, 131072, 2
    multiplier = frozen_head_chunk_multiplier(rows, width, vocab, itemsize)
    divisor = triton.cdiv(vocab, multiplier * width)
    chunk = min(rows, triton.next_power_of_2(triton.cdiv(rows, divisor)))
    if multiplier > 1:
        assert chunk * vocab * itemsize <= 256 * 1024**2
    if rows == 1024:
        assert triton.cdiv(rows, chunk) == 2
    if rows == 65536:
        assert multiplier == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
