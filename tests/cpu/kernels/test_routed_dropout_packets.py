"""Check the packed routed LoRA A launch and the Philox address convention."""

from types import SimpleNamespace

import pytest
import torch

from halo.kernels import routed_gather_dropout as dropout


@pytest.mark.parametrize("up", [False, True])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("capture", [False, True])
def test_routed_packet_contract(monkeypatch, up, paired, capture):
    width = 2688 if up else 1856
    source = torch.empty((2 if up else 12, width), dtype=torch.bfloat16)
    order = torch.arange(12) if up else None
    bits = torch.empty((12, width // 8), dtype=torch.uint8)
    calls = []

    class Probe:
        def __getitem__(self, grid):
            assert grid == (128,)
            return lambda *args, **kwargs: calls.append((args, kwargs))

    monkeypatch.setattr(dropout, "_WIDE_PACKET", paired)
    monkeypatch.setattr(dropout, "JOINED_ROWS", 1)
    monkeypatch.setattr(dropout, "triton", SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d))
    monkeypatch.setattr(dropout, "_cold_a_kernel", Probe())
    monkeypatch.setattr(dropout, "routed_row_tile_ends", lambda offsets: 19)
    seed = (1 << 64) - 17
    offset = (1 << 34) - 8
    intra = 12 if capture else None
    out = dropout._launch_cold_a(source, order, None, None, None, 132 * 2048, seed, offset, bits, intragraph=intra)
    assert len(calls) == 1
    args, kw = calls[0]
    assert args[5] == 19 and args[6] is out and args[7] is bits
    assert args[8:12] == ((-17, -1, -8, 3) if capture else (-17, -1, -2, 0))
    assert args[12:16] == (width, 132 * 2048, dropout.KEPT_PROBABILITY, dropout.SCALE)
    assert args[16:] == (64, 64 if paired else 32, 128, intra, not up, paired)
    assert kw == {"enable_fp_fusion": False, "num_warps": 4, "num_stages": 3}
    assert out.shape == (12, 32) and out.dtype == source.dtype


@pytest.mark.parametrize(("width", "sm", "tape"), [(1024, 132, True), (1856, 114, True), (2688, 132, False)])
def test_routed_packet_rejects_incompatible_layout(monkeypatch, width, sm, tape):
    monkeypatch.setattr(dropout, "_WIDE_PACKET", True)
    x = torch.empty((1, width), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="H100 SXM"):
        dropout._launch_cold_a(x, None, None, None, None, sm * 2048, 17, 4, object() if tape else None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
