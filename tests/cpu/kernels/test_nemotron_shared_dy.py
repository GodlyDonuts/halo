"""The shared token adjoint must still apply each independent gate exactly once."""

import pytest
import torch

from halo.kernels import nemotron_fp8


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("rows", [384, 49152, 98304, 110592, 196608])
@pytest.mark.parametrize("span", [1, 3])
def test_w2_gradient_code_rows(monkeypatch, shared, rows, span):
    monkeypatch.setattr(nemotron_fp8, "_PANELS", (2, 4, span, 1))
    monkeypatch.setattr(nemotron_fp8, "QAT_RELU2_GATE", True)
    monkeypatch.setattr(nemotron_fp8, "QAT_SHARED_DY", shared)
    x = torch.empty(rows, 2688, dtype=torch.bfloat16, device="meta")
    latent = x.new_empty((rows, 32))
    mask = x.new_empty((rows, 232), dtype=torch.uint8)
    out = x.new_empty((rows, 1856))
    gradient = x.new_empty((rows // 6, 2688))
    route, gate = x.new_empty(rows, dtype=torch.int64), x.new_empty(rows)
    offsets = x.new_empty(128, dtype=torch.int32)
    gates_seen = []

    def encode(g, slot, order, gates, _result, codes, scales):
        assert g is gradient and slot is x and order is route and gates is gate
        assert codes.shape == (rows // 6 if shared else rows, 2688)
        assert scales.shape == (codes.size(0),) and scales.dtype == torch.float32
        gates_seen.append("cast")

    def execute(*args):
        assert args[2] is latent and args[6] is out
        assert args[9].dtype == torch.int32
        assert args[13] is (route if shared else None)
        assert args[18] is (gate if shared else None)
        assert args[19:] == (span,)
        gates_seen.append("contract")

    class Gate:
        def __getitem__(self, grid):
            assert grid == (rows,)

            def apply(_raw, dx, gates, _result, **_kw):
                assert dx is out and gates is gate
                gates_seen.append("gate")

            return apply

    monkeypatch.setattr(nemotron_fp8, "_weighted_rows", encode)
    monkeypatch.setattr(nemotron_fp8, "execute", execute)
    monkeypatch.setattr(nemotron_fp8, "_relu2_gate_vjp", Gate())
    monkeypatch.setattr(nemotron_fp8, "_note", lambda *_: None)
    monkeypatch.setattr(nemotron_fp8, "_note_shared", lambda *_: None)
    actual = nemotron_fp8.project_fp8(
        x,
        x.new_empty((128, 1856, 2688), dtype=torch.float8_e4m3fn),
        latent,
        x.new_empty((128, 1856, 32)),
        offsets,
        offsets,
        out,
        ((rows + 127) // 128 + 127) * 8,
        128,
        x.new_empty(128, dtype=torch.float32),
        mask=mask,
        raw=torch.empty_like(out),
        router=(gradient, route, gate, torch.empty_like(gate)),
    )
    assert actual is out and gates_seen == ["cast", "contract", "gate"]


def test_gate_multiplies_only_the_frozen_term():
    gen = torch.Generator().manual_seed(1086)
    x = torch.randn(31, 128, dtype=torch.float64, generator=gen)
    w = torch.randn(6, 128, 32, dtype=torch.float64, generator=gen)
    gate = torch.rand(31, 6, dtype=torch.float64, generator=gen).softmax(1)
    rank = torch.randn(31, 6, 32, dtype=torch.float64, generator=gen)
    original = torch.einsum("tgi,gij->tgj", x[:, None] * gate[..., None], w) + rank
    shared = torch.einsum("ti,gij->tgj", x, w) * gate[..., None] + rank
    torch.testing.assert_close(original, shared, atol=1e-13, rtol=1e-13)
    assert not torch.allclose(original, shared * gate[..., None])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
