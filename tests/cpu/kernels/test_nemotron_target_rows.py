"""Protect the causal shift, ignored labels, live tile rounding and backward placement."""

import pytest
import torch

from halo.model_loading.liger import cross_entropy as ce


@pytest.mark.parametrize("active", [1, 127, 128, 129, 1023, 1024, 1025, 2046])
def test_early_rows_preserve_documents_and_gradients(monkeypatch, active):
    monkeypatch.setattr(ce, "SCORE_MODE", 4)
    x = torch.arange(4096, dtype=torch.float32).reshape(2, 1024, 2).requires_grad_()
    y = torch.full((2, 1024), -100, dtype=torch.int64)
    y[:, 0] = 42
    order = torch.arange(active)
    y[order % 2, 1 + order // 2] = order
    layout = ce._active_rows(y, None, -100)
    z, targets = ce._supervised_input(x, y, None, -100, selected_rows=layout)
    expected = torch.nn.functional.pad(y[:, 1:], (0, 1), value=-100)
    valid = expected != -100
    assert z.numel() == ((active + 127) // 128 * 128) * 2
    assert torch.equal(targets[targets != -100], expected[valid])
    assert torch.equal(z[targets != -100], x[valid])
    z[targets != -100].sum().backward()
    assert torch.equal(x.grad, valid[..., None].expand_as(x).float())
    shifted, row_ids = ce._active_rows(None, expected, -100)
    assert torch.equal(layout[0], shifted)
    assert torch.equal(layout[1], row_ids)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
