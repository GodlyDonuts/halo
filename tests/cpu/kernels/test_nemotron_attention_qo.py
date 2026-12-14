"""Check frozen Q/O selection and the key/value isolation boundary."""

import pytest
import torch

from halo.kernels.lowp import mamba_fp8 as products


@pytest.mark.parametrize("shape", [(4096, 2688), (2688, 4096)])
def test_attention_requires_a_warmed_owner(monkeypatch, shape):
    monkeypatch.setattr(products, "ATTENTION_QO", True)
    w = torch.empty(shape, device="meta", dtype=torch.float8_e4m3fn)
    assert products.enabled_attention_product(w.shape)
    with pytest.raises(RuntimeError, match="bank or forward coverage"):
        products.mamba_input_gradient(None, w, attention=True)
    monkeypatch.setattr(products, "ATTENTION_QO", False)
    assert not products.enabled_attention_product(w.shape)


def test_key_value_projections_and_other_products_stay_separate(monkeypatch):
    monkeypatch.setattr(products, "ATTENTION_QO", True)
    assert not products.enabled_attention_product((10304, 2688))
    assert not products.enabled_attention_product((3712, 2688))
    w = torch.ones((256, 2688), dtype=torch.bfloat16)
    x = torch.ones((2, 256), dtype=w.dtype)
    assert not products.enabled_attention_product(w.shape)
    assert torch.equal(products.mamba_input_gradient(x, w, attention=True), x @ w)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
