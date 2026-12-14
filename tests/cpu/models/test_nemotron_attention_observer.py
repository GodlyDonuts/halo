"""Exercise observer ownership across a reentrant Lightning attention checkpoint."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.models.families import nemotron_mamba_lora as adapters


def test_observed_qo_checkpoint_preserves_dropout_and_requires_adjoint(monkeypatch):
    monkeypatch.setattr(adapters, "ATTENTION_MASK", True)
    monkeypatch.setattr(adapters, "enabled_attention_product", lambda shape: True)
    a = nn.Linear(16, 4, bias=False)
    b = nn.Linear(4, 16, bias=False)
    dropout = nn.Dropout(0.05)
    layer = SimpleNamespace(
        lora_A={"default": a},
        lora_B={"default": b},
        lora_dropout={"default": dropout},
        lora_variant={"default": adapters._AttentionVariant()},
        scaling={"default": 2.0},
        get_base_layer=lambda: a,
    )
    observed = []
    marker = dropout.register_forward_pre_hook(lambda *args: observed.append(True))
    x = torch.randn(1, 8, 16)
    result = torch.randn_like(x)
    rng = torch.get_rng_state()
    with torch.no_grad():
        expected = result + b(a(dropout(x))) * 2.0
        end = torch.get_rng_state()
        torch.set_rng_state(rng)
        actual = adapters._AttentionVariant.forward(layer, active_adapter="default", x=x, result=result)
    assert observed == [True, True]
    assert torch.equal(actual, expected)
    assert torch.equal(torch.get_rng_state(), end)
    with pytest.raises(RuntimeError, match="cannot bypass"):
        adapters._AttentionVariant.forward(layer, active_adapter="default", x=x, result=result)
    marker.remove()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
