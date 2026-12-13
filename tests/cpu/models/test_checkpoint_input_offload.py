"""Exercise scoped checkpoint input offload and its re-enable lifecycle."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel, modeling_utils
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.checkpoint_input_offload import CheckpointInputOffload
from halo.models.gradient_checkpointing import (
    _bind_checkpoint_input_offload,
    active_recompute_scope,
    configure_nemotron_async_checkpoint_inputs,
    enable_scoped_gradient_checkpointing,
)

_CHECKPOINT_KWARGS = {"use_reentrant": True, "offload": True}


class CopyTestLayer(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
        self.replay_eligibility = []

    def forward(self, hidden, auxiliary):
        scope = active_recompute_scope()
        self.replay_eligibility.append(scope.reentrant_with_rng)
        return F.dropout(self.linear(hidden) + auxiliary, p=0.25, training=True)


class CopyTestModel(PreTrainedModel):
    supports_gradient_checkpointing = True
    main_input_name = "hidden_states"

    def __init__(self):
        super().__init__(PretrainedConfig())
        self.layers = nn.ModuleList(CopyTestLayer() for _ in range(4))

    def forward(self, hidden, auxiliary):
        for layer in self.layers:
            hidden = layer(hidden, auxiliary)
        return hidden


def _training_pass(model, inputs):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(19)
    hidden = inputs.detach().requires_grad_()
    auxiliary = torch.tensor(0.25, dtype=torch.bfloat16)
    output = model(hidden, auxiliary)
    output.float().square().sum().backward()
    return output.detach(), hidden.grad, tuple(p.grad for p in model.parameters()), torch.random.get_rng_state()


@pytest.mark.parametrize("routed_replay", [False, True])
def test_checkpoint_inputs_preserve_native_backward_and_both_enables(monkeypatch, routed_replay):
    monkeypatch.setattr(modeling_utils, "get_current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr("halo.models.gradient_checkpointing.plan_layers", lambda model: list(model.layers))
    torch.manual_seed(17)
    native, candidate = CopyTestModel(), CopyTestModel()
    candidate.load_state_dict(native.state_dict())
    for model in (native, candidate):
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs=_CHECKPOINT_KWARGS)
    sample = torch.randn((1, 4, 8), dtype=torch.bfloat16)
    copies = CheckpointInputOffload(
        torch.device("cpu"), sample.shape, len(candidate.layers), routed_replay=routed_replay
    )
    _bind_checkpoint_input_offload(candidate, copies)
    candidate._halo_checkpoint_input_offload = copies

    for retry, enable in enumerate(
        (
            None,
            candidate.gradient_checkpointing_enable,
            candidate.activation_checkpointing_enable,
        )
    ):
        if enable is not None:
            enable({"use_reentrant": True}, offload=True)
        expected = _training_pass(native, sample)
        actual = _training_pass(candidate, sample)
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1], expected[1])
        assert all(torch.equal(a, b) for a, b in zip(actual[2], expected[2], strict=True))
        assert torch.equal(actual[3], expected[3])
        assert copies.step == retry + 1
        copies.require_drained()
        assert all(
            layer._gradient_checkpointing_func._halo_checkpoint_input_offload is copies
            and layer.replay_eligibility == [routed_replay] * (2 * (retry + 1))
            for layer in candidate.layers
        )

    current = tuple(layer._gradient_checkpointing_func for layer in candidate.layers)
    with pytest.raises(ValueError, match="native offload"):
        candidate.activation_checkpointing_enable({"use_reentrant": True}, offload=False)
    assert current == tuple(layer._gradient_checkpointing_func for layer in candidate.layers)

    hidden = sample.detach().requires_grad_()
    pending = candidate(hidden, torch.tensor(0.25, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="Finish the current backward"):
        candidate.gradient_checkpointing_enable({"use_reentrant": True}, offload=True)
    pending.float().square().sum().backward()
    copies.require_drained()


def test_checkpoint_input_offload_is_opt_in_and_rejects_unmeasured_layout(monkeypatch):
    model = CopyTestModel()
    args = SimpleNamespace(per_device_train_batch_size=1, max_length=8192)
    monkeypatch.delenv("HALO_NEMOTRON_ASYNC_CHECKPOINT_INPUTS", raising=False)
    configure_nemotron_async_checkpoint_inputs(model, args)
    assert not hasattr(model, "_halo_checkpoint_input_offload")
    monkeypatch.setenv("HALO_NEMOTRON_ASYNC_CHECKPOINT_INPUTS", "1")
    with pytest.raises(ValueError, match="32K batch one"):
        configure_nemotron_async_checkpoint_inputs(model, args)


def test_shared_checkpoint_slots_keep_tail_and_refuse_stale_reads():
    copies = CheckpointInputOffload("cpu", (2, 16), 23, resident_tail=True)
    assert copies.restore is copies.stage and len(copies.host) == 21
    for step in range(3):
        for index in range(23):
            storage = copies.writable_stage(index)
            storage.fill_(23 * step + index)
            copies._publish(index, storage)
        with pytest.raises(RuntimeError, match="stale"):
            copies._take((step, 21))
        for index in reversed(range(23)):
            ticket = (step, index)
            restored = copies._take(ticket)
            assert torch.equal(restored, torch.full_like(restored, 23 * step + index))
            with pytest.raises(RuntimeError, match="aliases"):
                copies.release(ticket, (restored.view(-1),))
            copies.release(ticket, ())
        copies.require_drained()
        assert copies.step == step + 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
