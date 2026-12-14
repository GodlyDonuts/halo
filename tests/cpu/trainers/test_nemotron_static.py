"""Keep static traversal equivalent to native mode, gradient and balancing behavior."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.callbacks.balancing import BalancingBiasCallback
from halo.models.moe.balancing import iter_balancing_routers
from halo.trainers.loop.nemotron_static import _StaticStep


def _model():
    blocks = nn.Sequential(*(nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.05)) for _ in range(3)))
    for layer in blocks:
        layer.register_buffer("balancing_biases", torch.zeros(4))
        layer.expert_load_counter = torch.arange(4, dtype=torch.float32)
    blocks[1][0].weight = blocks[0][0].weight
    blocks[2][0].bias.requires_grad_(False)
    return blocks


def _plan(model):
    return _StaticStep(model, tuple(model), tuple(iter_balancing_routers(model)))


def _one_step(model, optimizer, callback, n, x):
    assert model.train() is model
    assert all(m.training for m in model.modules())
    model.zero_grad()
    assert all(p.grad is None for p in model.parameters())
    y = model(x)
    y.sum().backward()
    values = [y.detach(), torch.get_rng_state()]
    values.extend(p.grad.clone() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    for i, m in enumerate(model):
        m.expert_load_counter.add_((torch.arange(4) + n + i) % 3)
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=n), control=None, model=model)
    values.extend(t.clone() for t in model.state_dict().values())
    values.extend(m.expert_load_counter.clone() for m in model)
    values.extend(t.clone() for state in optimizer.state.values() for t in state.values())
    return values


def test_static_updates():
    torch.manual_seed(719)
    original = _model()
    fixed = copy.deepcopy(original)
    a, b = [torch.optim.AdamW(m.parameters()) for m in (original, fixed)]
    ca, cb = BalancingBiasCallback(), BalancingBiasCallback()
    with _plan(fixed).bind() as plan:
        for n in range(1, 13):
            if n == 3:
                original.eval()
                fixed.eval()
            if n == 7:
                for m in (original, fixed):
                    m[1][1].eval()
                    m[2][0].bias.grad = torch.ones(4)
            x = torch.randn(11, 4)
            rng = torch.get_rng_state()
            left = _one_step(original, a, ca, n, x)
            torch.set_rng_state(rng)
            right = _one_step(fixed, b, cb, n, x)
            for u, v in zip(left, right, strict=True):
                assert torch.equal(u, v)
        assert plan.mode_hits == 32 and plan.clears == 12 and plan.updates == 12
        fixed.zero_grad(set_to_none=False)
        assert all(p.grad is None or p.grad.count_nonzero() == 0 for p in fixed.parameters())
    assert "zero_grad" not in vars(fixed) and all("train" not in vars(m) for m in fixed)


@pytest.mark.parametrize("kind", ["child", "parameter", "scalar", "registration", "router", "interrupt"])
def test_static_rejects_mutation(kind):
    model = _model()
    model.register_parameter("scalar", nn.Parameter(torch.zeros(())))
    with pytest.raises(RuntimeError, match="Lightning|interrupt"):
        with _plan(model).bind():
            if kind == "child":
                model[1][1] = nn.Dropout(0.05)
            elif kind == "scalar":
                model.scalar = nn.Parameter(torch.zeros(()))
            elif kind == "parameter":
                model[0][0].weight = nn.Parameter(model[0][0].weight.detach().clone())
            elif kind == "registration":
                model[0].new_layer = nn.Identity()
            elif kind == "router":
                del model[1].expert_load_counter
            else:
                raise RuntimeError("interrupt")
    assert "zero_grad" not in vars(model) and "_halo_static_sft" not in vars(model)
    assert all("train" not in vars(m) for m in model)


def test_static_respects_overrides():
    model = _model()
    model[0][1].train = lambda mode: None
    with pytest.raises(RuntimeError, match="standard"):
        _plan(model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
