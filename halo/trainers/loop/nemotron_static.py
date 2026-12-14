"""Keep stable EP1 LoRA traversals out of the critical path of each SFT update."""

import logging
from contextlib import contextmanager
from functools import partial

import torch
from torch import nn

from halo.env import env_flag
from halo.models.moe.balancing import iter_balancing_routers

logger = logging.getLogger(__name__)


class _StaticStep:
    """Share references only. Gradients, router counters and mode flags remain live."""

    def __init__(self, model, blocks, routers):
        self.model = model
        self.routers = routers
        self.params = tuple(model.parameters())
        self.layers = [(block, tuple(block.modules())) for block in blocks]
        self.registry = [(m, m._modules, m._parameters, len(m._modules), len(m._parameters)) for m in model.modules()]
        self.links = tuple(
            (table, key, value)
            for _, children, params, _, _ in self.registry
            for table in (children, params)
            for key, value in table.items()
        )
        self.mode_hits = self.clears = self.updates = 0
        if (
            not self.params
            or not self.layers
            or not self.routers
            or "_halo_static_sft" in vars(model)
            or "zero_grad" in vars(model)
            or type(model).zero_grad is not nn.Module.zero_grad
            or getattr(model, "_is_replica", False)
            or any(
                "train" in vars(m) or type(m).train is not nn.Module.train for _, family in self.layers for m in family
            )
        ):
            raise RuntimeError("Static Lightning SFT requires standard block train and model zero_grad methods.")

    def check(self):
        for m, children, params, n_children, n_params in self.registry:
            if (
                m._modules is not children
                or m._parameters is not params
                or len(children) != n_children
                or len(params) != n_params
            ):
                raise RuntimeError("Static Lightning module or parameter registration changed.")
        # Identity matters even for numerically identical scalar parameters.
        for table, key, value in self.links:
            if table.get(key, self) is not value:
                raise RuntimeError("Static Lightning module or parameter registration changed.")

    def train_block(self, block, family, mode=True):
        # Leave dtype changes, eval transitions and custom model-level train methods to the owner.
        if mode is True and all(m.training is True for m in family):
            self.mode_hits += 1
            return block
        return nn.Module.train(block, mode)

    def zero_grad(self, set_to_none=True):
        self.check()
        if set_to_none is not True:
            return nn.Module.zero_grad(self.model, set_to_none)
        for p in self.params:
            if p.grad is not None:
                p.grad = None
        self.clears += 1
        return None

    def step_routers(self, model):
        if model is not self.model:
            raise RuntimeError("Lightning router owner changed.")
        self.check()
        self.updates += 1
        return self.routers

    @contextmanager
    def bind(self):
        self.check()
        model = self.model
        model._halo_static_sft = self
        model.zero_grad = self.zero_grad
        try:
            for block, family in self.layers:
                block.train = partial(self.train_block, block, family)
            yield self
            self.check()
            if self.routers != tuple(iter_balancing_routers(model)):
                raise RuntimeError("Lightning balancing router selection changed.")
        finally:
            for block, _ in self.layers:
                vars(block).pop("train", None)
            del model.zero_grad
            del model._halo_static_sft


@contextmanager
def static_lightning_step(model, args):
    """Scope the caches to one trainer call, including exception cleanup."""
    if not env_flag("HALO_NEMOTRON_QAT_STATIC_STEP"):
        yield
        return
    blocks = tuple(m for m in model.modules() if type(m).__name__ == "NemotronHBlock")
    routers = tuple(iter_balancing_routers(model))
    if (
        not env_flag("HALO_NEMOTRON_QAT_FP8")
        or args.world_size != 1
        or args.gradient_accumulation_steps != 1
        or args.do_eval
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (9, 0)
        or tuple(b.layer_idx for b in blocks) != tuple(range(52))
        or len(routers) != 23
    ):
        raise RuntimeError("Static Lightning steps require one Hopper, native QAT and fixed EP1 SFT.")
    with _StaticStep(model, blocks, routers).bind() as plan:
        yield
        if not plan.mode_hits or not plan.clears or not plan.updates:
            raise RuntimeError("Static Lightning SFT did not use every cached traversal.")
        logger.info(
            "Lightning reused %d training subtrees, %d gradient rosters and %d balancing rosters.",
            plan.mode_hits,
            plan.clears,
            plan.updates,
        )
