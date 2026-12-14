"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results. Also
the input a reentrant checkpoint needs for its layer's trainable parameters to take a gradient, and the forward
replacement that keeps a transformers layer checkpointing."""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from collections.abc import Callable

import torch
import torch.nn as nn
from torch.utils._pytree import tree_leaves
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag, env_non_negative_int
from halo.models.checkpoint_input_offload import CheckpointInputOffload
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.config_access import get_config_field
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

_local = threading.local()


def _stack() -> list[RecomputeScope]:
    """Per thread, as the recompute pass runs on an autograd engine thread."""
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    return stack


class RecomputeScope:
    """``slot(owner, name)`` hands out that owner's cache dict in call order within the pass: the first pass creates
    slots, the recompute re-reads them positionally. Keyed by checkpoint frame, as a 1F1B pipeline schedule keeps
    several microbatches in flight and the non-reentrant checkpoint runs both passes with grad enabled."""

    __slots__ = ("_slots", "_cursors", "_pass", "grad_enabled", "reentrant_with_rng")

    def __init__(self, *, reentrant_with_rng: bool = False):
        self._slots: dict[tuple[int, str], list[dict]] = {}
        self._cursors: dict[tuple[int, str], int] = {}
        self._pass = 0
        # Read before the checkpoint's internal no_grad, so this tells a training microbatch from a no_grad reference
        # or eval forward through the same checkpointed block.
        self.grad_enabled = torch.is_grad_enabled()
        self.reentrant_with_rng = reentrant_with_rng

    @property
    def is_recompute(self) -> bool:
        return self._pass > 1

    def slot(self, owner: object, name: str) -> dict:
        key = (id(owner), name)
        index = self._cursors.get(key, 0)
        self._cursors[key] = index + 1
        slots = self._slots.setdefault(key, [])
        if index == len(slots):
            if self.is_recompute:
                raise RuntimeError(
                    f"{type(owner).__name__}: checkpoint recompute reached call {index + 1} of "
                    f"'{name}' but the original forward made only {len(slots)} — the recompute took "
                    f"a different path than the forward it must reproduce."
                )
            slots.append({})
        return slots[index]

    def __enter__(self) -> RecomputeScope:
        self._pass += 1
        self._cursors.clear()
        _stack().append(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        _stack().pop()
        # The last pass that reads the slots; the reentrant checkpoint keeps this scope until the loss is dropped, and
        # with it every layer's replay cache, DeepEP receive buffers included.
        if self.is_recompute:
            self._slots.clear()
        return False


def current_graph_task() -> int:
    """``-1`` outside backward."""
    return torch._C._current_graph_task_id()


def in_backward_pass() -> bool:
    """A training forward reaching a layer here is a checkpoint recompute (the signal torch's FSDP2 uses)."""
    return current_graph_task() != -1


def active_recompute_scope() -> RecomputeScope | None:
    stack = _stack()
    return stack[-1] if stack else None


def counts_toward_expert_load() -> bool:
    """Inside a scope, the original pass of a grad-driven invocation; outside one, a grad-enabled pass, as a frozen
    reference forward would skew the balance. The scope's outer grad mode is read, as the reentrant checkpoint runs its
    original forward under ``no_grad``."""
    scope = active_recompute_scope()
    if scope is not None:
        return scope.grad_enabled and not scope.is_recompute
    return torch.is_grad_enabled()


def scoped_checkpoint_func(inner: Callable) -> Callable:
    """Wrapping the installed function keeps the checkpoint kwargs the model resolved, ``use_reentrant`` above all."""
    if getattr(inner, "_ep_scoped", False):
        return inner

    # A forwarding wrapper can alter the kwargs even if it exposes __wrapped__.
    known_checkpoint = inner is checkpoint
    checkpoint_kwargs = {}
    if type(inner) is functools.partial and inner.func is checkpoint and not inner.args:
        known_checkpoint = True
        checkpoint_kwargs = inner.keywords

    return _wrap_checkpoint(inner, known_checkpoint, checkpoint_kwargs)


def _wrap_checkpoint(inner: Callable, known_checkpoint: bool, checkpoint_kwargs: dict) -> Callable:
    @functools.wraps(inner)
    def scoped(function: Callable, *args, **kwargs):
        scope = RecomputeScope(
            reentrant_with_rng=(
                known_checkpoint
                and kwargs.get("use_reentrant", checkpoint_kwargs.get("use_reentrant")) is True
                and kwargs.get("preserve_rng_state", checkpoint_kwargs.get("preserve_rng_state", True)) is True
            )
        )

        # Keep the binding and its copy owner intact. Prepare a fresh callable per invocation.
        prepare = scoped._halo_prepare_replay
        if scope.grad_enabled and prepare is not None:
            function = prepare(function)

        def in_scope(*call_args, **call_kwargs):
            with scope:
                return function(*call_args, **call_kwargs)

        return inner(in_scope, *args, **kwargs)

    scoped._halo_prepare_replay = None
    scoped._ep_scoped = True
    return scoped


def install_recompute_scopes(model) -> int:
    """Run after the model's own ``gradient_checkpointing_enable``. Returns the checkpoint functions now scoped,
    already-scoped ones included, so a caller re-enabling GC can tell scopes in place from no checkpoint function."""
    installed = 0
    for module in model.modules():
        inner = getattr(module, "_gradient_checkpointing_func", None)
        if inner is None:
            continue
        module._gradient_checkpointing_func = scoped_checkpoint_func(inner)
        installed += 1
    return installed


def _split_enable_kwargs(
    gradient_checkpointing_kwargs: dict | None, every_n_layers: int = 1, offload: bool = False
) -> tuple[dict | None, int, bool, list[int] | None]:
    """Remove Halo's layer policy before the remaining options reach ``torch.utils.checkpoint``."""
    kwargs = dict(gradient_checkpointing_kwargs or {})
    every_n_layers = kwargs.pop("every_n_layers", every_n_layers)
    offload = kwargs.pop("offload", offload)
    retained_indices = kwargs.pop("retain_decoder_layers", None)
    return kwargs or None, every_n_layers, offload, retained_indices


def _retained_decoder_layers(model: nn.Module, indices: list[int] | None) -> tuple[GradientCheckpointingLayer, ...]:
    if indices is None:
        return ()
    if not isinstance(indices, (list, tuple)) or any(type(index) is not int for index in indices):
        raise ValueError("retain_decoder_layers must be a list of zero-based decoder layer indices.")
    if not indices:
        return ()
    layers = plan_layers(model)
    if not layers:
        raise ValueError(f"{type(model).__name__} has no checkpointable text decoder layer list.")
    if len(set(indices)) != len(indices) or any(not 0 <= index < len(layers) for index in indices):
        raise ValueError(f"retain_decoder_layers must contain unique indices from 0 through {len(layers) - 1}.")
    return tuple(layers[index] for index in indices)


def _validate_checkpoint_input_policy(kwargs, every_n_layers, offload, retained_indices) -> None:
    options = kwargs or {}
    if (
        offload is not True
        or every_n_layers != 1
        or retained_indices
        or options.get("use_reentrant") is not True
        or options.get("preserve_rng_state", True) is not True
        or options.keys() - {"use_reentrant", "preserve_rng_state"}
    ):
        raise ValueError(
            "Async checkpoint inputs require all decoder layers, native offload, and RNG-preserving reentrant checkpoints."
        )


def _native_checkpoint_input_bindings(layers, copies=None):
    settings = []
    owned = []
    for layer in layers:
        wrapped = getattr(layer, "_gradient_checkpointing_func", None)
        owned.append(copies is not None and getattr(wrapped, "_halo_checkpoint_input_offload", None) is copies)
        if not layer.gradient_checkpointing or not getattr(wrapped, "_ep_scoped", False):
            raise RuntimeError("Async checkpoint inputs require every decoder's scoped checkpoint.")
        if owned[-1]:
            continue
        inner = inspect.unwrap(wrapped)
        if type(inner) is not functools.partial or inner.args:
            raise RuntimeError("Async checkpoint inputs require the native Transformers offload binding.")
        function = inner.func
        if (
            function.__module__ != "transformers.modeling_utils"
            or function.__qualname__ != "PreTrainedModel._activation_checkpointing_enable.<locals>.checkpoint_func"
            or function.__globals__.get("checkpoint") is not checkpoint
            or inspect.getclosurevars(function).nonlocals.get("device_type") != "cuda"
        ):
            raise RuntimeError("Async checkpoint inputs require Transformers' native CUDA pinned-host checkpoint.")
        _validate_checkpoint_input_policy(inner.keywords, 1, True, None)
        settings.append(dict(inner.keywords))
    if any(owned) and not all(owned):
        raise RuntimeError("Checkpoint input offload expects all decoder bindings to change together.")
    return settings


def _bind_checkpoint_input_offload(model: nn.Module, copies: CheckpointInputOffload) -> None:
    layers = plan_layers(model)
    if len(layers) != copies.layers:
        raise RuntimeError("Checkpoint input offload lost its complete Lightning decoder.")
    settings = _native_checkpoint_input_bindings(layers, copies)

    def bind(index, defaults):
        def offload(function, *args, **kwargs):
            _validate_checkpoint_input_policy(defaults | kwargs, 1, True, None)
            return copies.checkpoint(index, function, True, args)

        # Only this validated binding reaches CheckpointFunction with preserved RNG.
        scoped = _wrap_checkpoint(offload, copies.routed_replay, defaults)
        scoped._halo_checkpoint_input_offload = copies
        return scoped

    if settings:
        for index, (layer, defaults) in enumerate(zip(layers, settings, strict=True)):
            layer._gradient_checkpointing_func = bind(index, defaults)


def _routed_checkpoint_policy() -> bool:
    packed = env_flag("HALO_NEMOTRON_PACKED_ROUTED_DROPOUT")
    up = env_flag("HALO_NEMOTRON_RETAIN_ROUTED_UP")
    down = env_flag("HALO_NEMOTRON_PINNED_ROUTED_DOWN")
    arena = env_non_negative_int("HALO_NEMOTRON_WIDE_UP_ARENA_MIB", 0)
    if env_flag("HALO_NEMOTRON_COMPACT_ROUTED_UP") or env_flag("HALO_NEMOTRON_RETAIN_ROUTER_LOGITS"):
        raise ValueError("Async checkpoint inputs cannot own compact W1 or frozen router replay.")
    if not (up or down or packed or arena or env_flag("HALO_NEMOTRON_SINGLE_W2_SLOT")):
        return False
    if not (up and down and packed and arena and env_flag("HALO_NEMOTRON_TMA_GROUPED_LORA")):
        raise ValueError("Async routed replay requires packed dropout, retained wide W1, pinned W2 and TMA.")
    return True


def configure_nemotron_async_checkpoint_inputs(model: nn.Module, training_args) -> None:
    """Reserve and bind the opt-in single-H100 Lightning checkpoint input transport."""
    if not env_flag("HALO_NEMOTRON_ASYNC_CHECKPOINT_INPUTS"):
        return
    config = model.config
    layers = plan_layers(model)
    count, width = 52, 2688
    shape = (training_args.per_device_train_batch_size, training_args.max_length, width)
    if (
        get_global_world_size() != 1
        or get_config_field(config, "model_type") != "nemotron_h"
        or get_config_field(config, "hidden_size") != width
        or len(layers) != count
        or shape[:2] not in ((1, 32768), (2, 16384))
        or training_args.gradient_accumulation_steps != 1
        or not training_args.bf16
        or training_args.activation_offloading
        or training_args.torch_compile
        or training_args.auto_find_batch_size
    ):
        raise ValueError(
            "Async checkpoint inputs require uncompiled single-rank BF16 Lightning SFT at 32K batch one or 16K batch two, "
            "with one microbatch per update and RNG-preserving host offload."
        )
    kwargs, every_n_layers, offload, indices = _split_enable_kwargs(training_args.gradient_checkpointing_kwargs)
    _validate_checkpoint_input_policy(kwargs, every_n_layers, offload, indices)
    devices = {parameter.device for parameter in model.parameters()}
    if len(devices) != 1:
        raise ValueError("Async checkpoint inputs require the model weights on one device.")
    device = next(iter(devices))
    if (
        device.type != "cuda"
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability(device) != (9, 0)
        or (torch.cuda.get_device_name(device), torch.cuda.get_device_properties(device).multi_processor_count)
        not in (("NVIDIA H100 PCIe", 114), ("NVIDIA H100 80GB HBM3", 132))
    ):
        raise ValueError("Async checkpoint inputs require one H100 PCIe or SXM with resident model weights.")
    if not all(
        getattr(getattr(model, name, None), "_ep_scoped", False)
        for name in ("gradient_checkpointing_enable", "activation_checkpointing_enable")
    ):
        raise RuntimeError("Enable scoped EP checkpointing before configuring asynchronous checkpoint inputs.")
    if getattr(model, "_halo_checkpoint_input_offload", None) is not None:
        raise RuntimeError("Async checkpoint inputs are already configured on this model.")
    _native_checkpoint_input_bindings(layers)
    copies = CheckpointInputOffload(device, shape, count, routed_replay=_routed_checkpoint_policy())
    _bind_checkpoint_input_offload(model, copies)
    model._halo_checkpoint_input_offload = copies
    logger.info("Reserved asynchronous pinned checkpoint inputs for all 52 Lightning decoder layers.")


def _scoped_enable(model: nn.Module, enable: Callable, kwargs_name: str) -> Callable:
    """``enable`` followed by the scope install, taking the checkpoint kwargs first or as ``kwargs_name``."""

    @functools.wraps(enable)
    def enable_with_scopes(checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False, **named):
        checkpointing_kwargs = named.pop(kwargs_name, checkpointing_kwargs)
        kwargs, every_n_layers, offload, indices = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
        copies = getattr(model, "_halo_checkpoint_input_offload", None)
        if copies is not None:
            copies.require_drained()
            _validate_checkpoint_input_policy(kwargs, every_n_layers, offload, indices)
        retained = _retained_decoder_layers(model, indices)
        result = enable(**{kwargs_name: kwargs}, every_n_layers=every_n_layers, offload=offload, **named)
        for layer in retained:
            layer.gradient_checkpointing = False
        install_recompute_scopes(model)
        if copies is not None:
            _bind_checkpoint_input_offload(model, copies)
        return result

    enable_with_scopes._ep_scoped = True
    return enable_with_scopes


def _rescope_on_reenable(model: nn.Module) -> None:
    """A re-enable installs HF's bare checkpoint function, and online GRPO re-enables every step. Both spellings are
    wrapped: TRL calls ``gradient_checkpointing_enable``, transformers' Trainer ``activation_checkpointing_enable``."""
    for method, kwargs_name in (
        ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
        ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
    ):
        enable = getattr(model, method, None)
        if enable is not None and not getattr(enable, "_ep_scoped", False):
            setattr(model, method, _scoped_enable(model, enable, kwargs_name))


def enable_scoped_gradient_checkpointing(model: nn.Module, *, gradient_checkpointing_kwargs: dict) -> None:
    """An EP layer replays its DeepEP dispatch/combine from the scope, as a fresh all-to-all in the recompute would
    invalidate the handle the first pass's backward still holds."""
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__} has no "
            f"gradient_checkpointing_enable(): the EP path has already disabled HF Trainer's own GC "
            f"setup, so returning here would train with NO gradient checkpointing at the memory "
            f"profile of a run that asked for it. Disable gradient_checkpointing for this model."
        )

    kwargs, every_n_layers, offload, indices = _split_enable_kwargs(gradient_checkpointing_kwargs)
    retained = _retained_decoder_layers(model, indices)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=kwargs, every_n_layers=every_n_layers, offload=offload
    )
    for layer in retained:
        layer.gradient_checkpointing = False
    scoped = install_recompute_scopes(model)
    if scoped == 0:
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__}.gradient_checkpointing_enable() "
            f"installed no checkpoint function: EP's dispatch replay hangs off that function, so the "
            f"run would issue a second DeepEP dispatch inside backward and corrupt every gradient."
        )
    _rescope_on_reenable(model)
    logger.info(
        f"Gradient checkpointing enabled on {scoped} modules (kwargs={kwargs}, every_n_layers={every_n_layers})"
    )


def patch_layer_forward(owner: type, forward: Callable) -> None:
    """Replace ``owner.forward`` with ``forward``. transformers checkpoints a ``GradientCheckpointingLayer`` inside the
    wrapper its ``__init_subclass__`` puts around the class's ``forward``, and only while that wrapper is the class's
    outermost ``forward``. A bare replacement on such a layer therefore runs it unchecked with no error, so the
    replacement is wrapped the same way, and the wrapper it replaces passes through as an inner one."""
    owner.forward = forward
    if issubclass(owner, GradientCheckpointingLayer):
        GradientCheckpointingLayer.__init_subclass__.__func__(owner)


def _declares_non_reentrant(checkpoint_func: Callable) -> bool:
    """Read through :func:`scoped_checkpoint_func` to the ``partial`` transformers installs. A function that declares
    nothing counts as reentrant, as the input it then gets changes no gradient under a non-reentrant one."""
    while (wrapped := getattr(checkpoint_func, "__wrapped__", None)) is not None:
        checkpoint_func = wrapped
    return getattr(checkpoint_func, "keywords", {}).get("use_reentrant") is False


def _with_gradient_carrying_input(layer: GradientCheckpointingLayer, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """A reentrant checkpoint's outputs carry a gradient only if a positional input does. transformers' input-grad hook
    gives that to the text embedding and to a tower declaring ``get_input_embeddings``; any other layer behind frozen
    modules, a tower block behind its patch embedding above all, would keep its trainable parameters at no gradient, and
    a frozen one would drop a gradient arriving in another argument. A hidden state passed by keyword moves to the
    positional slot it names, and a detached alias leaves the caller's tensor out of the graph. A layer with nothing
    trainable and no gradient arriving takes no new input."""
    if any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return args, kwargs
    if _declares_non_reentrant(layer._gradient_checkpointing_func):
        return args, kwargs
    if not args:
        first_parameter = next(iter(inspect.signature(layer.forward).parameters), None)
        if isinstance(kwargs.get(first_parameter), torch.Tensor):
            args = (kwargs[first_parameter],)
            kwargs = {name: value for name, value in kwargs.items() if name != first_parameter}
            if args[0].requires_grad:
                return args, kwargs
    arriving = any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in tree_leaves((args, kwargs)))
    if not arriving and not any(param.requires_grad for param in layer.parameters()):
        return args, kwargs
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            return (*args[:index], arg.detach().requires_grad_(), *args[index + 1 :]), kwargs
    raise ValueError(
        f"{type(layer).__name__} trains or takes a gradient under reentrant gradient checkpointing, and takes no "
        f"floating tensor as its first argument or positionally, so its checkpoint's outputs could carry no gradient. "
        f"Pass its hidden state positionally, or train it without gradient checkpointing."
    )


_stock_layer_call = GradientCheckpointingLayer.__call__


@functools.wraps(_stock_layer_call)
def _call_with_gradient_carrying_input(self, *args, **kwargs):
    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
        args, kwargs = _with_gradient_carrying_input(self, args, kwargs)
    return _stock_layer_call(self, *args, **kwargs)


# At import, as every trainer imports this module and every transformers layer that checkpoints itself runs this call.
GradientCheckpointingLayer.__call__ = _call_with_gradient_carrying_input
