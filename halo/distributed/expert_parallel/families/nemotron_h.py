"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextvars import ContextVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from transformers.activations import ReLUSquaredActivation

from halo.distributed.expert_parallel.families.nemotron_expert_tape import TENSOR_ROUTER, SelectedGate
from halo.distributed.expert_parallel.families.nemotron_replay import install_expert_adjoints
from halo.distributed.expert_parallel.moe_layer.layer import _SHARED_OVERLAP_ENABLED
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag, env_non_negative_int
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.lightning_router_vjp import warm_selected_rows
from halo.kernels.lowp.frozen_lightning import (
    BANK_DTYPE,
    QAT_FP8,
    QAT_GRAPH_A,
    bank_contiguous,
    install_backward_banks,
    install_bank,
    retain_backward_banks,
    retain_segment_banks,
)
from halo.kernels.lowp.lightning_rows import JOINED_ROWS
from halo.kernels.lowp.mamba_fp8 import DENSE_STORAGE, FP8_MAMBA, prepare_shared_products, shared_products
from halo.kernels.lowp.spec import LowpSpec
from halo.kernels.moe_route_sort import place_expert_rows
from halo.kernels.nemotron_frozen_ffn import HIDDEN as _SHARED_HIDDEN
from halo.kernels.nemotron_frozen_ffn import INTERMEDIATE as _SHARED_INTERMEDIATE
from halo.kernels.nemotron_frozen_ffn import TOKENS as _SHARED_TOKENS
from halo.kernels.nemotron_frozen_ffn import frozen_shared_expert, warm_frozen_shared_expert
from halo.kernels.nemotron_grouped_lora import (
    NEMOTRON_LIGHTNING_DOWN_SHAPE,
    NEMOTRON_LIGHTNING_UP_SHAPE,
    TMA_DOWN_DX,
    TMA_UP_DX,
    warm_nemotron_grouped_lora,
)
from halo.kernels.relu_squared import relu_squared, warm_relu_squared
from halo.kernels.routed_down_replay import (
    IMPLICIT_W2,
    PINNED_ROUTED_DOWN_TOKENS,
    WIDE_ROUTED_DOWN_SHAPES,
    PinnedRoutedDownArena,
    pinned_routed_down_projection,
    warm_implicit_down,
)
from halo.kernels.routed_gather_dropout import (
    COLD_DOWN_A,
    COLD_UP_A,
    DIRECT_DOWN_A,
    DIRECT_UP_A,
    EXPERT_TAPE,
    PACKED_ROUTED_DROPOUT,
    expert_frame,
)
from halo.kernels.routed_output_gradient import (
    LIGHTNING_WEIGHTED_TOKENS,
    RoutedDownGradientEdges,
    warm_weighted_down_gradient,
)
from halo.kernels.routed_up_b_adjoint import WIDE_ROUTED_B_ADJOINT, warm_routed_up_b_adjoint
from halo.kernels.routed_up_cache import NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS, warm_compact_routed_up
from halo.kernels.routed_up_projection import (
    NEMOTRON_LIGHTNING_TOP_K,
    routed_down_projection,
    routed_up_projection,
    supports_routed_up_projection_device,
    warm_routed_up_projection,
)
from halo.kernels.wide_routed_up import WideRoutedUpArena, WideRoutedUpSlot, warm_wide_routed_up_arena
from halo.models.families.nemotron_replay_edges import install_dense_adjoints
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.moe.family_specs import NEMOTRON_H
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

_FUSED_ROUTED_UP = env_flag("HALO_NEMOTRON_FUSED_ROUTED_UP")
_FUSED_ROUTED_UP_B_ADJOINT = env_flag("HALO_NEMOTRON_FUSED_ROUTED_UP_B_ADJOINT")
_TMA_GROUPED_LORA = env_flag("HALO_NEMOTRON_TMA_GROUPED_LORA")
_RETAIN_ROUTED_UP = env_flag("HALO_NEMOTRON_RETAIN_ROUTED_UP")
_RETAIN_ROUTER_LOGITS = env_flag("HALO_NEMOTRON_RETAIN_ROUTER_LOGITS")
_DX_PAIRS = env_non_negative_int("HALO_NEMOTRON_QAT_DX_PAIRS", 0)
_PINNED_ROUTED_DOWN = env_flag("HALO_NEMOTRON_PINNED_ROUTED_DOWN")
_PINNED_DOWN_ACTIVATION_ADJOINT = env_flag("HALO_NEMOTRON_PINNED_ROUTED_DOWN_ACTIVATION_ADJOINT")
_FROZEN_SHARED_EXPERT_ADJOINT = env_flag("HALO_NEMOTRON_FROZEN_SHARED_EXPERT_ADJOINT")
_FUSED_ROUTED_OUTPUT_GRAD = env_flag("HALO_NEMOTRON_FUSED_ROUTED_OUTPUT_GRAD")
_LIGHTNING_ROUTED_LAYERS = 23
_PINNED_DOWN_SCOPE_SLOT = "nemotron_pinned_routed_down"
_COMPACT_ROUTED_UP = env_flag("HALO_NEMOTRON_COMPACT_ROUTED_UP")
_WIDE_UP_ARENA_MIB = env_non_negative_int("HALO_NEMOTRON_WIDE_UP_ARENA_MIB", 0)
_EXPERT_LORA_RANK = 32
_EXPERT_LORA_DROPOUT = 0.05
_LIGHTNING_MOE_LAYERS = (1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51)
_LIGHTNING_DENSE_UP_LAYERS = frozenset((36, 38, 40, 43, 45, 47, 49, 51))
_LIGHTNING_ROUTER_WEIGHT = NEMOTRON_LIGHTNING_UP_SHAPE[:2]
_LIGHTNING_INPUT_SHAPE = (1, NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS, _LIGHTNING_ROUTER_WEIGHT[1])
_WIDE_ROUTED_UP_SHAPES = WIDE_ROUTED_DOWN_SHAPES | {(1, 32768)}
_routed_up_8k: ContextVar[EPNemotronHMoELayer | None] = ContextVar("nemotron_routed_up_8k", default=None)


class _ReplayFrozenRouterLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat, weight, logits):
        ctx.save_for_backward(weight)
        ctx.input_dtype = flat.dtype
        return logits

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        (weight,) = ctx.saved_tensors
        with torch.amp.autocast("cuda", enabled=False):
            return gradient.mm(weight.float()).to(ctx.input_dtype), None, None


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    _pinned_down_arena: PinnedRoutedDownArena | None = None
    _wide_up_slot: WideRoutedUpSlot | None = None
    _pinned_down_layer: int
    _retain_router_logits = False

    _shared_expert_adjoint = False

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _route_hidden_states(self, flat, **kwargs):
        tape = expert_frame.get()
        if tape is None and not TENSOR_ROUTER:
            return super()._route_hidden_states(flat, **kwargs)
        if (
            (tape is not None and (tape.replay or tape.ids is not None))
            or not _frozen_router_weight(self.gate.weight)
            or not self.norm_topk_prob
            or self.top_k != 6
            or self._forced_topk_indices is not None
        ):
            raise RuntimeError("Expected unforced frozen sigmoid routing for Lightning expert tape.")
        if TENSOR_ROUTER:
            ids, gates = self._lightning_routes(flat, tape)
        else:
            ids, gates = super()._route_hidden_states(flat, **kwargs)
        if tape is not None:
            tape.ids = ids
        return ids, gates

    def _lightning_routes(self, flat, tape):
        """Score BF16 gate inputs in FP32 and attach just the six sigmoid derivatives."""
        weight = self.gate.weight
        if (
            not self.training
            or self.n_group != 1
            or self._capture_routing
            or flat.shape != (getattr(self, "_tensor_router_rows", None), weight.size(1))
            or flat.dtype != torch.bfloat16
            or isinstance(flat, DTensor)
            or not flat.is_contiguous()
            or flat.device != weight.device
            or (tape is None) != torch.is_grad_enabled()
            or (tape is None and not flat.requires_grad)
        ):
            raise RuntimeError("Expected a bound Lightning router with native, unforced top-six selection.")
        # The selection bias must not enter the differentiable probabilities.
        with torch.autocast("cuda", enabled=False), torch.no_grad():
            scores = self._routing_scores(mm_fp32(flat, weight.t()))
            ids = torch.topk(self._selection_scores(scores), k=self.top_k, dim=-1, sorted=False).indices
            selected = scores.gather(1, ids)
        if tape is None:
            selected = SelectedGate.apply(flat, weight, selected, ids)
        gates = self._renormalize_topk_weights(selected) * self.routed_scaling_factor
        return ids, gates

    def _renormalize_topk_weights(self, weights):
        tape = expert_frame.get()
        if tape is not None and not tape.replay:
            if weights.requires_grad or tape.selected is not None or weights.dtype != torch.float32:
                raise RuntimeError("Expected one unobserved six-way normalization.")
            tape.selected = weights
        return super()._renormalize_topk_weights(weights)

    def _sort_tokens_for_grouped_mm(self, tokens, experts, weights, *, recv_counts, permute_tokens=True):
        tape = expert_frame.get()
        if tape is None:
            return super()._sort_tokens_for_grouped_mm(
                tokens, experts, weights, recv_counts=recv_counts, permute_tokens=permute_tokens
            )
        if (
            tape.routes is not None
            or permute_tokens
            or recv_counts is not None
            or weights.requires_grad
            or torch.is_grad_enabled()
            or not tokens.is_cuda
            or experts is not tape.ids
        ):
            raise RuntimeError("Unexpected Lightning expert placement path.")
        by_expert, ordered, ids, offs, inverse, tape.dest = place_expert_rows(
            weights, experts, self.experts_per_rank, None
        )
        tape.sorted = ordered.to(tokens.dtype)
        tape.routes = (offs, by_expert, inverse)
        return tokens, offs, by_expert, ordered, ids, inverse

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        tape = expert_frame.get()
        if (pair := getattr(self, "_shared_products", None)) is not None:
            if self._shared_expert_adjoint or not self.training or (tape is not None and torch.is_grad_enabled()):
                raise RuntimeError("Expected a Lightning shared expert forward or tape capture.")
            out, raw = shared_products(hidden_states, getattr(self, self._shared_expert_attr), pair)
            if tape is not None:
                tape.retain_shared(raw)
            return out
        if tape is not None:
            shared = getattr(self, self._shared_expert_attr)
            projected = tape.retain_shared(shared.up_proj(hidden_states))
            return shared.down_proj(shared.act_fn(projected))
        if not self._shared_expert_adjoint or not self.training:
            return super()._shared_expert_output(hidden_states)
        scope = active_recompute_scope()
        if (
            hidden_states.shape != (1, _SHARED_TOKENS, _SHARED_HIDDEN)
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or isinstance(hidden_states, DTensor)
            or torch.is_autocast_enabled("cuda")
            or scope is None
            or not scope.grad_enabled
            or scope.is_recompute != torch.is_grad_enabled()
        ):
            raise RuntimeError("Frozen shared expert adjoint requires the warmed reentrant Lightning 8K layout.")
        module = getattr(self, self._shared_expert_attr)
        return frozen_shared_expert(hidden_states, module.up_proj.weight, module.down_proj.weight)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self._uses_relu_squared = type(self.act_fn) is ReLUSquaredActivation
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        self._compact_routed_up = getattr(original_layer, "_compact_routed_up", None)
        self._retain_router_logits = getattr(original_layer, "_retain_router_logits", False)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        # Match the batch axis before the base class flattens it for routing.
        needs_8k_scope = self._compact_routed_up is not None or (_FUSED_ROUTED_UP_B_ADJOINT and _TMA_GROUPED_LORA)
        if not needs_8k_scope and not _RETAIN_ROUTER_LOGITS:
            return super().forward(hidden_states, **kwargs)
        lightning_8k = hidden_states.shape == _LIGHTNING_INPUT_SHAPE and not isinstance(hidden_states, DTensor)
        if _RETAIN_ROUTER_LOGITS and self.training and not lightning_8k:
            scope = active_recompute_scope()
            if torch.is_grad_enabled() or (scope is not None and scope.grad_enabled):
                raise RuntimeError("Frozen Lightning router replay requires one 8,192-token sequence per microbatch.")
        if not needs_8k_scope or not lightning_8k:
            return super().forward(hidden_states, **kwargs)
        token = _routed_up_8k.set(self)
        try:
            return super().forward(hidden_states, **kwargs)
        finally:
            _routed_up_8k.reset(token)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        with torch.amp.autocast("cuda", enabled=False):
            if self._use_grouped_mm and self._uses_relu_squared:
                return relu_squared(tokens)
            return self.act_fn(tokens)

    def _warm_expert_gemm(self, device, dtype, hidden):
        if not QAT_FP8:
            return super()._warm_expert_gemm(device, dtype, hidden)
        # The QAT path is compiled in the family warmup. The generic warmup
        # would send the E4M3 bank to the unrelated DeepGEMM block layout.
        if self._lowp is None or self._routed_up_banks() is None:
            raise RuntimeError("Native Lightning QAT lost its grouped expert path.")
        with torch.random.fork_rng(devices=[device]):
            for count in (1, 129):
                offsets = torch.arange(1, 129, device=device, dtype=torch.int32) * count
                for name in ("up_proj", "down_proj"):
                    a, b = (getattr(self, f"{name}_lora_{side}") for side in ("A", "B"))
                    x = torch.zeros((128 * count, a.size(1)), dtype=dtype, device=device, requires_grad=True)
                    h = torch.nn.functional.grouped_mm(x, a.to(dtype), offs=offsets)
                    y = torch.nn.functional.grouped_mm(h, b.to(dtype), offs=offsets)
                    torch.autograd.grad(y, (x, a, b), grad_outputs=torch.ones_like(y))

    def _routed_up_banks(self, *, initializing=False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        dropout = self.expert_lora_dropout
        if (
            not self._use_grouped_mm
            or self.ep_size != 1
            or self.expert_tp_size != 1
            or get_global_world_size() != 1
            or (self._lowp is not None) != (QAT_FP8 and not initializing)
            or self.top_k != NEMOTRON_LIGHTNING_TOP_K
            or type(dropout) is not nn.Dropout
            or dropout.p != _EXPERT_LORA_DROPOUT
            or dropout.inplace
            or self.expert_lora_scaling != 2.0
        ):
            return None
        return self._frozen_routed_lora_banks("up_proj", NEMOTRON_LIGHTNING_UP_SHAPE)

    def _frozen_routed_lora_banks(
        self, name: str, shape: tuple[int, int, int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if name not in self._expert_lora_attrs:
            return None
        base = getattr(self, name)
        a, b = getattr(self, f"{name}_lora_A"), getattr(self, f"{name}_lora_B")
        experts, hidden, intermediate = shape
        if (
            base.shape != shape
            or a.shape != (experts, hidden, _EXPERT_LORA_RANK)
            or b.shape != (experts, _EXPERT_LORA_RANK, intermediate)
            or base.requires_grad
            or base.dtype != (BANK_DTYPE if self._lowp is not None else torch.bfloat16)
            or not (a.requires_grad and b.requires_grad)
            or not supports_routed_up_projection_device(base.device)
            or any(
                isinstance(tensor, DTensor) or tensor.device != base.device or not bank_contiguous(tensor)
                for tensor in (base, a, b)
            )
            or any(tensor.dtype not in (torch.bfloat16, torch.float32) for tensor in (a, b))
        ):
            return None
        return base, a, b

    def _grouped_ffn_from_routes(
        self, tokens: torch.Tensor, output_dtype: torch.dtype
    ) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | RoutedDownGradientEdges] | None:
        down_replay = self._pinned_down_replay()
        wide_slot = self._wide_up_slot
        scope = active_recompute_scope() if _RETAIN_ROUTED_UP and _TMA_GROUPED_LORA else None
        if (
            wide_slot is not None
            and self.training
            and (torch.is_grad_enabled() or scope is not None)
            and (scope is None or not scope.grad_enabled or not scope.reentrant_with_rng)
        ):
            raise RuntimeError("The wide routed-up arena requires a live reentrant checkpoint with preserved RNG.")
        slot = (
            scope.slot(self, "routed_up")
            if scope is not None and scope.grad_enabled and scope.reentrant_with_rng
            else None
        )

        def check_replay():
            if QAT_FP8:
                raise RuntimeError("Lightning QAT requires the active fused training route.")
            if down_replay is not None:
                raise RuntimeError("Pinned routed down requires the active Hopper BF16 grouped LoRA path.")
            if slot or (wide_slot is not None and scope is not None and scope.grad_enabled):
                raise RuntimeError("Nemotron routed-up checkpoint replay lost its Hopper TMA path.")

        if _COMPACT_ROUTED_UP and (self._compact_routed_up is None or _routed_up_8k.get() is not self):
            check_replay()
            slot = None

        # Reentrant checkpointing changes grad mode between the forward and replay.
        # Match on the local layout and active adapter so both phases use the same path.
        if (
            not (_FUSED_ROUTED_UP or _TMA_GROUPED_LORA)
            or not self.training
            or not self._expert_adapters_enabled
            or not self.expert_lora_dropout.training
            or output_dtype != torch.bfloat16
            or tokens.dtype != torch.bfloat16
            or isinstance(tokens, DTensor)
            or not tokens.is_contiguous()
        ):
            check_replay()
            return None
        banks = self._routed_up_banks()
        if banks is None or tokens.device != banks[0].device or tokens.size(-1) != NEMOTRON_LIGHTNING_UP_SHAPE[1]:
            check_replay()
            return None
        base, a, b = banks
        down_banks = None
        if _TMA_GROUPED_LORA and self._uses_relu_squared:
            down_banks = self._frozen_routed_lora_banks("down_proj", NEMOTRON_LIGHTNING_DOWN_SHAPE)
            if down_banks is not None and (
                any(weight.device != base.device or weight.data_ptr() % 16 for weight in (*banks, *down_banks))
                or tokens.size(0) * self.top_k * tokens.size(-1) >= 1 << 31
            ):
                down_banks = None
        if down_banks is None:
            check_replay()
            if not _FUSED_ROUTED_UP:
                return None
        retention = slot if down_banks is not None else None
        if PACKED_ROUTED_DROPOUT and down_replay is not None and (wide_slot is None or retention is None):
            raise RuntimeError("Packed pinned dropout lost the wide W1 activation owner.")
        replay = scope.is_recompute if retention is not None else False
        dual_gradient = (
            _FUSED_ROUTED_OUTPUT_GRAD and down_banks is not None and tokens.shape[0] == LIGHTNING_WEIGHTED_TOKENS
        )
        fuse_up_b_adjoint = _FUSED_ROUTED_UP_B_ADJOINT and down_banks is not None and _routed_up_8k.get() is self

        def grouped_ffn(offs, sorted_token_idx, inv_map):
            up = routed_up_projection(
                tokens,
                base,
                a.to(output_dtype),
                b.to(output_dtype),
                offs,
                sorted_token_idx,
                inv_map,
                self.expert_lora_dropout.p,
                self.expert_lora_scaling,
                tma_lora=down_banks is not None,
                retention=retention,
                replay=replay,
                compact=retention is not None and self._compact_routed_up is True,
                fuse_b_adjoint=fuse_up_b_adjoint,
            )
            if wide_slot is not None and retention is not None and not replay:
                down_input = wide_slot.activate(up, retention)
            elif QAT_GRAPH_A or (down_replay is not None and self._pinned_down_arena.fuse_activation_adjoint):
                down_input = up
            else:
                down_input = self._expert_activation(up)
            if down_banks is None:
                return self._expert_proj(down_input, "down_proj", offs, output_dtype)
            down, down_a, down_b = down_banks
            if down_replay is not None:
                return self._project_pinned_down(
                    down_input,
                    down,
                    down_a.to(output_dtype),
                    down_b.to(output_dtype),
                    offs,
                    sorted_token_idx,
                    down_replay,
                    dual_gradient=dual_gradient,
                )
            return routed_down_projection(
                down_input,
                down,
                down_a.to(output_dtype),
                down_b.to(output_dtype),
                offs,
                self.expert_lora_dropout.p,
                self.expert_lora_scaling,
                dual_gradient=dual_gradient,
                activate_inside=QAT_GRAPH_A,
            )

        return grouped_ffn

    def _pinned_down_replay(self) -> bool | None:
        if not _PINNED_ROUTED_DOWN or not self.training:
            return None
        scope = active_recompute_scope()
        if self._pinned_down_arena is None:
            if torch.is_grad_enabled() or (scope is not None and scope.grad_enabled):
                raise RuntimeError("Pinned routed down requires arena setup through the Halo SFT trainer.")
            return None
        if scope is None:
            if not torch.is_grad_enabled():
                return None
            raise RuntimeError("Pinned routed down requires reentrant checkpointing on every Lightning MoE block.")
        if not scope.grad_enabled:
            return None
        if not scope.reentrant_with_rng or torch.is_grad_enabled() != scope.is_recompute:
            raise RuntimeError("Pinned routed down requires reentrant checkpointing with preserved RNG.")
        return scope.is_recompute

    def _project_pinned_down(self, x, down, a, b, offsets, sorted_token, replay, *, dual_gradient=False):
        arena = self._pinned_down_arena
        scope = active_recompute_scope()
        slot = scope.slot(self, _PINNED_DOWN_SCOPE_SLOT)
        if replay:
            if slot.pop("microbatch", None) != arena.microbatch:
                raise RuntimeError("Pinned routed down encountered a stale checkpoint microbatch.")
        else:
            if slot:
                raise RuntimeError("Pinned routed down already has a cold checkpoint frame.")
            slot["microbatch"] = arena.microbatch
        return pinned_routed_down_projection(
            x,
            down,
            a,
            b,
            offsets,
            sorted_token,
            arena,
            self._pinned_down_layer,
            replay=replay,
            dual_gradient=dual_gradient,
        )

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        weight = self.gate.weight
        scope = active_recompute_scope() if _RETAIN_ROUTER_LOGITS and self.training else None
        with torch.amp.autocast("cuda", enabled=False):
            if scope is not None and scope.grad_enabled:
                return self._checkpoint_router_logits(flat, weight, scope)
            if _RETAIN_ROUTER_LOGITS and self.training and torch.is_grad_enabled():
                raise RuntimeError("Frozen Lightning router replay requires reentrant checkpointing.")
            return F.linear(flat.float(), weight.float())

    def _checkpoint_router_logits(self, flat, weight, scope):
        replay = scope.is_recompute
        if (
            not self._retain_router_logits
            or self.ep_size != 1
            or self.expert_tp_size != 1
            or not scope.reentrant_with_rng
            or torch.is_grad_enabled() != replay
            or (replay and not flat.requires_grad)
            or flat.shape != _LIGHTNING_INPUT_SHAPE[1:]
            or not _frozen_router_weight(weight)
            or flat.dtype != torch.bfloat16
            or isinstance(flat, DTensor)
            or flat.device != weight.device
            or not flat.is_contiguous()
            or torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("Frozen router replay requires reentrant 8K Lightning BF16 on a single Hopper.")
        slot = scope.slot(self, "nemotron_frozen_router_logits")
        if replay:
            frame = slot.pop("frame", None)
            if frame is None or frame[1] is not weight or frame[2] != weight._version:
                raise RuntimeError("Frozen router checkpoint lost its logits or the router weight changed.")
            logits = _ReplayFrozenRouterLogits.apply(flat, weight, frame[0])
            if self._pinned_down_arena is not None:
                self._pinned_down_arena.record_router_replay(self._pinned_down_layer)
            return logits
        logits = F.linear(flat.float(), weight.float())
        slot["frame"] = (logits, weight, weight._version)
        return logits

    def _dispatch_compute_combine_shared(self, flat, experts, weights, input_dtype, orig_shape, shared_fn):
        if self._pinned_down_replay() is not None and (
            len(orig_shape) != 3 or orig_shape[:2] != self._pinned_down_arena.input_shape
        ):
            raise RuntimeError("Pinned routed down requires the configured batch and sequence length.")
        return super()._dispatch_compute_combine_shared(flat, experts, weights, input_dtype, orig_shape, shared_fn)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        arena = self._pinned_down_arena
        if arena is not None and self._pinned_down_replay() is False:
            arena.cold_consumer_finished(self._pinned_down_layer)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )


def _lightning_expert_mixers(model: nn.Module) -> dict[int, nn.Module]:
    layers = plan_layers(model)
    if len(layers) != 52:
        return {}
    # Eager loading finalizes the original HF mixers before adding the grouped wrappers.
    mixers = {
        index: mixer
        for index, block in enumerate(layers)
        if isinstance(mixer := getattr(block, "mixer", None), EPNemotronHMoELayer)
        or type(mixer).__name__ in EPNemotronHMoELayer.HF_MODULE_NAMES
    }
    return mixers if tuple(mixers) == _LIGHTNING_MOE_LAYERS else {}


def _frozen_router_weight(weight: torch.Tensor) -> bool:
    return (
        not isinstance(weight, DTensor)
        and weight.shape == _LIGHTNING_ROUTER_WEIGHT
        and weight.dtype == torch.bfloat16
        and not weight.requires_grad
        and weight.is_contiguous()
        and supports_routed_up_projection_device(weight.device)
    )


def _configure_router_logits_retention(model: nn.Module) -> None:
    if not _RETAIN_ROUTER_LOGITS or get_global_world_size() != 1:
        return
    mixers = _lightning_expert_mixers(model)
    if not mixers:
        return
    # The loader can still hold trainable base parameters. Check the live freeze after PEFT, when the slot is used.
    if any(
        mixer.gate.weight.shape != _LIGHTNING_ROUTER_WEIGHT
        or mixer.gate.weight.dtype != torch.bfloat16
        or not supports_routed_up_projection_device(mixer.gate.weight.device)
        for mixer in mixers.values()
    ):
        return
    for mixer in mixers.values():
        mixer._retain_router_logits = True
    logger.info("Nemotron frozen router logits configured for 23 RNG-preserving checkpointed layers.")


def _configure_compact_routed_up(model: nn.Module) -> None:
    if not (_COMPACT_ROUTED_UP and _RETAIN_ROUTED_UP and _TMA_GROUPED_LORA) or get_global_world_size() != 1:
        return
    mixers = _lightning_expert_mixers(model)
    if not mixers:
        return
    devices = set()
    for mixer in mixers.values():
        if isinstance(mixer, EPNemotronHMoELayer):
            bank = mixer.up_proj
            shape = NEMOTRON_LIGHTNING_UP_SHAPE
        else:
            bank = mixer.experts.up_proj
            experts, hidden, intermediate = NEMOTRON_LIGHTNING_UP_SHAPE
            shape = (experts, intermediate, hidden)
        if (
            bank.shape != shape
            or bank.dtype not in (torch.bfloat16, BANK_DTYPE)
            or not supports_routed_up_projection_device(bank.device)
        ):
            return
        devices.add(bank.device)
    for device in devices:
        warm_compact_routed_up(device, NEMOTRON_LIGHTNING_TOP_K)
    for index, mixer in mixers.items():
        mixer._compact_routed_up = index not in _LIGHTNING_DENSE_UP_LAYERS
    logger.info("Nemotron routed-up hybrid retention warmed for batch-one 8,192-token checkpointed experts.")


def _warm_routed_expert_adjoints(model: nn.Module) -> None:
    if (
        not (_TMA_GROUPED_LORA and (_FUSED_ROUTED_OUTPUT_GRAD or _FUSED_ROUTED_UP_B_ADJOINT or WIDE_ROUTED_B_ADJOINT))
        or get_global_world_size() != 1
    ):
        return
    experts, width, hidden = NEMOTRON_LIGHTNING_DOWN_SHAPE
    devices = set()
    for layer in model.modules():
        if isinstance(layer, EPNemotronHMoELayer):
            bank, shape = layer.down_proj, NEMOTRON_LIGHTNING_DOWN_SHAPE
        elif type(layer).__name__ in EPNemotronHMoELayer.HF_MODULE_NAMES:
            bank, shape = layer.experts.down_proj, (experts, hidden, width)
        else:
            continue
        if bank.shape == shape and bank.dtype in (torch.bfloat16, BANK_DTYPE):
            devices.add(bank.device)
    for device in devices:
        if _FUSED_ROUTED_OUTPUT_GRAD:
            warm_weighted_down_gradient(device)
        if _FUSED_ROUTED_UP_B_ADJOINT or WIDE_ROUTED_B_ADJOINT:
            warm_routed_up_b_adjoint(device)
        warm_implicit_down(device)


def _warm_nemotron_expert_activations(model: nn.Module) -> None:
    _configure_router_logits_retention(model)
    _configure_compact_routed_up(model)
    _warm_routed_expert_adjoints(model)
    devices = {
        layer.up_proj.device
        for layer in model.modules()
        if isinstance(layer, EPNemotronHMoELayer) and layer._use_grouped_mm and layer._uses_relu_squared
    }
    for device in devices:
        warm_relu_squared(device)
    if (_FUSED_ROUTED_UP or _TMA_GROUPED_LORA) and get_global_world_size() == 1:
        routed_devices = {
            layer.up_proj.device
            for layer in model.modules()
            if isinstance(layer, EPNemotronHMoELayer)
            and layer._use_grouped_mm
            and layer.expert_tp_size == 1
            and layer.up_proj.shape == NEMOTRON_LIGHTNING_UP_SHAPE
            and layer.top_k == NEMOTRON_LIGHTNING_TOP_K
            and supports_routed_up_projection_device(layer.up_proj.device)
        }
        for device in routed_devices:
            warm_routed_up_projection(device, NEMOTRON_LIGHTNING_UP_SHAPE[1], NEMOTRON_LIGHTNING_TOP_K)
            if _TMA_GROUPED_LORA:
                warm_nemotron_grouped_lora(device)
        if _RETAIN_ROUTED_UP and _TMA_GROUPED_LORA and routed_devices:
            logger.info("Nemotron routed-up retention enabled for eligible reentrant checkpointed experts.")


def configure_nemotron_wide_routed_up(model: nn.Module, sequence_tokens: int, batch: int) -> None:
    """Bind the exact checkpoint cache after EP wrapping and PEFT attachment."""
    short = batch == 1 and sequence_tokens in (1024, 2048, 4096)
    if _DX_PAIRS and (not DENSE_STORAGE or short or not PACKED_ROUTED_DROPOUT):
        raise ValueError("Wide dX retention requires E4M3-only dense storage and checkpointed expert dropout.")
    if QAT_GRAPH_A and not (
        short
        and FP8_MAMBA == 3
        and not (_RETAIN_ROUTED_UP or _PINNED_ROUTED_DOWN or PACKED_ROUTED_DROPOUT or _FUSED_ROUTED_OUTPUT_GRAD)
        and _TMA_GROUPED_LORA
        and TMA_UP_DX
        and TMA_DOWN_DX
        and WIDE_ROUTED_B_ADJOINT
        and env_flag("HALO_NEMOTRON_RESIDENT_MAMBA")
    ):
        raise ValueError(
            "Graphed adapter A requires fully retained single-rank 1K, 2K or 4K Lightning with both TMA adjoints."
        )
    if TENSOR_ROUTER and not (
        QAT_FP8 and FP8_MAMBA == 3 and not _RETAIN_ROUTER_LOGITS and (QAT_GRAPH_A if short else EXPERT_TAPE)
    ):
        raise ValueError("Tensor-core routing requires native Lightning QAT with graph A or a full expert tape.")
    if QAT_FP8 and (short or FP8_MAMBA == 3):
        layers = tuple(layer for layer in model.modules() if isinstance(layer, EPNemotronHMoELayer))
        if len(layers) != 23 or get_global_world_size() != 1:
            raise RuntimeError("Expected 23 local Lightning experts.")
        if FP8_MAMBA == 3:
            rows = batch * sequence_tokens
            if not short and (not _PINNED_ROUTED_DOWN or (batch, sequence_tokens) not in WIDE_ROUTED_DOWN_SHAPES):
                raise RuntimeError("Expected a supported EP1 Lightning checkpoint layout.")
            if TENSOR_ROUTER:
                for layer in layers:
                    weight = layer.gate.weight
                    if (
                        not _frozen_router_weight(weight)
                        or layer.n_group != 1
                        or layer.ep_size != 1
                        or layer.expert_tp_size != 1
                        or hasattr(layer, "_tensor_router_rows")
                    ):
                        raise RuntimeError("Expected one frozen BF16 Lightning router on a single Hopper rank.")
                    layer._tensor_router_rows = rows
                device = layers[0].gate.weight.device
                with torch.no_grad(), torch.autocast("cuda", enabled=False):
                    sample = layers[0].gate.weight.new_zeros((rows, _LIGHTNING_ROUTER_WEIGHT[1]))
                    mm_fp32(sample, layers[0].gate.weight.t())
                    if short:
                        warm_selected_rows(device)
                del sample
                logger.info("Lightning bound 23 BF16 tensor-core routers with FP32 scores at %d tokens.", rows)
            for i, layer in enumerate(layers):
                shared = getattr(layer, layer._shared_expert_attr)
                if type(shared.act_fn) is not ReLUSquaredActivation or hasattr(layer, "_shared_products"):
                    raise RuntimeError("Expected a new native shared expert with ReLU squared.")
                layer._shared_products = prepare_shared_products(shared, rows, warm=i == 0)
            logger.info("Lightning attached 46 shared E4M3 products at %d tokens.", rows)
            if DENSE_STORAGE:
                logger.info("Lightning E4M3-only dense storage enabled at %d tokens.", rows)
    if QAT_FP8 and short:
        if FP8_MAMBA == 3 and sequence_tokens in (2048, 4096):
            # Reserve mirrors for banks that fit alongside the live graph and its optimizer.
            # Compact masks release room for more transposed banks.
            choices = (21, 12) if QAT_GRAPH_A else (17, 5)
            if DENSE_STORAGE and QAT_GRAPH_A:
                # With compact BF16 graph operands, fit all 46 dX banks at 2K
                # and 32 at 4K. Only the remaining 4K tail transposes inline.
                choices = (23, 16)
            pairs = choices[0] if sequence_tokens == 2048 else choices[1]
            retain_backward_banks(layers, pairs, inline_tail=True)
            logger.info(
                "Lightning retained %d dX banks and bound %d inline E4M3 banks at %d tokens.",
                2 * pairs,
                46 - 2 * pairs,
                sequence_tokens,
            )
        elif sequence_tokens == 4096:
            retain_segment_banks(layers)
            logger.info("Lightning prepared seven local E4M3 dX queues and two shared panels for 4096-token capture.")
        else:
            # Mirror all 46 at 1K. The 2K activation set leaves room for 34 banks.
            pairs = 23 if sequence_tokens == 1024 else 17
            retain_backward_banks(layers, pairs)
            logger.info(
                "Lightning retained %d immutable E4M3 dX banks for %d-token capture.", pairs * 2, sequence_tokens
            )
    if JOINED_ROWS and not (
        EXPERT_TAPE and COLD_DOWN_A and PACKED_ROUTED_DROPOUT and IMPLICIT_W2 and _WIDE_UP_ARENA_MIB
    ):
        raise ValueError("Joined Lightning rows require both direct adapter paths and the expert checkpoint tape.")
    if PACKED_ROUTED_DROPOUT and (not _WIDE_UP_ARENA_MIB or not _PINNED_ROUTED_DOWN):
        raise ValueError("Packed checkpoint dropout requires both wide W1 and pinned W2.")
    if not _WIDE_UP_ARENA_MIB:
        return
    shape = (batch, sequence_tokens)
    layers = tuple(_lightning_expert_mixers(model).values())
    if (
        any(type(dim) is not int for dim in shape)
        or shape not in _WIDE_ROUTED_UP_SHAPES
        or not _RETAIN_ROUTED_UP
        or not _TMA_GROUPED_LORA
        or _COMPACT_ROUTED_UP
        or _RETAIN_ROUTER_LOGITS
        or get_global_world_size() != 1
        or len(layers) != _LIGHTNING_ROUTED_LAYERS
        or any(not isinstance(layer, EPNemotronHMoELayer) for layer in layers)
    ):
        raise RuntimeError("The wide routed-up arena requires a supported resident EP1 Lightning checkpoint layout.")
    if _PINNED_ROUTED_DOWN and (
        shape not in WIDE_ROUTED_DOWN_SHAPES
        or any(layer._pinned_down_arena is None or layer._pinned_down_arena.input_shape != shape for layer in layers)
    ):
        raise RuntimeError("Wide routed-up and pinned routed-down arenas must match the same native microbatch.")
    device = layers[0].up_proj.device
    if any(
        layer.up_proj.device != device
        or layer._routed_up_banks() is None
        or not layer._uses_relu_squared
        or layer._frozen_routed_lora_banks("down_proj", NEMOTRON_LIGHTNING_DOWN_SHAPE) is None
        for layer in layers
    ):
        raise RuntimeError("Every routed expert must supply the native Lightning BF16 LoRA banks.")
    if any(layer._wide_up_slot is not None for layer in layers):
        raise RuntimeError("The wide routed-up cache is already installed.")
    width = NEMOTRON_LIGHTNING_UP_SHAPE[2]
    warm_wide_routed_up_arena(device, width)
    arena = WideRoutedUpArena(
        device,
        len(layers),
        _WIDE_UP_ARENA_MIB * 1024 * 1024 // 2,
        (batch * sequence_tokens * NEMOTRON_LIGHTNING_TOP_K, width),
    )
    for index, layer in enumerate(layers):
        layer._wide_up_slot = WideRoutedUpSlot(arena, index)


def configure_nemotron_pinned_down(
    model: nn.Module, *, sequence_tokens: int | None = None, batch_size: int = 1
) -> None:
    """Reserve the shared replay arena after SFT wraps the experts and installs adapters."""
    dense_edges = env_flag("HALO_NEMOTRON_DECODER_REPLAY_VJP")
    adjoints = dense_edges or env_flag("HALO_NEMOTRON_EXPERT_REPLAY_VJP")
    if EXPERT_TAPE and not (adjoints and IMPLICIT_W2 and COLD_UP_A and COLD_DOWN_A and DIRECT_UP_A and DIRECT_DOWN_A):
        raise RuntimeError("Expert tape requires implicit W2 with fused cold and direct backward projections.")
    if adjoints and (
        not _PINNED_ROUTED_DOWN
        or not PACKED_ROUTED_DROPOUT
        or not _WIDE_UP_ARENA_MIB
        or _FROZEN_SHARED_EXPERT_ADJOINT
        or _RETAIN_ROUTER_LOGITS
        or (batch_size, sequence_tokens) not in WIDE_ROUTED_DOWN_SHAPES
    ):
        raise RuntimeError("Expert adjoints require the packed wide Lightning replay.")
    if not _PINNED_ROUTED_DOWN:
        if _PINNED_DOWN_ACTIVATION_ADJOINT:
            raise RuntimeError(
                "HALO_NEMOTRON_PINNED_ROUTED_DOWN_ACTIVATION_ADJOINT requires HALO_NEMOTRON_PINNED_ROUTED_DOWN=1."
            )
        return
    layers = tuple(layer for layer in model.modules() if isinstance(layer, EPNemotronHMoELayer))
    if not layers:
        return
    if sequence_tokens is None:
        sequence_tokens = PINNED_ROUTED_DOWN_TOKENS
    shape = (batch_size, sequence_tokens)
    single = env_flag("HALO_NEMOTRON_SINGLE_W2_SLOT")
    mixed = env_flag("HALO_NEMOTRON_MIXED_W2")
    if mixed and not adjoints:
        raise RuntimeError("Mixed W2 requires the local checkpoint adjoint.")
    if single and (shape not in ((1, 32768), (2, 16384)) or not PACKED_ROUTED_DROPOUT):
        raise ValueError("Single-slot W2 requires packed Lightning replay with 32,768 tokens.")
    if _COMPACT_ROUTED_UP and shape != (1, PINNED_ROUTED_DOWN_TOKENS):
        raise RuntimeError("Compact routed-up retention requires 8K batch one with pinned routed-down replay.")
    device = layers[0].down_proj.device
    if (
        not _TMA_GROUPED_LORA
        or get_global_world_size() != 1
        or len(layers) != _LIGHTNING_ROUTED_LAYERS
        or not supports_routed_up_projection_device(device)
        or any(
            layer.ep_size != 1
            or layer.expert_tp_size != 1
            or layer.top_k != NEMOTRON_LIGHTNING_TOP_K
            or not layer._use_grouped_mm
            or not layer._uses_relu_squared
            or layer.up_proj.shape != NEMOTRON_LIGHTNING_UP_SHAPE
            or layer.down_proj.shape != NEMOTRON_LIGHTNING_DOWN_SHAPE
            or isinstance(layer.down_proj, DTensor)
            or layer.down_proj.device != device
            or layer._routed_up_banks() is None
            or layer._frozen_routed_lora_banks("down_proj", NEMOTRON_LIGHTNING_DOWN_SHAPE) is None
            for layer in layers
        )
    ):
        raise RuntimeError(
            "HALO_NEMOTRON_PINNED_ROUTED_DOWN requires the 23-block Lightning EP1 layout on one Hopper "
            "with HALO_NEMOTRON_TMA_GROUPED_LORA=1."
        )
    arena = layers[0]._pinned_down_arena
    if arena is not None:
        if (
            arena.input_shape != shape
            or (arena.expert_adjoints is not None) != adjoints
            or arena.mixed != mixed
            or arena.slots != (1 if single else 2)
            or any(layer._pinned_down_arena is not arena for layer in layers)
        ):
            raise RuntimeError("Pinned routed down model-load arenas disagree.")
        return
    with torch.cuda.device(device):
        arena = PinnedRoutedDownArena(
            device,
            len(layers),
            share_staging=True,
            slots=1 if single else 2,
            mixed=mixed,
            verify_router_replay=_RETAIN_ROUTER_LOGITS,
            fuse_activation_adjoint=_PINNED_DOWN_ACTIVATION_ADJOINT,
            sequence_tokens=sequence_tokens,
            batch_size=batch_size,
        )
    if _FROZEN_SHARED_EXPERT_ADJOINT or adjoints:
        shared = tuple(getattr(layer, layer._shared_expert_attr) for layer in layers)
        shapes = ((_SHARED_INTERMEDIATE, _SHARED_HIDDEN), (_SHARED_HIDDEN, _SHARED_INTERMEDIATE))
        if _SHARED_OVERLAP_ENABLED or any(
            module is None
            or type(module.act_fn) is not ReLUSquaredActivation
            or any(
                type(linear) is not nn.Linear
                or linear.bias is not None
                or isinstance(linear.weight, DTensor)
                or linear.weight.requires_grad
                or linear.weight.shape != shape
                or linear.weight.dtype != torch.bfloat16
                or linear.weight.device != device
                or not linear.weight.is_contiguous()
                for linear, shape in zip((module.up_proj, module.down_proj), shapes, strict=True)
            )
            for module in shared
        ):
            raise RuntimeError("Expected native frozen Lightning BF16 shared experts on the model's Hopper device.")
        warm_frozen_shared_expert(shared[0].up_proj.weight, shared[0].down_proj.weight)
        if adjoints:
            decoder = plan_layers(model)
            install_expert_adjoints(tuple(decoder[i] for i in _LIGHTNING_MOE_LAYERS), layers, arena)
            if dense_edges:
                install_dense_adjoints(decoder, shape)
        else:
            logger.info("Warmed the frozen shared expert Hopper adjoint for 23 Lightning MoE layers.")
    for index, layer in enumerate(layers):
        layer._pinned_down_arena = arena
        layer._pinned_down_layer = index
        layer._shared_expert_adjoint = _FROZEN_SHARED_EXPERT_ADJOINT
    logger.info("Nemotron pinned routed-down replay reserved one arena for 23 Lightning expert layers.")
    if single:
        logger.info("Nemotron pinned routed-down replay uses one shared cold and replay GPU buffer.")
    else:
        logger.info("Nemotron pinned routed-down replay uses two shared cold and replay GPU buffers.")
    logger.info(
        "Nemotron pinned routed-down replay configured %d tokens and %d routed rows per microbatch.",
        batch_size * sequence_tokens,
        arena.routed_rows,
    )


register_kernel_warmup(_warm_nemotron_expert_activations)


def install_lightning_qat(layers, lowp, *, weight_cacheable):
    """Replace exactly the frozen rank-32 EP1 banks during the Halo QAT loader pass."""
    if (
        not QAT_FP8
        or lowp != LowpSpec(precision="fp8", backend="native", backward_precision="fp8", apply_dense_mlp=False)
        or not (_TMA_GROUPED_LORA and TMA_UP_DX and TMA_DOWN_DX and env_flag("HALO_NEMOTRON_WARP_GROUPED"))
        or len(layers) != _LIGHTNING_ROUTED_LAYERS
        or get_global_world_size() != 1
    ):
        raise ValueError(
            "Lightning E4M3 requires native QAT, both fused adjoints and 23 unmanaged grouped EP1 blocks."
        )
    # At world size one the default EP1 shard preference disables the
    # versioned DeepGEMM cache even on a local unsharded model. Keep that
    # cache disabled. This path replaces the parameter and owns no replica.
    banks = {"up_proj": NEMOTRON_LIGHTNING_UP_SHAPE, "down_proj": NEMOTRON_LIGHTNING_DOWN_SHAPE}
    for layer in layers:
        if (
            not isinstance(layer, EPNemotronHMoELayer)
            or isinstance(layer, FSDPModule)
            or layer._lowp is not None
            or not layer._uses_relu_squared
            or layer.up_proj.device != layers[0].up_proj.device
            or layer.down_proj.device != layer.up_proj.device
            or torch.cuda.get_device_capability(layer.up_proj.device) != (9, 0)
            or any(layer._frozen_routed_lora_banks(name, shape) is None for name, shape in banks.items())
            or layer._routed_up_banks(initializing=True) is None
        ):
            raise ValueError(
                f"Expected unsharded, frozen Lightning BF16 with rank-32 adapters, got {type(layer).__name__} at {layer.up_proj.device}."
            )
    for layer in layers:
        if not layer.set_lowp_compute(lowp, weight_cacheable=weight_cacheable):
            raise RuntimeError("QAT requires grouped execution.")
        for name in banks:
            install_bank(layer, name)
        if layer._routed_up_banks() is None:
            raise RuntimeError("Frozen Lightning E4M3 bank activation failed.")
    install_backward_banks(layers, prefetch=bool(_PINNED_ROUTED_DOWN and _WIDE_UP_ARENA_MIB), resident_pairs=_DX_PAIRS)
    if _DX_PAIRS:
        count = sum(hasattr(bank, "_halo_dx_codes") for layer in layers for bank in (layer.up_proj, layer.down_proj))
        queued = sum(
            bank._halo_dx_schedule is not None for layer in layers for bank in (layer.up_proj, layer.down_proj)
        )
        if (count, queued) != (2 * _DX_PAIRS, 46 - 2 * _DX_PAIRS):
            raise RuntimeError("Incorrect frozen E4M3 reverse queue coverage.")
        logger.info("Lightning holds %d resident dX banks and streams %d through the reverse queue.", count, queued)
    logger.info("Halo QAT installed 46 frozen E4M3 expert banks and FP32 scales on one Hopper.")
    return {"precision": lowp.precision, "moe_layers": len(layers), "dense_linears": 0, "kept_blocks": []}
