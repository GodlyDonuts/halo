"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from contextlib import nullcontext
from contextvars import ContextVar
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.activations import ReLUSquaredActivation

from halo.env import env_flag
from halo.kernels.mamba_epilogue import mamba_scan_epilogue
from halo.kernels.mamba_fused_diagonal import mamba_fused_diagonal, supports_mamba_fused_diagonal
from halo.kernels.mamba_input_scaling import (
    prepare_mamba_scan,
    scale_mamba_state_relay,
    warm_mamba_input_scaling,
    warm_mamba_state_relay,
)
from halo.kernels.mamba_norm import mamba_gated_norm
from halo.kernels.mamba_scan import (
    mamba_interchunk_with_carry_pack,
    mamba_interchunk_with_summary_adjoint,
    mamba_scan_diagonal,
    mamba_scan_interchunk,
    warm_mamba_carry_pack,
    warm_mamba_summary_adjoint,
)
from halo.kernels.mamba_scan_norm import (
    LIGHTNING_CHECKPOINT_SHAPES,
    LIGHTNING_EXTENDED_SCAN_NORM_SHAPES,
    LIGHTNING_SCAN_NORM_SHAPES,
    LIGHTNING_SCAN_NORM_TOKENS,
    mamba_scan_gated_norm,
    mamba_scan_norm_supported,
    warm_mamba_scan_gated_norm,
)
from halo.kernels.mamba_scan_replay import ScanPacket
from halo.kernels.mamba_split_conv import projected_conv, warm_projected_conv
from halo.kernels.mamba_state_projections import mamba_off_projection, mamba_state_summary, share_mamba_basis
from halo.kernels.mamba_stream import INLINE_SUMMARY, mamba_stream_state, scan_inputs, warm_stream_state
from halo.kernels.moe_permute import warm_permute_kernels
from halo.kernels.moe_route_sort import warm_route_sort_kernels
from halo.kernels.nemotron_grouped_lora import NEMOTRON_LIGHTNING_UP_SHAPE, warm_nemotron_grouped_lora
from halo.kernels.relu_squared import warm_relu_squared
from halo.kernels.routed_up_b_adjoint import WIDE_ROUTED_B_ADJOINT, warm_routed_up_b_adjoint
from halo.kernels.routed_up_projection import (
    NEMOTRON_LIGHTNING_TOP_K,
    supports_routed_up_projection_device,
    warm_routed_up_projection,
)
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.families.nemotron_live_scan import LiveScan
from halo.models.families.nemotron_mamba_lora import warm_nemotron_mamba_lora
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup, register_load_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import get_global_world_size, is_global_main_process, launcher_global_world_size

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
_MAMBA_KERNELS_ENV = "HALO_NEMOTRON_MAMBA_KERNELS"
_MAMBA_EPILOGUE_ENV = "HALO_NEMOTRON_MAMBA_EPILOGUE"
_MAMBA_FUSED_DIAGONAL_ENV = "HALO_NEMOTRON_MAMBA_FUSED_DIAGONAL"
_MAMBA_BF16_DIAGONAL_ENV = "HALO_NEMOTRON_MAMBA_BF16_DIAGONAL"
_MAMBA_BF16_STATE_ENV = "HALO_NEMOTRON_MAMBA_BF16_STATE_PROJECTIONS"
_MAMBA_SCAN_NORM_ENV = "HALO_NEMOTRON_MAMBA_SCAN_NORM"
_MAMBA_EXTENDED_SCAN_NORM_ENV = "HALO_NEMOTRON_MAMBA_EXTENDED_SCAN_NORM"
_MAMBA_BF16_OFF_ADJOINT_ENV = "HALO_NEMOTRON_MAMBA_BF16_OFF_ADJOINT"
_MAMBA_SUMMARY_ADJOINT_ENV = "HALO_NEMOTRON_MAMBA_BF16_SUMMARY_ADJOINT"
_MAMBA_CARRY_PACK_ENV = "HALO_NEMOTRON_MAMBA_DUAL_CARRY_PACK"
_MAMBA_SPLIT_CONV_ENV = "HALO_NEMOTRON_QAT_SPLIT_CONV"
_MAMBA_DTYPES = (torch.bfloat16, torch.float32)

_warmed_mamba_scans: set[tuple[torch.device, int, int, int, int, int, torch.dtype | None, bool, bool, bool]] = set()
_warmed_single_scans: set[torch.device] = set()
_warmed_mamba_norms: set[tuple[torch.device, int, int, torch.dtype, torch.dtype]] = set()


class _PendingMambaNorm(NamedTuple):
    placeholder: torch.Tensor
    diagonal: torch.Tensor
    raw_off: torch.Tensor
    decay: torch.Tensor
    hidden: torch.Tensor
    residual_scale: torch.Tensor
    hidden_adjoint: torch.Tensor
    off_adjoint: torch.Tensor | None


class _DeferredScan(NamedTuple):
    placeholder: torch.Tensor
    inputs: tuple[torch.Tensor, ...]
    arguments: dict


@functools.cache
def _report_inner_scan(device: torch.device, length: int) -> None:
    logger.info("Lightning recomputed the deterministic scan alone on %s for 1 x %d tokens.", device, length)


def _checkpointed_scan(norm, pending, gate):
    # Dropout and both projections stay outside this deterministic region.
    first = True

    def run(hidden, dt, rates, b, c, scale, bias, z, weight, **arguments):
        nonlocal first
        if not first:
            _report_inner_scan(hidden.device, hidden.size(1))
        first = False
        scope = _MambaNormScope(norm, bf16_off_adjoint=True)
        y, _ = _grouped_chunk_scan(
            hidden, dt, rates, b, c, D=scale, dt_bias=bias, initial_states=None, norm_scope=scope, **arguments
        )
        data = scope.consume(y.flatten(2))
        if not isinstance(data, _PendingMambaNorm) or data.off_adjoint is None:
            raise RuntimeError("The Lightning scan checkpoint requires a packed off-diagonal gradient.")
        return _apply_scan_norm(data, z, weight, norm.variance_epsilon)

    return checkpoint(
        run, *pending.inputs, gate, norm.weight, use_reentrant=False, preserve_rng_state=False, **pending.arguments
    )


def _apply_scan_norm(pending, gate, weight, epsilon):
    _, diag, off, decay, hidden, scale, hidden_adjoint, off_adjoint = pending
    return mamba_scan_gated_norm(
        diag, off, decay, hidden, scale, gate, weight, hidden_adjoint, epsilon, off_adjoint=off_adjoint
    )


class _MambaNormScope:
    """Carry one scan into the owning mixer's norm across the upstream reshape."""

    def __init__(self, norm: nn.Module, *, bf16_off_adjoint: bool = False) -> None:
        self.norm = norm
        self.bf16_off_adjoint = bf16_off_adjoint
        self.fused = False
        self.live_scan: LiveScan | None = None
        self.packet: dict | None = None
        self.pending: _PendingMambaNorm | _DeferredScan | None = None

    def defer(self, diagonal, raw_off, decay, hidden, residual_scale, hidden_adjoint, *, off_adjoint=None):
        if self.pending is not None:
            raise RuntimeError("Nemotron Mamba staged more than one scan for its gated norm.")
        placeholder = hidden.new_empty((), dtype=torch.float32).expand(hidden.shape)
        self.pending = _PendingMambaNorm(
            placeholder, diagonal, raw_off, decay, hidden, residual_scale, hidden_adjoint, off_adjoint
        )
        return placeholder

    def consume(self, hidden_states: torch.Tensor) -> _PendingMambaNorm | _DeferredScan | None:
        pending = self.pending
        if pending is None:
            return None
        placeholder = pending.placeholder
        if (
            hidden_states.shape != placeholder.flatten(2).shape
            or hidden_states.dtype != placeholder.dtype
            or hidden_states.device != placeholder.device
            or hidden_states.data_ptr() != placeholder.data_ptr()
        ):
            raise RuntimeError("Nemotron Mamba gated norm did not receive the deferred scan view.")
        self.pending = None
        return pending


_mamba_norm_scope: ContextVar[_MambaNormScope | None] = ContextVar("nemotron_mamba_norm", default=None)


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


@functools.cache
def _is_hopper(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


@functools.cache
def _record_shared_basis(device: torch.device, batch: int, length: int) -> None:
    logger.info("Lightning shared BF16 Mamba bases on %s for %d x %d tokens.", device, batch, length)


@functools.cache
def _record_prefix_scan(device: torch.device, batch: int, length: int) -> None:
    logger.info("Lightning reused the Mamba decay prefix on %s for %d x %d tokens.", device, batch, length)


@functools.cache
def _record_compact_scan(device: torch.device, batch: int, length: int) -> None:
    logger.info("Lightning shared BF16 scan history on %s for %d x %d tokens.", device, batch, length)


@functools.cache
def _record_packed_scan(device: torch.device, batch: int, length: int) -> None:
    logger.info("Lightning prepared four scan operands on %s for %d x %d tokens.", device, batch, length)


def _grouped_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    *,
    use_kernels=False,
    use_epilogue=False,
    use_fused_diagonal=False,
    bf16_dot=False,
    bf16_states=False,
    norm_scope=None,
):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_adjoint = state_adjoint = None
    original_relay_shape = (batch, length) == (1, LIGHTNING_SCAN_NORM_TOKENS)
    scoped_relay_shape = norm_scope is not None and (batch, length) in LIGHTNING_SCAN_NORM_SHAPES
    carry_pack_shape = original_relay_shape or (batch, length) in LIGHTNING_CHECKPOINT_SHAPES
    use_state_relay = (
        use_kernels
        and use_epilogue
        and use_fused_diagonal
        and bf16_dot
        and bf16_states
        and initial_states is None
        and D.dtype in _MAMBA_DTYPES
        and hidden_states.dtype == torch.bfloat16
        and (original_relay_shape or scoped_relay_shape)
        and (heads, head_dim, groups, state_size, chunk_size) == (64, 64, 8, 128, 128)
        and hidden_states.stride()[1:] == (6144, 64, 1)
        and (batch == 1 or hidden_states.stride(0) == length * 6144)
        and _is_hopper(hidden_states.device)
    )
    compact = env_flag("HALO_NEMOTRON_QAT_COMPACT_SCAN")
    if compact and not (
        use_state_relay
        and scoped_relay_shape
        and norm_scope.bf16_off_adjoint
        and env_flag("HALO_NEMOTRON_QAT_PREFIX_SCAN")
        and env_flag("HALO_NEMOTRON_QAT_FP8")
        and env_flag(_MAMBA_CARRY_PACK_ENV)
        and env_flag(_MAMBA_SUMMARY_ADJOINT_ENV)
        and get_global_world_size() == 1
    ):
        raise ValueError("Compact Mamba requires the packed single-rank QAT scan and both BF16 adjoints.")
    packet = None if norm_scope is None else norm_scope.packet
    if packet is not None and not compact:
        raise RuntimeError("A stored Lightning scan requires compact QAT.")
    use_summary_adjoint = (
        use_state_relay
        and carry_pack_shape
        and norm_scope is not None
        and norm_scope.bf16_off_adjoint
        and torch.is_grad_enabled()
        and env_flag(_MAMBA_SUMMARY_ADJOINT_ENV)
    )
    use_stream_state = (
        use_state_relay
        and (batch, length) in LIGHTNING_SCAN_NORM_SHAPES
        and norm_scope is not None
        and norm_scope.bf16_off_adjoint
        and env_flag(_MAMBA_CARRY_PACK_ENV)
        and (use_summary_adjoint or not torch.is_grad_enabled())
    )
    inline_summary = INLINE_SUMMARY and compact and use_stream_state
    basis_inputs = None
    prepared = summary_values = sources = forward_sources = None
    packed_b = packed_c = packed_basis = None
    if use_state_relay:
        A = (A.float() * dt).unflatten(1, (-1, chunk_size)).permute(0, 3, 1, 2)
        A_cumsum = torch.cumsum(A, dim=-1)
        decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
        if all(
            t.dtype == torch.bfloat16
            and t.stride()[1:] == (6144, 128, 1)
            and (batch == 1 or t.stride(0) == length * 6144)
            for t in (B, C)
        ):
            if torch.is_grad_enabled():
                basis_inputs = (B.unflatten(1, (-1, chunk_size)), C.unflatten(1, (-1, chunk_size)))
            live_scan = norm_scope.live_scan if norm_scope is not None else None
            scan_sources = scan_inputs(hidden_states, dt, decay, include_cold=inline_summary)
            sources = scan_sources if torch.is_grad_enabled() else None
            forward_sources = scan_sources if inline_summary else None
            if packet is not None and torch.is_grad_enabled():
                y_diag, raw_off, hidden_adjoint, off_adjoint = ScanPacket.replay(
                    packet, hidden_states, dt, decay, D, A_cumsum, basis_inputs, sources
                )
                _record_compact_scan(hidden_states.device, batch, length)
                return norm_scope.defer(
                    y_diag, raw_off, A_cumsum, hidden_states, D, hidden_adjoint, off_adjoint=off_adjoint
                ), None
            if live_scan is not None:
                operands = (hidden_states, B, C, dt, decay)
            (scaled_hidden, hidden_adjoint, state_adjoint, B, C, prepared, summary_values, packed_b, packed_c) = (
                prepare_mamba_scan(hidden_states, dt, decay, D, B, C, compact=compact, inline_summary=inline_summary)
            )
            if live_scan is not None:
                live_scan.prepare(operands, prepared, summary_values, packed_c, inline=sources is not None)
            _record_packed_scan(hidden_states.device, batch, length)
        else:
            if inline_summary:
                raise RuntimeError("Inline Lightning state operands require the original BF16 B and C views.")
            scaled_hidden, hidden_adjoint, state_adjoint = scale_mamba_state_relay(hidden_states, dt, decay, D)
    else:
        hidden_states = hidden_states.float()
        scaled_hidden = hidden_states * dt[..., None]
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    if not use_epilogue:
        residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    def chunk(tensor: torch.Tensor) -> torch.Tensor:
        if pad_size:
            return nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        return tensor.unflatten(1, (-1, chunk_size))

    x = chunk(scaled_hidden)
    if (
        use_fused_diagonal
        and bf16_dot
        and bf16_states
        and (prepared is not None or B.dtype == C.dtype == torch.bfloat16)
        and (heads, head_dim, groups, state_size, chunk_size) == (64, 64, 8, 128, 128)
        and _is_hopper(x.device)
    ):
        if prepared is None:
            B, packed_b = share_mamba_basis(chunk(B))
            C, packed_c = share_mamba_basis(chunk(C))
        else:
            B, C = chunk(B), chunk(C)
        packed_basis = (packed_b, packed_c)
        _record_shared_basis(x.device, batch, length)
    else:
        B, C = chunk(B.float()), chunk(C.float())
    chunks = x.shape[1]
    if not use_state_relay:
        A = chunk(A.float() * dt).permute(0, 3, 1, 2)
        A_cumsum = torch.cumsum(A, dim=-1)

    if use_fused_diagonal:
        prefix = env_flag("HALO_NEMOTRON_QAT_PREFIX_SCAN")
        if prefix:
            if not env_flag("HALO_NEMOTRON_QAT_FP8") or prepared is None or get_global_world_size() != 1:
                raise ValueError("Shared Mamba prefixes require the single-rank packed Lightning QAT path.")
            _record_prefix_scan(x.device, batch, length)
        diagonal = mamba_fused_diagonal(
            B,
            C,
            A_cumsum if prefix else A,
            x,
            bf16_dot=bf16_dot,
            packed_basis=packed_basis,
            prepared=prepared,
            basis_inputs=basis_inputs,
            prefix=prefix,
            inputs=sources,
        )
        if basis_inputs is not None:
            y_diag, B, C = diagonal
        else:
            y_diag = diagonal
    else:
        if not use_kernels:
            L = torch.exp(nemotron_modeling.segment_sum(A))
        G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
        if use_kernels:
            y_diag = mamba_scan_diagonal(G, A, x, heads_per_group)
            del G
        else:
            M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
            del G, L
            y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
            del M

    if not use_state_relay:
        decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    summary_adjoint = None
    if use_stream_state:
        if prepared is None or packed_basis is None:
            raise RuntimeError("The ordered Lightning scan requires all four packed inputs.")
        result = mamba_stream_state(
            B,
            C,
            state_adjoint,
            A_cumsum[..., -1],
            summary_values,
            packed_b,
            packed_c,
            compact=compact,
            inputs=sources,
            retain=packet is not None,
            forward_inputs=forward_sources,
        )
        if packet is None:
            raw_off, off_adjoint = result
        else:
            raw_off, off_adjoint, history = result
            ScanPacket(y_diag, raw_off, history, packed_b, packed_c).store(packet)
        if norm_scope.live_scan is not None:
            norm_scope.live_scan.finish_scan()
        if compact and torch.is_grad_enabled():
            _record_compact_scan(hidden_states.device, batch, length)
        return norm_scope.defer(
            y_diag, raw_off, A_cumsum, hidden_states, D, hidden_adjoint, off_adjoint=off_adjoint
        ), None
    if bf16_states:
        summary = mamba_state_summary(
            B,
            x,
            decay,
            packed_basis=packed_b,
            prepared=summary_values,
            state_adjoint=state_adjoint,
            bf16_adjoint=use_summary_adjoint,
        )
        if use_summary_adjoint:
            states, summary_adjoint = summary
        else:
            states = summary
    else:
        x_decay = (x * decay.permute(0, 2, 3, 1)[..., None]).reshape(
            batch, chunks, chunk_size, groups, heads_per_group, head_dim
        )
        states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
        del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    chunk_decay = A_cumsum[:, :, :, -1]
    packed_states = None
    if (
        use_state_relay
        and carry_pack_shape
        and norm_scope is not None
        and norm_scope.bf16_off_adjoint
        and env_flag(_MAMBA_CARRY_PACK_ENV)
    ):
        states, final_state, packed_states = mamba_interchunk_with_carry_pack(
            previous,
            states,
            chunk_decay,
            summary_adjoint,
            packed_only=not original_relay_shape and not torch.is_grad_enabled(),
        )
    elif summary_adjoint is not None:
        states, final_state = mamba_interchunk_with_summary_adjoint(previous, states, chunk_decay, summary_adjoint)
    else:
        if use_kernels:
            new_states = mamba_scan_interchunk(previous, states, chunk_decay)
        else:
            decay_chunk = nemotron_modeling.segment_sum(F.pad(chunk_decay, (1, 0)))
            joined = torch.cat([previous, states], dim=1)
            new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
        states, final_state = new_states[:, :-1], new_states[:, -1]

    off_adjoint = None
    if bf16_states:
        if (
            use_state_relay
            and norm_scope is not None
            and norm_scope.bf16_off_adjoint
            and torch.is_grad_enabled()
            and (C.requires_grad or states.requires_grad)
        ):
            raw_off, off_adjoint = mamba_off_projection(
                C, states, bf16_adjoint=True, packed_carried_states=packed_states, packed_basis=packed_c
            )
        else:
            raw_off = mamba_off_projection(C, states, packed_carried_states=packed_states, packed_basis=packed_c)
    else:
        grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
        raw_off = torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states)
    if use_epilogue:
        if use_state_relay and norm_scope is not None:
            return norm_scope.defer(
                y_diag, raw_off, A_cumsum, hidden_states, D, hidden_adjoint, off_adjoint=off_adjoint
            ), final_state
        return mamba_scan_epilogue(
            y_diag,
            raw_off,
            A_cumsum,
            hidden_states,
            D,
            hidden_adjoint=hidden_adjoint,
            raw_hidden_adjoint=use_state_relay,
        ), final_state
    y_off = (
        raw_off.reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    del raw_off
    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    use_kernels = env_flag(_MAMBA_KERNELS_ENV) and _is_hopper(hidden_states.device)
    use_epilogue = use_kernels and env_flag(_MAMBA_EPILOGUE_ENV) and D.dtype in _MAMBA_DTYPES
    use_fused_diagonal = bf16_dot = bf16_states = False
    if use_kernels:
        heads, head_dim = hidden_states.shape[2:]
        groups, state = B.shape[2:]
        use_fused_diagonal = (
            env_flag(_MAMBA_FUSED_DIAGONAL_ENV)
            and B.dtype == C.dtype == torch.bfloat16
            and supports_mamba_fused_diagonal(chunk_size, heads, head_dim, groups, state)
        )
        bf16_inputs = use_fused_diagonal and hidden_states.dtype == torch.bfloat16
        bf16_dot = bf16_inputs and env_flag(_MAMBA_BF16_DIAGONAL_ENV)
        bf16_states = bf16_inputs and env_flag(_MAMBA_BF16_STATE_ENV)
        key = (
            hidden_states.device,
            heads,
            head_dim,
            groups,
            state,
            chunk_size,
            D.dtype if use_epilogue else None,
            use_fused_diagonal,
            bf16_dot,
            bf16_states,
        )
        if hidden_states.device in _warmed_single_scans:
            scope = _mamba_norm_scope.get()
            batch, length = hidden_states.shape[:2]
            if (
                key[1:] != (64, 64, 8, 128, 128, D.dtype, True, True, True)
                or D.dtype not in _MAMBA_DTYPES
                or (batch, length) not in LIGHTNING_SCAN_NORM_SHAPES
                or scope is None
                or not scope.bf16_off_adjoint
                or seq_idx is not None
                or initial_states is not None
                or return_final_states
                or not env_flag(_MAMBA_SUMMARY_ADJOINT_ENV)
                or not env_flag(_MAMBA_CARRY_PACK_ENV)
                or hidden_states.stride()[1:] != (6144, 64, 1)
                or (batch != 1 and hidden_states.stride(0) != length * 6144)
                or B.stride()[1:] != (6144, 128, 1)
                or C.stride()[1:] != (6144, 128, 1)
            ):
                raise RuntimeError("The warmed single-document Lightning scan requires packed training operands.")
        elif key not in _warmed_mamba_scans:
            raise RuntimeError("Nemotron-H Mamba scan layout was not warmed. Load the model through Halo.")
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
        "use_kernels": use_kernels,
        "use_epilogue": use_epilogue,
        "use_fused_diagonal": use_fused_diagonal,
        "bf16_dot": bf16_dot,
        "bf16_states": bf16_states,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        norm_scope = _mamba_norm_scope.get() if seq_idx is None and not return_final_states else None
        if (
            norm_scope is not None
            and norm_scope.bf16_off_adjoint
            and hidden_states.shape[:2] == (1, 2048)
            and not env_flag("HALO_NEMOTRON_RESIDENT_MAMBA")
            and initial_states is None
            and torch.is_grad_enabled()
            and not in_backward_pass()
        ):
            if norm_scope.pending is not None:
                raise RuntimeError("Lightning scan checkpoint already has inputs.")
            # Keep exactly the convolution views and input projection that the mixer
            # already owns. Build the scan only once the upstream gate reaches RMSNorm.
            placeholder = hidden_states.new_empty((), dtype=torch.float32).expand(hidden_states.shape)
            inputs = (hidden_states, dt, A, B, C, scan_arguments.pop("D"), scan_arguments.pop("dt_bias"))
            norm_scope.pending = _DeferredScan(placeholder, inputs, scan_arguments)
            return placeholder
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, norm_scope=norm_scope, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


class _ScanLayout(NamedTuple):
    num_heads: int
    head_dim: int
    n_groups: int
    ssm_state_size: int
    chunk_size: int
    time_step_limit: tuple


def _warm_mamba_scan(
    mixer: _ScanLayout,
    device: torch.device,
    residual_dtype: torch.dtype | None,
    use_fused_diagonal: bool,
    bf16_dot: bool,
    bf16_states: bool,
) -> None:
    heads, width, groups, state, chunk = (
        mixer.num_heads,
        mixer.head_dim,
        mixer.n_groups,
        mixer.ssm_state_size,
        mixer.chunk_size,
    )
    key = (device, heads, width, groups, state, chunk, residual_dtype, use_fused_diagonal, bf16_dot, bf16_states)
    if key in _warmed_mamba_scans:
        return
    length = chunk + 1
    hidden = torch.zeros((1, length, heads, width), device=device, dtype=torch.bfloat16, requires_grad=True)
    dt = hidden.new_zeros((1, length, heads), requires_grad=True)
    decay = hidden.new_full((heads,), -1, dtype=torch.float32, requires_grad=True)
    b = hidden.new_zeros((1, length, groups, state), requires_grad=True)
    c = torch.zeros_like(b, requires_grad=True)
    use_epilogue = residual_dtype is not None
    bias = hidden.new_zeros(heads)
    with torch.autocast(device.type, enabled=False):
        for train_residual in (False, True) if use_epilogue else (False,):
            skip = hidden.new_ones(heads, dtype=residual_dtype or hidden.dtype, requires_grad=train_residual)
            inputs = (hidden, dt, decay, b, c, skip) if train_residual else (hidden, dt, decay, b, c)
            output, final = _grouped_chunk_scan(
                hidden,
                dt,
                decay,
                b,
                c,
                chunk,
                skip,
                bias,
                None,
                True,
                mixer.time_step_limit,
                use_kernels=True,
                use_epilogue=use_epilogue,
                use_fused_diagonal=use_fused_diagonal,
                bf16_dot=bf16_dot,
                bf16_states=bf16_states,
            )
            torch.autograd.grad(output.square().mean() + final.square().mean(), inputs)
    _warmed_mamba_scans.add(key)


def _warm_mamba_norm(
    norm: nn.Module, device: torch.device, gate_dtype: torch.dtype, weight_dtype: torch.dtype
) -> None:
    width = norm.weight.numel()
    group = norm.group_size
    key = (device, width, group, gate_dtype, weight_dtype)
    if key in _warmed_mamba_norms or group & (group - 1):
        return
    hidden = torch.ones((1, 8, width), device=device, dtype=torch.float32, requires_grad=True)
    gate = torch.ones_like(hidden, dtype=gate_dtype, requires_grad=True)
    for train_weight in (False, True):
        weight = hidden.new_ones(width, dtype=weight_dtype, requires_grad=train_weight)
        inputs = (hidden, gate, weight) if train_weight else (hidden, gate)
        output = mamba_gated_norm(hidden, gate, weight, group, norm.variance_epsilon)
        torch.autograd.grad(output.square().mean(), inputs)
    _warmed_mamba_norms.add(key)


@functools.cache
def _warm_four_operands(device: torch.device, residual_dtype: torch.dtype, *, compact: bool = False) -> None:
    capacity = torch.zeros((1, 256, 6144), device=device, dtype=torch.bfloat16, requires_grad=True)
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        hidden, b, c = capacity.split((4096, 1024, 1024), -1)
        hidden = hidden.unflatten(-1, (64, 64))
        dt = torch.ones(1, 256, 64, device=device, dtype=torch.float32, requires_grad=True)
        decay = torch.ones(1, 64, 2, 128, device=device, dtype=torch.float32, requires_grad=True)
        scale = torch.ones(64, device=device, dtype=residual_dtype)
        prefix = env_flag("HALO_NEMOTRON_QAT_PREFIX_SCAN")
        rate = dt.unflatten(1, (2, 128)).permute(0, 3, 1, 2)
        basis_inputs = tuple(t.unflatten(1, (2, 128)).unflatten(-1, (8, 128)) for t in (b, c))
        sources = scan_inputs(hidden, dt, decay)
        if INLINE_SUMMARY:
            prepare_mamba_scan(
                hidden,
                dt,
                decay,
                scale,
                b.unflatten(-1, (8, 128)),
                c.unflatten(-1, (8, 128)),
                compact=compact,
                inline_summary=True,
            )
        x, residual, state, b, c, diag, summary, bp, cp = prepare_mamba_scan(
            hidden, dt, decay, scale, b.unflatten(-1, (8, 128)), c.unflatten(-1, (8, 128)), compact=compact
        )
        x, b, c = (t.unflatten(1, (2, 128)) for t in (x, b, c))
        y, b, c = mamba_fused_diagonal(
            b,
            c,
            torch.cumsum(rate, dim=-1) if prefix else rate,
            x,
            bf16_dot=True,
            packed_basis=(bp, cp),
            prepared=diag,
            basis_inputs=basis_inputs,
            prefix=prefix,
            inputs=sources,
        )
        # The state relay accepts a zero-stride FP32 edge even for a compact diagonal.
        state_input = dt.new_empty(()).expand_as(x) if compact else x
        out = mamba_state_summary(b, state_input, decay, packed_basis=bp, prepared=summary, state_adjoint=state)
        torch.autograd.grad(
            (y, out, residual), (capacity, dt, decay), tuple(torch.ones_like(t) for t in (y, out, residual))
        )


def _warm_scan_layout(mixer: _ScanLayout, device: torch.device, norm_group: int) -> None:
    use_epilogue = env_flag(_MAMBA_EPILOGUE_ENV)
    use_fused_diagonal = env_flag(_MAMBA_FUSED_DIAGONAL_ENV)
    bf16_dot = env_flag(_MAMBA_BF16_DIAGONAL_ENV)
    bf16_states = env_flag(_MAMBA_BF16_STATE_ENV)
    fuse_norm = env_flag(_MAMBA_SCAN_NORM_ENV) and get_global_world_size() == 1
    warm_bf16_off_adjoint = fuse_norm and env_flag(_MAMBA_BF16_OFF_ADJOINT_ENV)
    can_fuse_diagonal = use_fused_diagonal and supports_mamba_fused_diagonal(
        mixer.chunk_size, mixer.num_heads, mixer.head_dim, mixer.n_groups, mixer.ssm_state_size
    )
    if (
        env_flag("HALO_NEMOTRON_QAT_FP8")
        and use_epilogue
        and can_fuse_diagonal
        and bf16_dot
        and bf16_states
        and warm_bf16_off_adjoint
        and env_flag(_MAMBA_SUMMARY_ADJOINT_ENV)
        and env_flag(_MAMBA_CARRY_PACK_ENV)
        and env_flag(_MAMBA_EXTENDED_SCAN_NORM_ENV)
        and (mixer.num_heads, mixer.head_dim, mixer.n_groups, mixer.ssm_state_size, mixer.chunk_size, norm_group)
        == (64, 64, 8, 128, 128, 512)
    ):
        # This training path uses the joined diagonal, streamed recurrence and fused norm exclusively.
        # Keep its admission separate from the generic scan keys, which also allow arbitrary documents.
        compact = env_flag("HALO_NEMOTRON_QAT_COMPACT_SCAN")
        if compact and not env_flag("HALO_NEMOTRON_QAT_PREFIX_SCAN"):
            raise ValueError("Compact Mamba requires shared QAT prefixes.")
        if device not in _warmed_single_scans:
            for residual_dtype in _MAMBA_DTYPES:
                _warm_four_operands(device, residual_dtype, compact=compact)
                warm_mamba_scan_gated_norm(device, residual_dtype, compact=compact)
                warm_mamba_scan_gated_norm(device, residual_dtype, bf16_off_adjoint=True, compact=compact)
            warm_stream_state(device, compact=compact)
            _warmed_single_scans.add(device)
            logger.info("Lightning warmed only the packed single-document Mamba scan on %s.", device)
        return
    if env_flag("HALO_NEMOTRON_QAT_COMPACT_SCAN"):
        raise ValueError("Compact history requires the Lightning QAT single-document scan.")
    modes = [(False, False, False)]
    if can_fuse_diagonal:
        modes.append((True, False, False))
        if bf16_dot or bf16_states:
            modes.append((True, bf16_dot, bf16_states))
    for fused, reduced_dot, reduced_states in modes:
        for dtype in (None, *_MAMBA_DTYPES) if use_epilogue else (None,):
            _warm_mamba_scan(mixer, device, dtype, fused, reduced_dot, reduced_states)
    if (
        use_epilogue
        and can_fuse_diagonal
        and bf16_dot
        and bf16_states
        and (mixer.num_heads, mixer.head_dim, mixer.n_groups, mixer.ssm_state_size, mixer.chunk_size)
        == (64, 64, 8, 128, 128)
    ):
        for residual_dtype in _MAMBA_DTYPES:
            warm_mamba_input_scaling(device, residual_dtype)
            warm_mamba_state_relay(device, residual_dtype)
            _warm_four_operands(device, residual_dtype)
            if fuse_norm and norm_group == 512:
                warm_mamba_scan_gated_norm(device, residual_dtype)
                if warm_bf16_off_adjoint:
                    warm_mamba_scan_gated_norm(device, residual_dtype, bf16_off_adjoint=True)
                    if env_flag(_MAMBA_SUMMARY_ADJOINT_ENV):
                        warm_mamba_summary_adjoint(device)
                    if env_flag(_MAMBA_CARRY_PACK_ENV):
                        warm_mamba_carry_pack(device)
                        warm_stream_state(device)


def _warm_mamba_kernels(model: nn.Module) -> None:
    if not env_flag(_MAMBA_KERNELS_ENV):
        return
    for mixer in model.modules():
        if not isinstance(mixer, nemotron_modeling.NemotronHMamba2Mixer):
            continue
        device = mixer.A_log.device
        if not _is_hopper(device):
            continue
        with torch.cuda.device(device):
            if env_flag(_MAMBA_SPLIT_CONV_ENV):
                if get_global_world_size() != 1 or not env_flag("HALO_NEMOTRON_QAT_FP8"):
                    raise RuntimeError("The frozen split adjoint is restricted to one Lightning QAT rank.")
                warm_projected_conv(device)
            layout = _ScanLayout(
                mixer.num_heads,
                mixer.head_dim,
                mixer.n_groups,
                mixer.ssm_state_size,
                mixer.chunk_size,
                tuple(mixer.time_step_limit),
            )
            _warm_scan_layout(layout, device, mixer.norm.group_size)
            if device in _warmed_single_scans:
                continue
            for gate_dtype in _MAMBA_DTYPES:
                for weight_dtype in _MAMBA_DTYPES:
                    _warm_mamba_norm(mixer.norm, device, gate_dtype, weight_dtype)


def _patch_mamba_norm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward
    verify_upstream_parameters(original_forward, ("self", "hidden_states", "gate"), "apply_nemotron_h_patches")

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        weight = self.weight
        scope = _mamba_norm_scope.get()
        if scope is not None and scope.norm is self and (pending := scope.consume(hidden_states)) is not None:
            if isinstance(pending, _DeferredScan):
                scope.fused = True
                return _checkpointed_scan(self, pending, gate)
            _, diag, off, decay, hidden, scale, hidden_adjoint, off_adjoint = pending
            if mamba_scan_norm_supported(diag, off, decay, hidden, scale, gate, weight, hidden_adjoint):
                scope.fused = True
                return _apply_scan_norm(pending, gate, weight, self.variance_epsilon)
            if hidden.device in _warmed_single_scans or hidden.shape[:2] in LIGHTNING_CHECKPOINT_SHAPES:
                raise RuntimeError("The wide Lightning gated norm did not receive the native scan and adjoint layout.")
            if off_adjoint is not None:
                raise RuntimeError("The fused Mamba norm must consume the packed off-diagonal adjoint.")
            hidden_states = mamba_scan_epilogue(
                diag, off, decay, hidden, scale, hidden_adjoint=hidden_adjoint, raw_hidden_adjoint=True
            ).flatten(2)
        device = hidden_states.device
        group = self.group_size
        if (
            not env_flag(_MAMBA_KERNELS_ENV)
            or not _is_hopper(device)
            or gate is None
            or hidden_states.dtype != torch.float32
            or gate.dtype not in _MAMBA_DTYPES
            or weight.dtype not in _MAMBA_DTYPES
            or group & (group - 1)
            or hidden_states.numel() == 0
            or hidden_states.stride(-1) != 1
            or gate.stride(-1) != 1
            or weight.stride(0) != 1
            or hidden_states.shape != gate.shape
        ):
            return original_forward(self, hidden_states, gate)
        key = (device, weight.numel(), group, gate.dtype, weight.dtype)
        if key not in _warmed_mamba_norms:
            raise RuntimeError("Nemotron-H Mamba norm layout was not warmed. Load the model through Halo.")
        return mamba_gated_norm(hidden_states, gate, weight, group, self.variance_epsilon)

    patch_layer_forward(norm_cls, forward)


def _training_mixer(mixer, hidden_states, attention_mask, kwargs):
    """Use the existing mixer projections, scan, norm and adapters for a full training row."""
    if (
        attention_mask is not None
        or kwargs.get("seq_idx") is not None
        or not env_flag("HALO_NEMOTRON_QAT_FP8")
        or not env_flag(_MAMBA_BF16_OFF_ADJOINT_ENV)
        or mixer.activation not in ("silu", "swish")
        or (mixer.num_heads, mixer.head_dim, mixer.n_groups, mixer.ssm_state_size, mixer.chunk_size)
        != (64, 64, 8, 128, 128)
    ):
        raise RuntimeError("The frozen split convolution needs full, unpadded Lightning training rows.")
    projected = mixer.in_proj(hidden_states)
    gate, hidden, b, c, dt = projected_conv(
        projected, mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias, nemotron_modeling.causal_conv1d_fn
    )
    scan = nemotron_modeling.mamba2_chunk_scan(
        hidden.unflatten(-1, (64, 64)),
        dt,
        -torch.exp(mixer.A_log.float()),
        b.unflatten(-1, (8, 128)),
        c.unflatten(-1, (8, 128)),
        chunk_size=mixer.chunk_size,
        D=mixer.D,
        z=None,
        return_final_states=False,
        dt_bias=mixer.dt_bias,
        dt_softplus=True,
        initial_states=None,
        dt_limit=mixer.time_step_limit,
        **kwargs,
    )
    return mixer.out_proj(mixer.norm(scan.flatten(2), gate).to(hidden_states.dtype))


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        shape = hidden_states.shape[:2]
        if (
            not env_flag(_MAMBA_SCAN_NORM_ENV)
            or not self.training
            or cache is not None
            or kwargs.get("seq_idx") is not None
            or hidden_states.ndim != 3
            or hidden_states.size(-1) != 2688
            or shape not in LIGHTNING_SCAN_NORM_SHAPES
            or (shape in LIGHTNING_EXTENDED_SCAN_NORM_SHAPES and not env_flag(_MAMBA_EXTENDED_SCAN_NORM_ENV))
            or hidden_states.dtype != torch.bfloat16
            or self.norm.group_size != 512
            or self.norm.weight.dtype != torch.bfloat16
            or not _is_hopper(hidden_states.device)
            or get_global_world_size() != 1
            or torch.compiler.is_compiling()
            or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled("cuda")
        ):
            if hidden_states.device in _warmed_single_scans or env_flag(_MAMBA_SPLIT_CONV_ENV):
                raise RuntimeError("Single-document Lightning warmup requires the fused training mixer.")
            return original_forward(self, hidden_states, cache, attention_mask, **kwargs)
        scope = _MambaNormScope(self.norm, bf16_off_adjoint=env_flag(_MAMBA_BF16_OFF_ADJOINT_ENV))
        queue = getattr(self, "_live_scan_queue", None)
        if getattr(self, "_keep_scan_packet", False):
            owner = active_recompute_scope()
            if (
                owner is None
                or not owner.grad_enabled
                or not owner.reentrant_with_rng
                or owner.is_recompute != torch.is_grad_enabled()
                or queue is not None
            ):
                raise RuntimeError("Compact scan packet lost its owning reentrant checkpoint.")
            scope.packet = owner.slot(self, "compact_scan")
        if queue is not None:
            if not torch.is_grad_enabled() or in_backward_pass() or torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Live Lightning scan requires an ordinary retained mixer.")
            scope.live_scan = LiveScan(*queue)
        token = _mamba_norm_scope.set(scope)
        try:
            with scope.live_scan.capture() if scope.live_scan is not None else nullcontext():
                if env_flag(_MAMBA_SPLIT_CONV_ENV):
                    output = _training_mixer(self, hidden_states, attention_mask, kwargs)
                else:
                    output = original_forward(self, hidden_states, cache, attention_mask, **kwargs)
        finally:
            _mamba_norm_scope.reset(token)
        if scope.pending is not None:
            raise RuntimeError("Nemotron Mamba returned before consuming its deferred gated norm.")
        if shape in LIGHTNING_CHECKPOINT_SHAPES and not scope.fused:
            raise RuntimeError("The wide Lightning mixer did not consume its fused gated norm.")
        return output

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def _warm_unwrapped_expert_activations(model: nn.Module) -> None:
    # The single-rank eager loader finalizes the original experts before it adds grouped EP layers.
    banks = [
        layer.experts.up_proj
        for layer in model.modules()
        if isinstance(layer, nemotron_modeling.NemotronHMoE) and type(layer.experts.act_fn) is ReLUSquaredActivation
    ]
    for device in {bank.device for bank in banks}:
        warm_relu_squared(device)
    tma_lora = env_flag("HALO_NEMOTRON_TMA_GROUPED_LORA") and get_global_world_size() == 1
    if env_flag("HALO_NEMOTRON_FUSED_ROUTED_UP") or tma_lora:
        experts, hidden, intermediate = NEMOTRON_LIGHTNING_UP_SHAPE
        for device in {
            bank.device
            for bank in banks
            if bank.shape == (experts, intermediate, hidden) and supports_routed_up_projection_device(bank.device)
        }:
            warm_routed_up_projection(device, hidden, NEMOTRON_LIGHTNING_TOP_K)
            if tma_lora:
                warm_nemotron_grouped_lora(device)


def _warm_lightning_placement(device: torch.device) -> None:
    """Schedule EP1's native deterministic route sort and permutation contracts during weight loading."""
    experts, hidden, _ = NEMOTRON_LIGHTNING_UP_SHAPE
    warm_route_sort_kernels(NEMOTRON_LIGHTNING_TOP_K, experts, device)
    warm_permute_kernels(16, hidden, NEMOTRON_LIGHTNING_TOP_K, device, torch.bfloat16)
    logger.info("Lightning warmed the native EP1 route sort and permutations on %s.", device)


def _lightning_load_plan(config, dtype):
    """Generate no random inputs and never read or mutate a checkpoint tensor."""
    if (
        getattr(config, "model_type", None) != "nemotron_h"
        or dtype != torch.bfloat16
        or not env_flag("HALO_NEMOTRON_WARP_GROUPED")
        or not env_flag("HALO_NEMOTRON_TMA_GROUPED_LORA")
        or not env_flag(_MAMBA_KERNELS_ENV)
        or get_global_world_size() != 1
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability(0) != (9, 0)
    ):
        return ()
    if (
        (config.n_routed_experts, config.hidden_size, config.moe_intermediate_size) != NEMOTRON_LIGHTNING_UP_SHAPE
        or config.num_experts_per_tok != NEMOTRON_LIGHTNING_TOP_K
        or (config.mamba_num_heads, config.mamba_head_dim, config.n_groups, config.ssm_state_size, config.chunk_size)
        != (64, 64, 8, 128, 128)
    ):
        return ()
    device = torch.device("cuda", 0)
    layout = _ScanLayout(
        config.mamba_num_heads,
        config.mamba_head_dim,
        config.n_groups,
        config.ssm_state_size,
        config.chunk_size,
        tuple(config.time_step_limit),
    )
    hidden = config.hidden_size

    # Outputs, input derivatives and adapter derivatives use independent compile keys.
    jobs = [
        functools.partial(_warm_scan_layout, layout, device, layout.num_heads * layout.head_dim // layout.n_groups),
        functools.partial(warm_routed_up_projection, device, hidden, NEMOTRON_LIGHTNING_TOP_K),
        functools.partial(warm_nemotron_grouped_lora, device),
    ]
    if WIDE_ROUTED_B_ADJOINT or env_flag("HALO_NEMOTRON_FUSED_ROUTED_UP_B_ADJOINT"):
        jobs.append(functools.partial(warm_routed_up_b_adjoint, device))
    if env_flag("HALO_NEMOTRON_QAT_FP8") and launcher_global_world_size() == 1:
        jobs.append(functools.partial(_warm_lightning_placement, device))
    logger.info("Lightning is warming %d independent kernel groups while weights load.", len(jobs))
    return tuple(jobs)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_mamba_norm()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_load_warmup(_lightning_load_plan)
    register_kernel_warmup(_warm_mamba_kernels)
    register_kernel_warmup(warm_nemotron_mamba_lora)
    register_kernel_warmup(_warm_unwrapped_expert_activations)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
