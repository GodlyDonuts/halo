#!/usr/bin/env python
"""Nemotron-H's Mamba block at the release's shape on the CUDA conv kernel, whose packed path and recompute only run
here: documents equal themselves alone, each GC mode equals no GC, the grouped body equals upstream's, and the recompute
stays under its per-token memory bar."""

import functools
import statistics
import time
from os import environ
from unittest.mock import patch

import torch
from peft import LoraConfig, inject_adapter_in_model
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import (
    mamba_epilogue,
    mamba_fused_diagonal,
    mamba_input_scaling,
    mamba_norm,
    mamba_scan,
    mamba_scan_norm,
    mamba_split_conv,
    mamba_state_projections,
    mamba_state_relay,
    mamba_stream,
)
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.families.nemotron_mamba_lora import install_nemotron_mamba_lora
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_LAYER = 0
_SEED = 1234
_DOCUMENTS = {
    "even": (512,) * 16,
    "skewed": (4096, 2048, 1024, 512, 256, 128, 64, 64),
    "short": (128,) * 64,
}
_ROW_TOKENS = 8192
_LONG_ROW_TOKENS = 32768
# Stock init hides a crossed boundary below rounding.
_IN_PROJ_SCALE = 50.0
# bf16 at the block's output, a document against itself alone.
_ISOLATED = 2e-2
_CROSSED = 1e-1
_FP32_SCAN = 1e-5
_GC_GRAD_REL = 5e-3
# Peak net of the block's gradients, reentrant recompute, with the per-group scan.
_RECOMPUTE_MB_PER_TOKEN = 0.85
_TIMED_PASSES = 5


def _block(device: torch.device) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(_SEED)
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=_LAYER)
    assert isinstance(block.mixer, nemotron_modeling.NemotronHMamba2Mixer), "the release's layer 0 is Mamba"
    with torch.no_grad():
        block.mixer.in_proj.weight.mul_(_IN_PROJ_SCALE)
    return block.to(device=device, dtype=torch.bfloat16).train()


def _hidden(tokens: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(_SEED)
    hidden_size = NEMOTRON_H_RELEASE_TEXT_CONFIG["hidden_size"]
    return torch.randn(1, tokens, hidden_size, generator=generator, device=device, dtype=torch.bfloat16)


def _seq_idx(lengths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return (
        torch.cat([torch.full((length,), index, device=device) for index, length in enumerate(lengths)])
        .int()
        .unsqueeze(0)
    )


def _spans(lengths: tuple[int, ...]) -> list[tuple[int, int]]:
    edges = torch.tensor([0, *lengths]).cumsum(0).tolist()
    return list(zip(edges[:-1], edges[1:], strict=True))


def _graph_names(output: torch.Tensor) -> set[str]:
    seen, stack, names = set(), [output.grad_fn], set()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.add(type(node).__name__)
        stack.extend(next_node for next_node, _ in node.next_functions)
    return names


def test_the_conv_kernel_runs(device: torch.device) -> None:
    """The stack's proof of what it measured: the graph holds the kernel's backward, not a cuDNN convolution."""
    block = _block(device)
    names = _graph_names(block(_hidden(2048, device)))
    assert any("CausalConv1d" in name for name in names), sorted(names)
    assert not any(name.startswith("Convolution") for name in names), sorted(names)


def test_a_document_equals_itself_alone(device: torch.device, lengths: tuple[int, ...]) -> None:
    block = _block(device)
    hidden = _hidden(sum(lengths), device)
    with torch.no_grad():
        row = block(hidden, seq_idx=_seq_idx(lengths, device)).float()
        whole = block(hidden).float()
        alone = torch.cat([block(hidden[:, start:stop]).float() for start, stop in _spans(lengths)], dim=1)
    isolated, crossed = max_abs_rel_err(row, alone), max_abs_rel_err(whole, alone)
    log(f"  {len(lengths)} documents: isolated {isolated:.2e}, whole-row control {crossed:.2e}")
    assert isolated <= _ISOLATED, f"a document moved by {isolated}"
    assert crossed >= _CROSSED, f"the whole row moved only {crossed}, so the row tests nothing"


def test_upstreams_scan_refuses_the_marker(device: torch.device, stock_scan, stock_fused) -> None:
    """Upstream's dispatch raises on ``seq_idx`` without ``mamba-ssm``, so a packed row needs both replacements."""
    nemotron_modeling.mamba2_chunk_scan, patched_scan = stock_scan, nemotron_modeling.mamba2_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined, patched_fused = (
        stock_fused,
        nemotron_modeling.mamba2_split_conv1d_scan_combined,
    )
    lengths = _DOCUMENTS["even"]
    try:
        block = _block(device)
        try:
            with torch.no_grad():
                block(_hidden(sum(lengths), device), seq_idx=_seq_idx(lengths, device))
        except ValueError as error:
            assert "keep packed sequences apart" in str(error), error
        else:
            raise AssertionError("upstream took a packed row, so its dispatch no longer refuses and the pin is moot")
    finally:
        nemotron_modeling.mamba2_chunk_scan = patched_scan
        nemotron_modeling.mamba2_split_conv1d_scan_combined = patched_fused


def test_the_grouped_body_equals_upstreams(device: torch.device, stock_scan) -> None:
    """On the kernel's fp32 path, where the CPU suite cannot reach a GEMM: output and gradients."""
    block = _block(device)
    captured: dict[str, torch.Tensor] = {}
    scan = nemotron_modeling.mamba2_chunk_scan

    def capture(hidden_states, dt, A, B, C, **kwargs):
        captured.update(hidden_states=hidden_states.detach(), dt=dt.detach(), B=B.detach(), C=C.detach())
        captured.update(arguments=(A.detach(), kwargs))
        return scan(hidden_states, dt, A, B, C, **kwargs)

    nemotron_modeling.mamba2_chunk_scan = capture
    try:
        with torch.no_grad():
            block(_hidden(_ROW_TOKENS, device))
    finally:
        nemotron_modeling.mamba2_chunk_scan = scan
    A, kwargs = captured.pop("arguments")
    results = []
    for function in (stock_scan, nemotron_h._document_chunk_scan):
        # At fp32, where a leaf's stored gradient keeps what the body computed.
        inputs = {key: value.float().requires_grad_(True) for key, value in captured.items()}
        with patch.object(
            nemotron_modeling, "reshape_into_chunks", wraps=nemotron_modeling.reshape_into_chunks
        ) as pad:
            output = function(**inputs, A=A, **kwargs)
        if function is nemotron_h._document_chunk_scan:
            pad.assert_not_called()
        output.float().pow(2).sum().backward()
        results.append((output.detach(), {key: value.grad for key, value in inputs.items()}))
    (upstream, upstream_grads), (ours, grads) = results
    assert max_abs_rel_err(ours, upstream) <= _FP32_SCAN
    for key, upstream_grad in upstream_grads.items():
        assert fro_rel_err(grads[key], upstream_grad) <= _FP32_SCAN, key


def _checkpointed(block, use_reentrant: bool | None):
    """The layer's own checkpoint path, as a trainer enables it."""
    block.gradient_checkpointing = use_reentrant is not None
    if use_reentrant is not None:
        block._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=use_reentrant)
    return block


def _loss_and_grads(
    block, hidden, use_reentrant: bool | None, **kwargs
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    block.zero_grad(set_to_none=True)
    loss = _checkpointed(block, use_reentrant)(hidden, **kwargs).float().pow(2).mean()
    loss.backward()
    return loss.detach(), {name: param.grad.clone() for name, param in block.named_parameters()}


def test_every_gc_mode_equals_no_gc(
    device: torch.device, use_reentrant: bool, lengths: tuple[int, ...] | None
) -> None:
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    plain_loss, plain_grads = _loss_and_grads(block, hidden, None, **kwargs)
    loss, grads = _loss_and_grads(block, hidden, use_reentrant, **kwargs)
    assert loss.isfinite() and max_abs_rel_err(loss, plain_loss) <= _GC_GRAD_REL
    for name, plain in plain_grads.items():
        assert fro_rel_err(grads[name], plain) <= _GC_GRAD_REL, name


def test_the_recompute_stays_under_its_bar(device: torch.device, tokens: int) -> None:
    """Fails the fit table this row's bar underwrites: the recompute is the family's peak layer per token."""
    block = _block(device)
    hidden = _hidden(tokens, device).requires_grad_(True)
    grads_bytes = sum(parameter.numel() * parameter.element_size() for parameter in block.parameters())
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    _loss_and_grads(block, hidden, True)
    peak = torch.cuda.max_memory_allocated(device) - base - grads_bytes
    per_token = peak / tokens / 2**20
    log(f"  recompute peak at S={tokens}: {per_token:.3f} MB/token")
    assert per_token <= _RECOMPUTE_MB_PER_TOKEN, f"{per_token} MB/token"


def test_lightning_hopper_training_kernels(
    device: torch.device, use_epilogue: bool, fuse_diagonal: bool, bf16_dot: bool, bf16_states: bool
) -> None:
    """Compare packed loss with FP32 and checkpointed gradients with their precision-matched reference."""
    config = NemotronHConfig(**nemotron_h_lightning_config())
    config._attn_implementation = "sdpa"
    torch.manual_seed(_SEED)
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=_LAYER).to(device=device, dtype=torch.bfloat16).train()
    assert isinstance(block.mixer, nemotron_modeling.NemotronHMamba2Mixer)
    segments = torch.cat([_seq_idx(lengths, device) for lengths in ((130, 133), (39, 98, 126))])
    generator = torch.Generator(device=device).manual_seed(_SEED)
    hidden = torch.randn(
        (*segments.shape, config.hidden_size), generator=generator, device=device, dtype=torch.bfloat16
    )
    hidden.requires_grad_(True)
    with patch.dict(environ, {"HALO_NEMOTRON_MAMBA_KERNELS": "0"}):
        stock_loss, stock_grads = _loss_and_grads(block, hidden, True, seq_idx=segments)
    env = {
        "HALO_NEMOTRON_MAMBA_KERNELS": "1",
        "HALO_NEMOTRON_MAMBA_EPILOGUE": str(int(use_epilogue)),
        "HALO_NEMOTRON_MAMBA_FUSED_DIAGONAL": str(int(fuse_diagonal)),
        "HALO_NEMOTRON_MAMBA_BF16_DIAGONAL": str(int(bf16_dot)),
        "HALO_NEMOTRON_MAMBA_BF16_STATE_PROJECTIONS": str(int(bf16_states)),
    }
    with patch.dict(environ, env):
        warm_registered_kernels(block)
        index = torch.cuda.current_device()
        kernels = (
            mamba_scan._contract_tiles_kernel,
            mamba_scan._tile_gradients_kernel,
            mamba_scan._reduce_causal_partials,
            mamba_scan._state_scan_kernel,
            mamba_scan._state_scan_backward_kernel,
            mamba_norm._gated_norm_forward,
            mamba_norm._gated_norm_backward,
        )
        expected = {"_MambaInterchunkBackward", "_MambaGatedNormBackward"}
        if bf16_states:
            decay_kernel = mamba_state_projections._state_decay_kernel
            assert len(decay_kernel.device_caches[index][0]) >= 2
            kernels += (decay_kernel,)
            expected.update(("_MambaStateSummaryBackward", "_MambaOffProjectionBackward"))
        if fuse_diagonal:
            kernels += (mamba_fused_diagonal._fused_diagonal_kernel,)
            expected.add("_MambaFusedDiagonalBackward")
        else:
            expected.add("_MambaDiagonalBackward")
        if use_epilogue:
            kernels += (mamba_epilogue._epilogue_forward_kernel, mamba_epilogue._epilogue_backward_kernel)
            expected.add("_MambaScanEpilogueBackward")
        warmed = [len(kernel.device_caches[index][0]) for kernel in kernels]
        names = _graph_names(_checkpointed(block, None)(hidden, seq_idx=segments))
        assert expected <= names, names
        loss, grads = _loss_and_grads(block, hidden, True, seq_idx=segments)
        reference_grads = stock_grads
        if bf16_dot or bf16_states:
            # The primitive tests compare the BF16 contractions with their rounded FP64 oracles.
            # Here the retained graph verifies that checkpoint replay keeps the same BF16 adjoints.
            reference_loss, reference_grads = _loss_and_grads(block, hidden, None, seq_idx=segments)
            assert max_abs_rel_err(loss, reference_loss) <= _GC_GRAD_REL
            stock_errors = {name: fro_rel_err(grad, stock_grads[name]) for name, grad in grads.items()}
            log(f"  BF16 gradient drift from FP32: {stock_errors}")
        assert [len(kernel.device_caches[index][0]) for kernel in kernels] == warmed
    assert loss.isfinite() and max_abs_rel_err(loss, stock_loss) <= _GC_GRAD_REL
    for name, reference in reference_grads.items():
        assert grads[name].isfinite().all() and fro_rel_err(grads[name], reference) <= _GC_GRAD_REL, name


def test_lightning_four_operands(device: torch.device) -> None:
    """The state multiply must precede rounding even though the diagonal input is BF16."""
    rng = torch.Generator(device=device).manual_seed(2105)
    conv = torch.randn(2, 256, 6144, device=device, generator=rng, dtype=torch.bfloat16)
    h, b, c = conv.split((4096, 1024, 1024), -1)
    h = h.unflatten(-1, (64, 64))
    b, c = (t.unflatten(-1, (8, 128)) for t in (b, c))
    dt = torch.rand(2, 256, 64, device=device, generator=rng)
    decay = torch.rand(2, 64, 2, 128, device=device, generator=rng)
    diag, state, bp, cp = mamba_input_scaling._prepare_scan(h, b, c, dt, decay)
    x = (h.float() * dt.unsqueeze(-1)).unflatten(1, (2, 128))
    factor = decay.permute(0, 2, 3, 1).unsqueeze(-1)
    expected = (x * factor).bfloat16()
    assert not torch.equal(expected, (x.bfloat16().float() * factor).bfloat16())
    assert torch.equal(state, expected.permute(0, 1, 3, 4, 2).reshape(-1, 512, 128))
    assert torch.equal(diag, x.bfloat16().transpose(2, 3))
    for packed, src in ((bp, b), (cp, c)):
        assert torch.equal(packed, src.unflatten(1, (2, 128)).transpose(2, 3))


def test_lightning_state_product(device: torch.device, batch: int = 2, length: int = 256) -> None:
    """The state product must reach every adjoint with exactly the old FP32 bits."""
    rng = torch.Generator(device=device).manual_seed(721)
    chunks = length // 128

    def sample(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=rng, device=device, dtype=dtype)

    hidden = sample(batch, length, 6144, dtype=torch.bfloat16)[..., :4096].unflatten(-1, (64, 64))
    dt = sample(batch, length, 64)
    decay = sample(batch, 64, chunks, 128)
    diag = sample(batch, chunks, 128, 64, 64)
    residual = sample(batch, length, 64, 64)
    state = sample(batch * chunks * 8, 512, 128, dtype=torch.bfloat16)
    basis = sample(batch, chunks, 8, 128, 128, dtype=torch.bfloat16)
    projected = mamba_state_projections.bmm_fp32(state, basis.flatten(0, 2).transpose(-2, -1))
    # The full-width control reduces the decay gradient in its own kernel.
    # A comparison against two forms of the merged VJP misses that rounding.
    standalone = (batch, length) != (1, 8192)
    if standalone:
        x = (hidden.float() * dt[..., None]).unflatten(1, (chunks, 128))
        d_values, d_decay = mamba_state_projections._launch_state_decay(x, decay, 8, grad_scaled=projected)
        grad = diag + d_values
        d_step = (grad.flatten(1, 2) * hidden.float()).sum(dim=-1)
    for dtype in (torch.float32, torch.bfloat16):
        scale = sample(64, dtype=dtype)
        if standalone:
            d_hidden = grad.flatten(1, 2) * dt[..., None] + residual * scale.float()[None, None, :, None]
            expected = d_hidden.bfloat16(), d_step, d_decay
        else:
            expected = mamba_state_relay.mamba_state_input_vjp(
                None, decay, projected, diag, hidden, dt, residual, scale
            )
        result = mamba_state_relay.mamba_state_input_vjp(None, decay, state, diag, hidden, dt, residual, scale, basis)
        for field, a, b in zip(("hidden", "step", "decay"), expected, result, strict=True):
            assert torch.isfinite(a).all() and torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            ), field
        del expected, result


def test_lightning_input_scaling(device: torch.device, residual_dtype: torch.dtype) -> None:
    generator = torch.Generator(device).manual_seed(_SEED)
    tokens, chunk, groups, heads, width = _ROW_TOKENS, 128, 8, 64, 64
    chunks = tokens // chunk
    storage = torch.randn((1, tokens, 6144), generator=generator, device=device, dtype=torch.bfloat16)
    hidden = storage[..., : heads * width].unflatten(-1, (heads, width)).requires_grad_()
    dt = torch.rand((1, tokens, heads), generator=generator, device=device).requires_grad_()
    diag = torch.randn((1, chunks, chunk, heads, width), generator=generator, device=device)
    raw_off = torch.randn((1, chunks, groups, chunk, heads // groups, width), generator=generator, device=device)
    raw_off = raw_off.transpose(2, 3)
    decay = -torch.rand((1, heads, chunks, chunk), generator=generator, device=device)
    scale = torch.randn(heads, generator=generator, device=device, dtype=residual_dtype).requires_grad_()
    cotangents = tuple(torch.randn(hidden.shape, generator=generator, device=device) for _ in range(2))
    inputs = (hidden, dt, scale)

    mamba_input_scaling.warm_mamba_input_scaling(device, residual_dtype)
    kernels = (
        mamba_input_scaling._input_scaling_kernel,
        mamba_epilogue._epilogue_forward_kernel,
        mamba_epilogue._epilogue_backward_kernel,
    )
    index = torch.cuda.current_device()
    warmed = tuple(len(kernel.device_caches[index][0]) for kernel in kernels)
    assert all(warmed)
    scaled, residual = mamba_input_scaling.scale_mamba_input(hidden, dt)
    output = mamba_epilogue.mamba_scan_epilogue(diag, raw_off, decay, hidden, scale, hidden_adjoint=residual)
    grads = torch.autograd.grad((scaled, output), inputs, cotangents)
    assert tuple(len(kernel.device_caches[index][0]) for kernel in kernels) == warmed

    native_hidden = hidden.float()
    native_scaled = native_hidden * dt[..., None]
    native_output = mamba_epilogue.mamba_scan_epilogue(diag, raw_off, decay, native_hidden, scale)
    native_grads = torch.autograd.grad((native_scaled, native_output), inputs, cotangents)
    assert torch.equal(scaled, native_scaled)
    assert torch.equal(output, native_output)
    for grad, native in zip(grads, native_grads, strict=True):
        assert torch.equal(grad, native)


def test_lightning_state_relay(device: torch.device, residual_dtype: torch.dtype) -> None:
    generator = torch.Generator(device).manual_seed(_SEED)
    tokens, chunk, groups, heads, width, state = _ROW_TOKENS, 128, 8, 64, 64, 128

    def random(shape, dtype=torch.bfloat16):
        return torch.randn(shape, generator=generator, device=device, dtype=dtype)

    storage = random((1, tokens, 6144))
    hidden = storage[..., : heads * width].unflatten(-1, (heads, width)).requires_grad_()
    dt = random((1, tokens, heads)).requires_grad_()
    A = (-random((heads,), torch.float32).abs()).requires_grad_()
    B = random((1, tokens, groups, state)).requires_grad_()
    C = random((1, tokens, groups, state)).requires_grad_()
    D = random((heads,), residual_dtype).requires_grad_()
    dt_bias = random((heads,)).requires_grad_()
    inputs = (hidden, dt, A, B, C, D, dt_bias)
    initial = torch.zeros((1, heads, width, state), device=device, dtype=torch.float32)
    cotangents = (random(hidden.shape, torch.float32), random(initial.shape, torch.float32))

    config = NemotronHConfig(**nemotron_h_lightning_config())
    config._attn_implementation = "sdpa"
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=_LAYER).to(device=device, dtype=torch.bfloat16)
    assert isinstance(block.mixer, nemotron_modeling.NemotronHMamba2Mixer)
    env = {
        "HALO_NEMOTRON_MAMBA_KERNELS": "1",
        "HALO_NEMOTRON_MAMBA_EPILOGUE": "1",
        "HALO_NEMOTRON_MAMBA_FUSED_DIAGONAL": "1",
        "HALO_NEMOTRON_MAMBA_BF16_DIAGONAL": "1",
        "HALO_NEMOTRON_MAMBA_BF16_STATE_PROJECTIONS": "1",
    }
    with patch.dict(environ, env):
        warm_registered_kernels(block)
    kernels = (
        mamba_input_scaling._input_scaling_kernel,
        mamba_state_relay._merge_state_input_vjp,
        mamba_epilogue._epilogue_forward_kernel,
        mamba_epilogue._epilogue_backward_kernel,
        mamba_state_projections._state_decay_kernel,
    )
    index = torch.cuda.current_device()
    warmed = tuple(len(kernel.device_caches[index][0]) for kernel in kernels)
    assert all(warmed)

    def scan(initial_state):
        return nemotron_h._grouped_chunk_scan(
            hidden,
            dt,
            A,
            B,
            C,
            chunk,
            D,
            dt_bias,
            initial_state,
            True,
            (0.0, float("inf")),
            use_kernels=True,
            use_epilogue=True,
            use_fused_diagonal=True,
            bf16_dot=True,
            bf16_states=True,
        )

    def compare(relay_run, native_run):
        for relay, native in zip(relay_run, native_run, strict=True):
            if relay is None or native is None:
                assert relay is native
            else:
                torch.testing.assert_close(relay, native, rtol=0, atol=0)

    # An explicit zero initial state gives the same scan and uses the native adjoints.
    native = scan(initial)
    reference = torch.autograd.grad(native, inputs, cotangents)
    output = scan(None)
    assert "_MambaScalingWithStateRelayBackward" in _graph_names(output[0])
    assert tuple(len(kernel.device_caches[index][0]) for kernel in kernels) == warmed
    grads = torch.autograd.grad(output, inputs, cotangents)
    assert tuple(len(kernel.device_caches[index][0]) for kernel in kernels) == warmed
    compare(output, native)
    compare(grads, reference)

    native_final = scan(initial)[1]
    relay_final = scan(None)[1]
    native_grads = torch.autograd.grad(native_final, inputs, cotangents[1], allow_unused=True)
    relay_grads = torch.autograd.grad(relay_final, inputs, cotangents[1], allow_unused=True)
    compare(relay_grads, native_grads)
    assert tuple(len(kernel.device_caches[index][0]) for kernel in kernels) == warmed


def test_state_relay_refuses_incomplete_groups(device: torch.device) -> None:
    values = torch.zeros((1, 1, 128, 9, 64), device=device, dtype=torch.float32)
    decay = values.new_ones((1, 9, 1, 128))
    state_adjoint = values.new_zeros((8, 64, 128))
    rows = values.flatten(1, 2)
    hidden = rows.to(torch.bfloat16)
    dt = values.new_ones((1, 128, 9))
    D = values.new_ones(9)
    with patch.object(mamba_state_relay, "_merge_state_input_vjp") as kernel:
        try:
            mamba_state_relay.mamba_state_input_vjp(values, decay, state_adjoint, values, hidden, dt, rows, D)
        except ValueError as error:
            assert "feature-major FP32 BMM adjoint" in str(error), error
        else:
            raise AssertionError("The state adjoint must cover every input head.")
        kernel.__getitem__.assert_not_called()


def test_native_lightning_scan_gated_norm(
    device: torch.device,
    shape: tuple[int, int] = (1, _ROW_TOKENS),
    *,
    residual_dtype: torch.dtype | None = None,
    use_rank32_variant: bool = True,
) -> None:
    """Exercise the normal mixer, reentrant warm signatures, and its BF16 projection adapters."""
    config = NemotronHConfig(**nemotron_h_lightning_config())
    config._attn_implementation = "sdpa"
    torch.manual_seed(_SEED)
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=_LAYER).to(device=device, dtype=torch.bfloat16).train()
    mixer = block.mixer.requires_grad_(False)
    if residual_dtype is not None:
        mixer.D = torch.nn.Parameter(mixer.D.detach().to(residual_dtype), requires_grad=False)
    env = dict.fromkeys(
        (
            "HALO_NEMOTRON_MAMBA_KERNELS",
            "HALO_NEMOTRON_MAMBA_EPILOGUE",
            "HALO_NEMOTRON_MAMBA_FUSED_DIAGONAL",
            "HALO_NEMOTRON_MAMBA_BF16_DIAGONAL",
            "HALO_NEMOTRON_MAMBA_BF16_STATE_PROJECTIONS",
            "HALO_NEMOTRON_MAMBA_RANK32_LORA",
            "HALO_NEMOTRON_MAMBA_SCAN_NORM",
            "HALO_NEMOTRON_MAMBA_EXTENDED_SCAN_NORM",
            "HALO_NEMOTRON_MAMBA_BF16_SUMMARY_ADJOINT",
            "HALO_NEMOTRON_MAMBA_DUAL_CARRY_PACK",
            "HALO_NEMOTRON_MAMBA_BF16_OFF_ADJOINT",
            "CAUSAL_CONV1D_DETERMINISTIC",
        ),
        "1",
    )
    env["HALO_NEMOTRON_MAMBA_RANK32_LORA"] = "1" if use_rank32_variant else "0"
    env["HALO_NEMOTRON_MAMBA_EXTENDED_SCAN_NORM"] = (
        "1" if shape in mamba_scan_norm.LIGHTNING_EXTENDED_SCAN_NORM_SHAPES else "0"
    )
    generator = torch.Generator(device=device).manual_seed(_SEED)
    with patch.dict(environ, env):
        warm_registered_kernels(block)
        lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["in_proj", "out_proj"])
        inject_adapter_in_model(lora, mixer)
        for role in ("in_proj", "out_proj"):
            layer = getattr(mixer, role)
            layer.lora_A["default"].to(torch.bfloat16)
            layer.lora_B["default"].to(torch.bfloat16)
            with torch.no_grad():
                layer.lora_B["default"].weight.normal_(std=0.013, generator=generator)
        install_nemotron_mamba_lora(block)
        assert all(
            ("default" in getattr(mixer, role).lora_variant) == use_rank32_variant for role in ("in_proj", "out_proj")
        )
        hidden = torch.randn(
            (*shape, config.hidden_size), generator=generator, device=device, dtype=torch.bfloat16
        ).requires_grad_()
        cotangent = torch.randn(hidden.shape, generator=generator, device=device, dtype=hidden.dtype)
        grads = (hidden, *(p for p in mixer.parameters() if p.requires_grad))
        assert len(grads) == 5
        rng = torch.cuda.get_rng_state(device)
        cpu_rng = torch.get_rng_state()
        kernels = (
            mamba_scan_norm._direct_boundary,
            mamba_state_relay._merge_state_input_vjp,
            mamba_scan._dual_recurrence_kernel,
            mamba_scan._state_summary_adjoint_kernel,
            mamba_stream._stream_state,
            mamba_stream._reverse_stream,
        )

        def caches():
            return tuple(set(fn.device_caches[torch.cuda.current_device()][0]) for fn in kernels)

        warmed = caches()
        observed = []

        def run(flag, off_flag="0"):
            for tensor in grads:
                tensor.grad = None
            torch.cuda.set_rng_state(rng, device)
            torch.set_rng_state(cpu_rng)
            flags = {
                "HALO_NEMOTRON_MAMBA_SCAN_NORM": flag,
                "HALO_NEMOTRON_MAMBA_BF16_OFF_ADJOINT": off_flag,
            }
            with patch.dict(environ, flags):
                output = checkpoint(mixer, hidden, use_reentrant=True, preserve_rng_state=True)
                output.backward(cotangent)
            return (
                output.detach(),
                *(tensor.grad for tensor in grads),
                torch.cuda.get_rng_state(device),
                torch.get_rng_state(),
            )

        def fused(*args, off_adjoint=None):
            batch, length = shape
            raw_off, conv, gate = args[1], args[3], args[5]
            assert conv.shape == (batch, length, 64, 64) and gate.shape == (batch, length, 4096)
            assert conv.stride()[1:] == (6144, 64, 1) and gate.stride()[1:] == (10304, 1)
            if batch > 1:
                assert (conv.stride(0), gate.stride(0)) == (length * 6144, length * 10304)
            assert raw_off.shape == (batch, length // 128, 128, 8, 8, 64)
            assert raw_off.transpose(2, 3).is_contiguous()
            observed.append((torch.is_grad_enabled(), off_adjoint is not None))
            return mamba_scan_norm.mamba_scan_gated_norm(*args, off_adjoint=off_adjoint)

        carry_calls = []
        stream_calls = []

        def stream(*args, **kwargs):
            raw, edge = mamba_stream.mamba_stream_state(*args, **kwargs)
            replay = torch.is_grad_enabled()
            assert (edge is not None) == replay
            assert raw.shape[:2] == (shape[0], shape[1] // 128) and raw.dtype == torch.float32
            if replay:
                assert edge.dtype == torch.bfloat16 and edge.shape == raw.shape
            stream_calls.append(replay)
            return raw, edge

        def carry(*args, **kwargs):
            history, final, packed = mamba_scan.mamba_interchunk_with_carry_pack(*args, **kwargs)
            cold = shape in mamba_scan_norm.LIGHTNING_CHECKPOINT_SHAPES and not torch.is_grad_enabled()
            assert (history is None) == (final is None) == cold
            carry_calls.append(cold)
            return history, final, packed

        with (
            patch.object(nemotron_h, "mamba_scan_gated_norm", fused),
            patch.object(nemotron_h, "mamba_interchunk_with_carry_pack", carry),
            patch.object(nemotron_h, "mamba_stream_state", stream),
        ):
            native = run("0")
            candidate = run("1")
            bf16_off = run("1", off_flag="1")
        # The ordered stream owns both the packed state and its consumer.
        # An independent carry call in either pass would duplicate that work.
        assert not carry_calls
        assert stream_calls == [False, True], stream_calls
        assert observed == [(False, False), (True, False), (False, False), (True, True)], observed
        assert all(warmed) and caches() == warmed
        for before, direct, off in zip(native, candidate, bf16_off, strict=True):
            assert before.isfinite().all()
            reference = before.contiguous().view(torch.uint8)
            assert torch.equal(reference, direct.contiguous().view(torch.uint8))
            assert torch.equal(reference, off.contiguous().view(torch.uint8))

        if shape in ((1, 8192), (4, 4096), (1, 2048)):
            # Isolate the new convolution edge, holding the rank-32 and scan paths fixed.
            mamba_split_conv.warm_projected_conv(device)
            kernel = mamba_split_conv._projected_dx
            compiled = set(kernel.device_caches[torch.cuda.current_device()][0])
            with patch.dict(environ, {"HALO_NEMOTRON_QAT_FP8": "1", "HALO_NEMOTRON_QAT_SPLIT_CONV": "1"}):
                with patch.object(nemotron_h, "projected_conv", wraps=mamba_split_conv.projected_conv) as projected:
                    split = run("1", off_flag="1")
                assert projected.call_count == 2
            assert compiled and set(kernel.device_caches[torch.cuda.current_device()][0]) == compiled
            for ref, value in zip(bf16_off, split, strict=True):
                assert torch.equal(ref.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))


def _layer_milliseconds(device: torch.device, lengths: tuple[int, ...] | None) -> float:
    """One layer's reentrant forward and backward, median over a few passes after the first."""
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    times = []
    for _ in range(_TIMED_PASSES + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _loss_and_grads(block, hidden, True, **kwargs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times[1:])


@gpu_test_main(exact_world_size=1, prefix="nemotron_mamba_mixer")
def run(ctx):
    stock_scan = nemotron_modeling.mamba2_chunk_scan
    stock_fused = nemotron_modeling.mamba2_split_conv1d_scan_combined
    apply_nemotron_h_patches()
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "the_conv_kernel_runs", lambda: test_the_conv_kernel_runs(device))
    for name, lengths in _DOCUMENTS.items():
        record_check(
            checks,
            f"a_document_equals_itself_alone[{name}]",
            functools.partial(test_a_document_equals_itself_alone, device, lengths),
        )
    record_check(
        checks,
        "upstreams_scan_refuses_the_marker",
        lambda: test_upstreams_scan_refuses_the_marker(device, stock_scan, stock_fused),
    )
    record_check(
        checks, "the_grouped_body_equals_upstreams", lambda: test_the_grouped_body_equals_upstreams(device, stock_scan)
    )
    for use_reentrant in (True, False):
        for name, lengths in (("whole_row", None), ("documents", _DOCUMENTS["even"])):
            record_check(
                checks,
                f"every_gc_mode_equals_no_gc[reentrant={use_reentrant}-{name}]",
                functools.partial(test_every_gc_mode_equals_no_gc, device, use_reentrant, lengths),
            )
    for tokens in (_ROW_TOKENS, _LONG_ROW_TOKENS):
        record_check(
            checks,
            f"the_recompute_stays_under_its_bar[{tokens}]",
            functools.partial(test_the_recompute_stays_under_its_bar, device, tokens),
        )
    if torch.cuda.get_device_capability(device) == (9, 0):
        record_check(checks, "lightning_state_product", functools.partial(test_lightning_state_product, device))
        record_check(checks, "lightning_four_operands", functools.partial(test_lightning_four_operands, device))
        record_check(checks, "native_lightning_scan_gated_norm", lambda: test_native_lightning_scan_gated_norm(device))
        for batch, length in mamba_scan_norm.LIGHTNING_SCAN_NORM_SHAPES[1:]:
            record_check(
                checks,
                f"native_lightning_scan_gated_norm_{length}x{batch}",
                functools.partial(
                    test_native_lightning_scan_gated_norm, device, (batch, length), use_rank32_variant=False
                ),
            )
        record_check(
            checks,
            "state_relay_refuses_incomplete_groups",
            functools.partial(test_state_relay_refuses_incomplete_groups, device),
        )
        for residual_dtype in (torch.bfloat16, torch.float32):
            record_check(
                checks,
                f"lightning_input_scaling[{residual_dtype}]",
                functools.partial(test_lightning_input_scaling, device, residual_dtype),
            )
            record_check(
                checks,
                f"lightning_state_relay[{residual_dtype}]",
                functools.partial(test_lightning_state_relay, device, residual_dtype),
            )
        modes = (
            (False, False, False, False),
            (True, False, False, False),
            (False, True, False, False),
            (True, True, False, False),
            (True, True, True, False),
            (True, True, True, True),
        )
        for use_epilogue, fuse_diagonal, bf16_dot, bf16_states in modes:
            record_check(
                checks,
                f"lightning_hopper_training_kernels[{use_epilogue=},{fuse_diagonal=},{bf16_dot=},{bf16_states=}]",
                functools.partial(
                    test_lightning_hopper_training_kernels, device, use_epilogue, fuse_diagonal, bf16_dot, bf16_states
                ),
            )
    metrics = {"layer_ms[whole_row]": _layer_milliseconds(device, None)}
    metrics.update({f"layer_ms[{name}]": _layer_milliseconds(device, lengths) for name, lengths in _DOCUMENTS.items()})
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
