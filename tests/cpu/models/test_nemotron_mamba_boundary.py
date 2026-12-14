"""The deferred Lightning scan reaches only the gated norm bound to a flat row."""

import pytest
import torch

from halo.kernels import mamba_scan_norm, mamba_state_projections
from halo.models.families import nemotron_h


def test_deferred_mamba_scan_keeps_only_a_scalar_until_norm():
    scope = nemotron_h._MambaNormScope(torch.nn.Identity())
    hidden = torch.empty((1, 8, 2, 4), dtype=torch.bfloat16)
    operands = [torch.empty(1) for _ in range(5)]
    diagonal, off, decay, scale, adjoint = operands
    view = scope.defer(diagonal, off, decay, hidden, scale, adjoint)
    assert view.dtype == torch.float32 and view.untyped_storage().nbytes() == 4
    pending = scope.consume(view.reshape(1, 8, 8))
    assert pending is not None and pending.hidden is hidden and pending.hidden_adjoint is adjoint
    assert scope.pending is None


def test_deferred_mamba_scan_rejects_a_different_norm_input():
    scope = nemotron_h._MambaNormScope(torch.nn.Identity())
    hidden = torch.empty((1, 8, 2, 4), dtype=torch.bfloat16)
    other = torch.empty(1)
    view = scope.defer(other, other, other, hidden, other, other)
    unrelated = torch.empty_like(view.flatten(2))
    with pytest.raises(RuntimeError, match="deferred scan view"):
        scope.consume(unrelated)
    with pytest.raises(RuntimeError, match="more than one scan"):
        scope.defer(other, other, other, hidden, other, other)


def test_deferred_mamba_scan_keeps_the_off_diagonal_edge_on_its_norm():
    scope = nemotron_h._MambaNormScope(torch.nn.Identity(), bf16_off_adjoint=True)
    hidden = torch.empty((1, 8, 2, 4), dtype=torch.bfloat16)
    other = torch.empty(1)
    off_adjoint = other.new_empty((), dtype=torch.bfloat16).expand(1, 8, 2, 4)
    view = scope.defer(other, other, other, hidden, other, other, off_adjoint=off_adjoint)
    pending = scope.consume(view.flatten(2))
    assert pending is not None and pending.off_adjoint is off_adjoint


@pytest.mark.parametrize(("markers", "return_final"), [(None, False), ((0, 0, 1, 1), False), (None, True)])
def test_mamba_norm_scope_is_only_passed_to_the_flat_stateless_scan(monkeypatch, markers, return_final):
    hidden = torch.zeros((1, 4, 1, 1))
    dt = torch.zeros((1, 4, 1))
    model_vector = torch.zeros(1)
    expected = nemotron_h._MambaNormScope(torch.nn.Identity())
    calls = []

    def scan(states, *args, norm_scope=None, **kwargs):
        calls.append(norm_scope)
        return states, model_vector

    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_KERNELS", "0")
    monkeypatch.setattr(nemotron_h, "_grouped_chunk_scan", scan)
    seq_idx = torch.tensor([markers]) if markers is not None else None
    token = nemotron_h._mamba_norm_scope.set(expected)
    try:
        nemotron_h._document_chunk_scan(
            hidden,
            dt,
            model_vector,
            hidden,
            hidden,
            2,
            model_vector,
            model_vector,
            None,
            True,
            (0.0, float("inf")),
            return_final,
            seq_idx=seq_idx,
        )
    finally:
        nemotron_h._mamba_norm_scope.reset(token)
    chosen = expected if markers is None and not return_final else None
    assert calls and all(scope is chosen for scope in calls)


@pytest.fixture
def off_projection_inputs(monkeypatch):
    monkeypatch.setattr(mamba_state_projections, "bmm_fp32", lambda a, b: torch.bmm(a.float(), b.float()))
    rand = torch.Generator().manual_seed(37)
    basis = torch.randn((1, 2, 4, 2, 3), generator=rand).requires_grad_()
    states = torch.randn((1, 2, 4, 2, 3), generator=rand).requires_grad_()
    return basis, states


def test_packed_mamba_adjoint_uses_the_native_fp32_bmm_vjp(off_projection_inputs):
    basis, states = off_projection_inputs
    native = mamba_state_projections._MambaOffProjection.apply(basis, states, None)
    raw, packed = mamba_state_projections._MambaOffProjectionWithBF16Adjoint.apply(basis, states, None)
    incoming = torch.linspace(0.123, 0.839, native.numel()).reshape_as(native)
    rounded = incoming.transpose(2, 3).to(dtype=torch.bfloat16, memory_format=torch.contiguous_format).transpose(2, 3)
    assert torch.equal(native, raw) and packed.untyped_storage().nbytes() == 2
    assert packed.dtype == torch.bfloat16
    expected = torch.autograd.grad(native, (basis, states), incoming)
    gradients = torch.autograd.grad(packed, (basis, states), rounded, retain_graph=True)
    assert all(a.dtype == torch.float32 and torch.equal(a, b) for a, b in zip(expected, gradients, strict=True))
    with pytest.raises(RuntimeError, match="exclusive scan norm consumer"):
        torch.autograd.grad((raw, packed), (basis, states), (incoming, rounded))


def test_unused_mamba_bf16_edge_preserves_raw_gradient_sum(off_projection_inputs):
    basis, states = off_projection_inputs
    native = mamba_state_projections._MambaOffProjection.apply(basis, states, None)
    raw, _ = mamba_state_projections._MambaOffProjectionWithBF16Adjoint.apply(basis, states, None)
    incoming = torch.linspace(0.123, 0.839, native.numel()).reshape_as(native)
    expected = torch.autograd.grad((native, native), (basis, states), (incoming, -incoming * 0.5))
    actual = torch.autograd.grad((raw, raw), (basis, states), (incoming, -incoming * 0.5))
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))


def test_scan_norm_warms_both_off_adjoint_dtypes_and_trainable_parameters(monkeypatch):
    backward_modes, scale_modes = [], []
    monkeypatch.setattr(mamba_scan_norm, "_warmed_scan_norm", set())

    def launch(inputs, output, rms, upstream, d_gate, d_weight, d_off, d_decay, eps, *, backward, need_weight):
        if backward:
            output.fill_(1)
            d_gate.fill_(1)
            d_off.fill_(1)
            d_decay.fill_(1)
            if need_weight:
                d_weight.fill_(1)
            assert d_off.transpose(2, 3).is_contiguous()
            backward_modes.append((inputs[4].dtype, d_off.dtype, need_weight))
        else:
            output.fill_(1)
            rms.fill_(1)

    class ScaleKernel:
        def __getitem__(self, _grid):
            def apply(_grad, _hidden, partials, *_args, **_kwargs):
                partials.fill_(1)
                scale_modes.append(partials.dtype)

            return apply

    monkeypatch.setattr(mamba_scan_norm, "_launch", launch)
    monkeypatch.setattr(mamba_scan_norm, "_direct_d_scale", ScaleKernel())
    try:
        for scale_dtype in (torch.float32, torch.bfloat16):
            for bf16_off_adjoint in (False, True):
                mamba_scan_norm.warm_mamba_scan_gated_norm(
                    torch.device("cpu"), scale_dtype, bf16_off_adjoint=bf16_off_adjoint
                )
    finally:
        mamba_scan_norm.warm_mamba_scan_gated_norm.cache_clear()
    assert len(mamba_scan_norm._warmed_scan_norm) == 4
    assert len(backward_modes) == 16 and len(set(backward_modes)) == 8
    assert scale_modes == [torch.float32] * 8


def test_resident_checkpoint_carry_shapes():
    for shape in ((2, 16384), (1, 32768)):
        assert shape in mamba_scan_norm.LIGHTNING_CHECKPOINT_SHAPES
        assert mamba_scan_norm.LIGHTNING_SCAN_NORM_SHAPES.count(shape) == 1
    assert (1, 8192) not in mamba_scan_norm.LIGHTNING_CHECKPOINT_SHAPES


@pytest.mark.parametrize(("batch", "length"), mamba_scan_norm.LIGHTNING_CHECKPOINT_SHAPES)
def test_no_history_requires_a_cold_packed_projection(monkeypatch, batch, length):
    monkeypatch.setattr(mamba_state_projections, "_require_fp32_operands", lambda *_: None)
    chunks = length // 128
    basis = torch.empty(batch, chunks, 128, 8, 128, device="meta")
    packed = torch.empty(batch * chunks * 8, 128, 512, dtype=torch.bfloat16, device="meta")
    project = mamba_state_projections.mamba_off_projection
    with torch.enable_grad(), pytest.raises(ValueError, match="cold Lightning"):
        project(basis, None, packed_carried_states=packed)
    with torch.no_grad():
        with pytest.raises(ValueError, match="cold Lightning"):
            project(basis, None)
        with pytest.raises(ValueError, match="cold Lightning"):
            project(basis, None, packed_carried_states=packed, bf16_adjoint=True)
        with pytest.raises(ValueError, match="GEMM layout"):
            project(basis, None, packed_carried_states=packed[:-1])
        monkeypatch.setattr(mamba_state_projections, "bmm_fp32", lambda a, b: torch.bmm(a.float(), b.float()))
        raw = project(basis, None, packed_carried_states=packed)
        assert raw.shape == (batch, chunks, 128, 8, 8, 64)
        assert raw.transpose(2, 3).is_contiguous()


def test_shared_mamba_basis_keeps_both_gradients_in_fp32_until_they_merge():
    conv = torch.randn(1, 1, 128, 48, 128, dtype=torch.bfloat16, requires_grad=True)
    basis = conv[:, :, :, 32:40]
    edge, packed = mamba_state_projections.share_mamba_basis(basis)
    assert edge.dtype == torch.float32 and edge.untyped_storage().nbytes() == 4
    assert not packed.requires_grad and packed.is_contiguous()
    assert torch.equal(packed.transpose(2, 3), basis)
    assert mamba_state_projections._state_operand(edge, packed).data_ptr() == packed.data_ptr()
    first = torch.full_like(edge, 1.00390625)
    second = torch.full_like(edge, -1.0)
    (grad,) = torch.autograd.grad((edge, edge), (basis,), (first, second))
    assert torch.equal(grad, (first + second).bfloat16())
    assert (grad != first.bfloat16() + second.bfloat16()).all()
    with pytest.raises(ValueError, match="Missing shared"):
        mamba_state_projections._state_operand(edge, None)
    with pytest.raises(ValueError, match="Mismatched shared"):
        mamba_state_projections._state_operand(edge, packed[:, :, :-1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
