"""Native E4M3 projections for frozen Lightning Mamba and shared expert layers on Hopper."""

import logging
from weakref import WeakValueDictionary

import torch
import triton
import triton.language as tl

from halo.env import env_flag, env_non_negative_int


@triton.jit
def _quantize_rows(x, codes, scales, projected, activated: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, block)
    offset = i * width + j
    row = tl.load(x + offset, j < width, 0).to(tl.float32)
    if activated:
        # Match the two BF16 boundaries of ReLU squared and its input gradient.
        if projected is None:
            positive = tl.where(row <= 0, 0.0, row)
            row = (positive * positive).to(tl.bfloat16).to(tl.float32)
        else:
            u = tl.load(projected + offset, j < width, 0).to(tl.float32)
            slope = (u * 2.0).to(tl.bfloat16).to(tl.float32)
            row = tl.where(u <= 0, 0.0, slope * row).to(tl.bfloat16).to(tl.float32)
    peak = tl.max(tl.abs(row), axis=0)
    scale = tl.where(peak == 0.0, 1.0, tl.maximum(peak * (1.0 / 448.0), 1.1754943508222875e-38))
    # Hopper converts to E4M3 with saturation and nearest-even rounding.
    encoded = (row * (1.0 / scale)).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(codes + offset, encoded, j < width)
    tl.store(scales + i, scale)


@triton.jit
def _absmax_tiles(x, maxima, block: tl.constexpr):
    i = tl.program_id(0)
    row = tl.load(x + i * block + tl.arange(0, block))
    tl.store(maxima + i, tl.max(tl.abs(row).to(tl.float32), axis=0))


@triton.jit(do_not_specialize=("count",), do_not_specialize_on_alignment=("count",))
def _absmax_final(maxima, scale, count, block: tl.constexpr):
    i = tl.arange(0, block)
    peak = tl.max(tl.load(maxima + i, i < count, 0.0), axis=0)
    tl.store(
        scale,
        tl.where(peak == 0.0, 1.0, tl.maximum(peak * (1.0 / 448.0), 1.1754943508222875e-38)),
    )


@triton.jit
def _encode_tiles(x, codes, scale, block: tl.constexpr):
    pos = tl.program_id(0) * block + tl.arange(0, block)
    row = tl.load(x + pos).to(tl.float32)
    encoded = (row * (1.0 / tl.load(scale))).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(codes + pos, encoded)


def encode(x, rowwise, *, activated=False, projected=None):
    m, k = x.shape
    codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    if rowwise:
        scales = torch.empty((m, 1), device=x.device, dtype=torch.float32)
        _quantize_rows[(m,)](
            x,
            codes,
            scales,
            projected,
            activated,
            k,
            triton.next_power_of_2(k),
            num_warps=8 if k > 4096 else 4,
        )
    else:
        block = 8192
        count = x.numel() // block
        if x.numel() % block or count > 65536:
            raise ValueError("Incomplete Mamba E4M3 reduction tile.")
        scales = torch.empty((1,), device=x.device, dtype=torch.float32)
        maxima = scales.new_empty((count,))
        _absmax_tiles[(count,)](x, maxima, block, num_warps=4)
        _absmax_final[(1,)](maxima, scales, count, 65536, num_warps=32)
        _encode_tiles[(count * 2,)](x, codes, scales, block // 2, num_warps=4)
    return codes, scales


def contraction(x, codes, scale, rowwise, fast, *, activated=False, projected=None):
    values, steps = encode(x, rowwise, activated=activated, projected=projected)
    return torch._scaled_mm(
        values,
        codes.t(),
        scale_a=steps,
        scale_b=scale,
        out_dtype=torch.bfloat16,
        use_fast_accum=fast,
    )


# Bits 0 and 1 select input and output respectively. Keep the same frozen
# E4M3 matrix for the projection and its transposed input adjoint.
FP8_MAMBA = env_non_negative_int("HALO_NEMOTRON_FP8_MAMBA", 0)
DENSE_STORAGE = env_flag("HALO_NEMOTRON_QAT_DENSE_STORAGE")
if DENSE_STORAGE and (FP8_MAMBA != 3 or not env_flag("HALO_NEMOTRON_QAT_FP8")):
    raise ValueError("E4M3-only dense storage requires the native Mamba and shared expert QAT products.")
DENSE_DTYPE = torch.float8_e4m3fn if DENSE_STORAGE else torch.bfloat16
_ROLES = {(10304, 2688): 1, (2688, 4096): 2}
ATTENTION_QO = env_flag("HALO_NEMOTRON_QAT_ATTENTION_QO")
if ATTENTION_QO and not (DENSE_STORAGE and env_flag("HALO_NEMOTRON_QAT_ATTENTION_MASK")):
    raise ValueError("Lightning Q/O products require E4M3 dense storage and packed attention adjoints.")
_QO = ((4096, 2688), (2688, 4096))
_owners = WeakValueDictionary()
logger = logging.getLogger(__name__)


def enabled_attention_product(shape):
    """Key and value projections use much narrower BF16 contractions."""
    return ATTENTION_QO and tuple(shape) in _QO


def enabled_mamba_product(shape):
    return bool(_ROLES.get(tuple(shape), 0) & FP8_MAMBA)


class _FrozenProduct:
    def __init__(self, weight, rows, label):
        self.label = label
        self.rows = rows
        self.version = weight._version
        self.pointer = weight.data_ptr()
        self.shape = tuple(weight.shape)
        self.device = weight.device
        self.forward_seen = self.adjoint_seen = False
        self.normal, scale = encode(weight, False)
        self.adjoint = self.normal.view(torch.uint8).t().contiguous().view(torch.float8_e4m3fn)
        self.scales = tuple(scale.expand(1, n).contiguous() for n in weight.shape)

    def promote(self, linear):
        """Own the exact codes already used by both QAT products as the frozen parameter."""
        weight = linear.weight
        if (
            weight.requires_grad
            or weight.dtype != torch.bfloat16
            or weight.data_ptr() != self.pointer
            or weight._version != self.version
            or self.normal.shape != weight.shape
            or self.normal.dtype != torch.float8_e4m3fn
            or self.normal.device != weight.device
            or self.normal.data_ptr() in _owners
            or self.forward_seen
            or self.adjoint_seen
        ):
            raise RuntimeError("Only the original unmodified frozen projection can release its BF16 storage.")
        linear.weight = torch.nn.Parameter(self.normal, requires_grad=False)
        self.normal = linear.weight
        self.pointer = linear.weight.data_ptr()
        self.version = linear.weight._version

    def apply(self, x, weight, dx, *, projected=None):
        if (
            x.ndim != 2
            or x.shape != (self.rows, self.shape[int(not dx)])
            or x.dtype != torch.bfloat16
            or weight.shape != self.shape
            or weight.requires_grad
            or weight.dtype != DENSE_DTYPE
            or weight._version != self.version
            or weight.data_ptr() != self.pointer
            or x.device != self.device
            or weight.device != self.device
            or not weight.is_contiguous()
            or torch.is_autocast_enabled("cuda")
            or torch.is_inference_mode_enabled()
        ):
            raise RuntimeError("Unrecognized or modified frozen Mamba projection.")
        codes = self.adjoint if dx else self.normal
        activation = self.label == "shared" and codes.size(1) == 3712
        if (projected is not None) != (activation and dx):
            raise RuntimeError("Expected the frozen shared preactivation only for its up-projection gradient.")
        result = contraction(
            x.contiguous(), codes, self.scales[int(dx)], True, True, activated=activation, projected=projected
        )
        if not (self.adjoint_seen if dx else self.forward_seen):
            if dx:
                self.adjoint_seen = True
            else:
                self.forward_seen = True
            logger.info(
                "Lightning %s E4M3 %s rows=%d k=%d n=%d on %s.",
                self.label,
                "dx" if dx else "fwd",
                self.rows,
                codes.shape[1],
                codes.shape[0],
                self.device,
            )
        return result


@torch.no_grad()
def _prepare_product(linear, rows, label, *, warm):
    """Prime the two physical contractions before the first training step."""
    weight = linear.weight
    if (
        type(linear) is not torch.nn.Linear
        or linear.bias is not None
        or "forward" in vars(linear)
        or weight.device.type != "cuda"
        or torch.cuda.get_device_capability(weight.device) != (9, 0)
        or weight.requires_grad
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.data_ptr() in _owners
        or rows not in (1024, 2048, 4096, 8192, 16384, 17408, 18432, 32768)
    ):
        raise ValueError("Expected a unique frozen Hopper Lightning projection.")
    product = _FrozenProduct(weight, rows, label)
    if warm:
        for dx, bank in enumerate((product.normal, product.adjoint)):
            x = weight.new_zeros((rows, bank.size(1)))
            activation = label == "shared" and bank.size(1) == 3712
            contraction(
                x,
                bank,
                product.scales[dx],
                True,
                True,
                activated=activation,
                projected=x if activation and dx else None,
            )
            del x

    if DENSE_STORAGE:
        product.promote(linear)
    _owners[linear.weight.data_ptr()] = product
    return product


class _SharedProducts(torch.autograd.Function):
    """Two frozen FP8 products. Only the first preactivation is needed during backward."""

    @staticmethod
    def forward(ctx, x, up, down, pair, replay, raw):
        flat = x.view(-1, x.size(-1))
        if raw is None:
            raw = pair[0].apply(flat, up, False)
        elif (
            not replay
            or raw.shape != (flat.size(0), up.size(0))
            or raw.dtype != torch.bfloat16
            or raw.device != x.device
            or not raw.is_contiguous()
            or raw.requires_grad
        ):
            raise RuntimeError("Invalid retained shared expert projection.")
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(raw)
        ctx.save_for_backward(raw, up, down)
        ctx.pair = pair
        # An existing _ResidualEdge consumes only this cotangent in a replay.
        out = x if replay else pair[1].apply(raw, down, False).view_as(x)
        return out, raw

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, _):
        raw, up, down = ctx.saved_tensors
        dact = ctx.pair[1].apply(dy.reshape(-1, dy.size(-1)), down, True)
        dx = ctx.pair[0].apply(dact, up, True, projected=raw)
        return dx.view_as(dy), None, None, None, None, None


def shared_products(x, shared, pair, *, replay=False, raw=None):
    if (
        not shared.training
        or not shared.up_proj.training
        or not shared.down_proj.training
        or shared.up_proj.bias is not None
        or shared.down_proj.bias is not None
        or torch.compiler.is_compiling()
        or x.ndim not in (2, 3)
        or x.shape[-1] != 2688
        or x.numel() != pair[0].rows * 2688
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or (replay and (not torch.is_grad_enabled() or not x.requires_grad))
    ):
        raise RuntimeError("Expected a contiguous Lightning shared-expert training input.")
    return _SharedProducts.apply(x, shared.up_proj.weight, shared.down_proj.weight, pair, replay, raw)


def prepare_shared_products(shared, rows, *, warm):
    if FP8_MAMBA != 3 or shared.up_proj.weight.shape != (3712, 2688) or shared.down_proj.weight.shape != (2688, 3712):
        raise RuntimeError("Expected Lightning shared expert with both frozen projections.")
    return tuple(_prepare_product(m, rows, "shared", warm=warm) for m in (shared.up_proj, shared.down_proj))


def install_frozen_product(linear, rows, *, warm, attention=False):
    enabled = enabled_attention_product if attention else enabled_mamba_product
    if not enabled(linear.weight.shape):
        raise ValueError("Frozen Lightning product was not selected.")
    product = _prepare_product(linear, rows, "attention" if attention else "Mamba", warm=warm)
    weight = linear.weight

    def project(input):
        if (
            not linear.training
            or linear.weight is not weight
            or linear.bias is not None
            or input.ndim != 3
            or not input.is_contiguous()
            or torch.compiler.is_compiling()
        ):
            raise RuntimeError("Expected an unmodified training-only Mamba projection.")
        # MambaLoraInputAdjoint owns the only gradient edge for this frozen
        # projection. PEFT still executes its full BF16 adapter.
        return product.apply(input.detach().flatten(0, 1), weight, False).view(*input.shape[:-1], weight.size(0))

    linear.forward = project


def mamba_input_gradient(dy, weight, *, attention=False):
    """Use the original operator outside the explicitly selected frozen products."""
    enabled = enabled_attention_product if attention else enabled_mamba_product
    if not enabled(weight.shape):
        return torch.mm(dy, weight)
    product = _owners.get(weight.data_ptr())
    if product is None or not product.forward_seen or product.label != ("attention" if attention else "Mamba"):
        raise RuntimeError("Lost frozen Lightning bank or forward coverage.")
    return product.apply(dy, weight, True)
