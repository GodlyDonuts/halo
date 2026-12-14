"""Native Lightning QAT for a bias-free frozen language head on one Hopper."""

import logging

import torch
import triton
import triton.language as tl

from halo.env import env_flag, env_non_negative_int
from halo.kernels.lowp.mamba_fp8 import encode

logger = logging.getLogger(__name__)
MODE = env_non_negative_int("HALO_NEMOTRON_QAT_HEAD", 0)
_VOCAB = 131072
_WIDTH = 2688
_CHUNK = 1024
_TILE = 8192


@triton.jit
def _transpose_weight(weight, scales, transposed, block_m: tl.constexpr, block_n: tl.constexpr):
    i = tl.program_id(0) * block_m + tl.arange(0, block_m)
    j = tl.program_id(1) * block_n + tl.arange(0, block_n)
    x = tl.load(weight + i[:, None] * 2688 + j[None, :]).to(tl.float32)
    step = tl.load(scales + j)
    tl.store(
        transposed + j[None, :] * 131072 + i[:, None],
        (x / step[None, :]).to(tl.float8e4nv, fp_downcast_rounding="rtne"),
    )


@triton.jit
def _stats(logits, maxima, sums, positions, tile: tl.constexpr):
    pid = tl.program_id(0)
    block = pid % (131072 // tile)
    scores = tl.load(logits + pid * tile + tl.arange(0, tile)).to(tl.float32)
    peak, index = tl.max(scores, axis=0, return_indices=True)
    tl.store(maxima + pid, peak)
    tl.store(sums + pid, tl.sum(tl.exp(scores - peak), axis=0))
    tl.store(positions + pid, block * tile + index)


@triton.jit
def _normalize(
    logits, labels, maxima, sums, positions, stats, factors, loss, accuracy, blocks: tl.constexpr, split: tl.constexpr
):
    # Parallel partial sums keep enough independent blocks to saturate Hopper at 1K.
    row = tl.program_id(0)
    idx = row * blocks + tl.arange(0, blocks)
    peak = tl.load(maxima + idx)
    local = tl.load(sums + idx)
    high, which = tl.max(peak, axis=0, return_indices=True)
    norm = tl.sum(tl.exp(peak - high) * local, axis=0)
    chosen = tl.load(positions + row * blocks + which)
    y = tl.load(labels + row)
    valid = y != -100
    tl.device_assert((~valid) | ((y >= 0) & (y < 131072)), "Invalid Lightning target")
    target = tl.load(logits + row * 131072 + tl.where(valid, y, 0)).to(tl.float32)
    ce = (high - target) + tl.log(norm)
    tl.store(loss + row, tl.where(valid, ce, 0.0))
    tl.store(accuracy + row, (valid & (chosen == y)).to(tl.float32))
    tl.store(stats + 2 * row, high)
    tl.store(stats + 2 * row + 1, tl.where(valid, 1.0 / norm, 0.0))
    # For softmax minus a one-hot row the largest magnitude is 1-p(target).
    amplitude = tl.maximum(1.0 - tl.exp(target - high) / norm, 1.1920928955078125e-7)
    if split:
        # Every remaining entry is bounded both by the maximum probability and
        # by the total mass off the target. Tighten the scale for diffuse rows.
        amplitude = tl.minimum(amplitude, 1.0 / norm)
    tl.store(factors + row, tl.where(valid, amplitude * (1.0 / 448.0), 1.0))


@triton.jit
def _gradient(logits, labels, stats, factors, grad, tile: tl.constexpr, split: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * tile
    index = start + tl.arange(0, tile)
    row = pid // (131072 // tile)
    y = tl.load(labels + row)
    high = tl.load(stats + 2 * row)
    inv = tl.load(stats + 2 * row + 1)
    scale = tl.load(factors + row)
    scores = tl.load(logits + index).to(tl.float32)
    hit = (index % 131072) == y
    if split:
        # Clip only roundoff in the bound when the label probability is near one.
        g = tl.where(hit, 0.0, tl.minimum(tl.exp(scores - high) * inv, 448.0 * scale))
    else:
        g = tl.exp(scores - high) * inv - hit.to(tl.float32)
    tl.store(grad + index, (g * (1.0 / scale)).to(tl.float8e4nv, fp_downcast_rounding="rtne"))


@triton.jit
def _label_adjoint(dx, labels, stats, score, weight, block: tl.constexpr):
    row = tl.program_id(0)
    y = tl.load(labels + row)
    valid = y != -100
    target = tl.where(valid, y, 0)
    label = tl.load(score + row * 131072 + target).to(tl.float32)
    high = tl.load(stats + 2 * row)
    inv = tl.load(stats + 2 * row + 1)
    residual = tl.where(valid, tl.exp(label - high) * inv - 1.0, 0.0)
    col = tl.arange(0, block)
    out = dx + row * 2688 + col
    original = tl.load(out, col < 2688, 0).to(tl.float32)
    w = tl.load(weight + target * 2688 + col, col < 2688, 0).to(tl.float32)
    tl.store(out, original + w * residual, col < 2688)


def _product(rows, scales, bank, factors):
    return torch._scaled_mm(
        rows, bank.t(), scale_a=scales, scale_b=factors, out_dtype=torch.bfloat16, use_fast_accum=True
    )


def _workspace(device):
    def buf(width, dtype=torch.float32):
        return torch.empty((_CHUNK, width), dtype=dtype, device=device)

    blocks = _VOCAB // _TILE
    return buf(blocks), buf(blocks), buf(blocks, torch.int32), buf(2), buf(1), buf(_VOCAB, torch.float8_e4m3fn)


def _block(x, targets, weight, plan, work, loss, correct):
    m = x.size(0)
    if plan.logit_bank is None:
        score = torch.mm(x, weight.t())
    else:
        values, scales = encode(x, True)
        score = _product(values, scales, *plan.logit_bank)
    maxima, sums, positions, stats, factors, grad = work
    n = _VOCAB // _TILE
    _stats[(m * n,)](score, maxima, sums, positions, _TILE, num_warps=8)
    _normalize[(m,)](
        score, targets, maxima, sums, positions, stats, factors, loss, correct, n, plan.split, num_warps=1
    )
    _gradient[(m * n,)](score, targets, stats, factors, grad, _TILE, plan.split, num_warps=8)
    dx = _product(grad[:m], factors[:m], *plan.reverse)
    if plan.split:
        _label_adjoint[(m,)](dx, targets, stats, score, weight, 4096, num_warps=4)
    return dx


class _FrozenScore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, targets, weight, plan):
        plan.check(weight)
        rows = x.size(0)
        if (
            x.shape != (rows, _WIDTH)
            or not rows
            or rows % 128
            or x.dtype != torch.bfloat16
            or targets.dtype != torch.int64
            or targets.shape != (rows,)
            or x.device != targets.device
            or x.device != weight.device
            or not targets.is_contiguous()
            or not x.is_contiguous()
        ):
            raise ValueError("Expected dense Lightning hidden rows and aligned int64 labels.")
        dx = torch.empty_like(x)
        losses = x.new_empty(rows, dtype=torch.float32)
        correct = torch.empty_like(losses)
        work = _workspace(x.device)
        for first in range(0, rows, _CHUNK):
            block = slice(first, first + _CHUNK)
            dx[block].copy_(_block(x[block], targets[block], weight, plan, work, losses[block], correct[block]))
        ctx.save_for_backward(dx)
        count = targets.ne(-100).sum()
        accuracy = correct.sum() / count
        ctx.mark_non_differentiable(count, accuracy)
        return losses.sum(), accuracy, count

    @staticmethod
    def backward(ctx, gradient, _accuracy, _count):
        (dx,) = ctx.saved_tensors
        return dx.mul(gradient), None, None, None


class _Head:
    def __init__(self, weight, mode):
        if (
            mode not in (1, 2, 3, 4)
            or weight.shape != (_VOCAB, _WIDTH)
            or weight.dtype != torch.bfloat16
            or weight.requires_grad
            or not weight.is_contiguous()
            or not weight.is_cuda
            or torch.cuda.get_device_capability(weight.device) != (9, 0)
        ):
            raise ValueError("Expected a new frozen BF16 Lightning head on Hopper.")
        self.version = weight._version
        self.ptr = weight.data_ptr()
        self.logit_bank = None
        self.split = mode >= 3
        if mode in (2, 4):
            codes, scales = encode(weight, True)
            self.logit_bank = codes, scales.t()
        distance = weight.abs().amax(dim=0).float().clamp_min_(1e-30).mul_(1 / 448.0)
        bank = torch.empty((_WIDTH, _VOCAB), dtype=torch.float8_e4m3fn, device=weight.device)
        _transpose_weight[(_VOCAB // 64, _WIDTH // 64)](weight, distance, bank, 64, 64, num_warps=4)
        self.reverse = bank, distance.view(1, -1)
        self.used = False
        # Both short and full chunks have an aligned row count and identical kernel keys.
        hidden = weight.new_zeros((_CHUNK, _WIDTH))
        labels = weight.new_zeros((_CHUNK,), dtype=torch.long)
        loss = weight.new_empty((_CHUNK,), dtype=torch.float32)
        work = _workspace(weight.device)
        for rows in range(128, _CHUNK + 1, 128):
            _block(hidden[:rows], labels[:rows], weight, self, work, loss[:rows], torch.empty_like(loss[:rows]))

    def check(self, weight):
        if (
            weight._version != self.version
            or weight.data_ptr() != self.ptr
            or weight.requires_grad
            or not weight.is_contiguous()
            or weight.shape != (_VOCAB, _WIDTH)
        ):
            raise RuntimeError("A frozen Lightning output weight changed after native QAT setup.")
        if not self.used:
            logger.info(
                "Lightning used the frozen vocabulary QAT gradient with E4M3 forward=%s.", self.logit_bank is not None
            )
            self.used = True


def prepare_head(model):
    if not MODE:
        return
    head = model.get_output_embeddings()
    if (
        not env_flag("HALO_NEMOTRON_QAT_FP8")
        or not env_flag("HALO_NEMOTRON_FROZEN_HEAD_CHUNKS")
        or getattr(model.config, "model_type", None) != "nemotron_h"
        or not isinstance(head, torch.nn.Linear)
        or head.bias is not None
        or hasattr(head, "_lightning_score")
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("Vocabulary QAT requires single-GPU Lightning SFT with a dense bias-free frozen head.")
    head._lightning_score = _Head(head.weight, MODE)


def score_head(head, hidden, labels, shifted, options):
    if (
        not hasattr(head, "_lightning_score")
        or not torch.is_grad_enabled()
        or not hidden.requires_grad
        or options.get("ignore_index", -100) != -100
        or not options.get("return_token_accuracy")
        or any(
            options.get(k)
            for k in (
                "return_predicted_tokens",
                "return_z_loss",
                "use_token_scaling",
                "final_logit_softcapping",
                "label_smoothing",
                "lse_square_scale",
            )
        )
        or options.get("reduction", "mean") == "none"
        or options.get("ce_weight") is not None
    ):
        raise ValueError("Expected unweighted native Lightning SFT loss with token accuracy.")
    if shifted is None:
        if labels is None or labels.shape != hidden.shape[:-1]:
            raise ValueError("The frozen Lightning loss requires aligned causal labels.")
        shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    x = hidden.reshape(-1, _WIDTH).contiguous()
    y = shifted.reshape(-1).contiguous()
    total, accuracy, count = _FrozenScore.apply(x, y, head.weight, head._lightning_score)
    norm = options.get("num_items_in_batch")
    return total / (count if norm is None else norm), accuracy
