"""Fuse the pinned Lightning ReLU-squared activation and native BF16 dropout."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from halo.kernels.native_philox import load_native_philox_reservation, reserve_native_philox
from halo.kernels.routed_gather_dropout import KEPT_PROBABILITY, SCALE, _dropout_values, _native_threads, _signed_word

logger = logging.getLogger(__name__)

_SHAPE = (49152, 1856)
_ELEMENTS = _SHAPE[0] * _SHAPE[1]
_GROUPS_PER_CTA = 256


@triton.jit(
    do_not_specialize=("seed0", "seed1", "offset0", "offset1"),
    do_not_specialize_on_alignment=("seed0", "seed1", "offset0", "offset1"),
)
def _relu2_dropout(
    source,
    activated,
    dropped,
    mask,
    seed0,
    seed1,
    offset0,
    offset1,
    elements: tl.constexpr,
    native_threads: tl.constexpr,
    groups: tl.constexpr,
    keep_prob: tl.constexpr,
    scale: tl.constexpr,
    STORE_ACTIVATED: tl.constexpr,
):
    group = tl.program_id(0) * groups + tl.arange(0, groups)
    element = 8 * group[:, None] + tl.arange(0, 8)[None, :]
    active = element < elements
    preactivation = tl.load(source + element, active, 0.0).to(tl.float32)
    relu = tl.where(preactivation <= 0.0, 0.0, preactivation)
    value = (relu * relu).to(tl.bfloat16)
    seed = (seed1.to(tl.uint32).to(tl.uint64) << 32) | seed0.to(tl.uint32).to(tl.uint64)
    offset = (offset1.to(tl.uint32).to(tl.uint64) << 32) | offset0.to(tl.uint32).to(tl.uint64)
    words = _dropout_values(seed, group, native_threads, offset, groups)
    uniform = tl.fma(words.to(tl.float32), 2.3283064365386963e-10, 1.1641532182693481e-10)
    keep = uniform < keep_prob
    result = value.to(tl.float32) * keep.to(tl.float32) * scale
    if STORE_ACTIVATED:
        tl.store(activated + element, value, active)
    tl.store(dropped + element, result.to(tl.bfloat16), active)
    tl.store(mask + element, keep, active)


class RoutedDownDropout:
    """Warm both native Philox output contracts for an 8K pinned arena."""

    def __init__(self, device: torch.device):
        self.device = device
        self.native_threads = _native_threads(device)
        self.advance = triton.cdiv(_ELEMENTS, 4 * self.native_threads) * 4
        self.reserve = load_native_philox_reservation()
        self.reported_roles: set[bool] = set()
        with torch.cuda.device(device):
            source = torch.zeros((_GROUPS_PER_CTA * 8,), device=device, dtype=torch.bfloat16)
            activated, dropped = torch.empty_like(source), torch.empty_like(source)
            mask = torch.empty_like(source, dtype=torch.bool)
            for store in (True, False):
                self.launch(source, activated if store else dropped, dropped, mask, 17, 4, store=store, blocks=1)
        logger.info("Nemotron warmed native Philox for both pinned routed-down activation contracts.")

    def launch(self, source, activated, dropped, mask, seed, offset, *, store, blocks):
        packet = offset // 4
        _relu2_dropout[(blocks,)](
            source,
            activated,
            dropped,
            mask,
            _signed_word(seed),
            _signed_word(seed >> 32),
            _signed_word(packet),
            _signed_word(packet >> 32),
            _ELEMENTS,
            self.native_threads,
            _GROUPS_PER_CTA,
            KEPT_PROBABILITY,
            SCALE,
            STORE_ACTIVATED=store,
            enable_fp_fusion=False,
        )

    def __call__(self, source, *, replay):
        if (
            source.device != self.device
            or source.shape != _SHAPE
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
            or source.data_ptr() % 16
            or torch.is_autocast_enabled("cuda")
            or torch.cuda.is_current_stream_capturing()
        ):
            raise ValueError("Pinned routed-down dropout expects aligned BF16 eager execution with autocast disabled.")
        dropped, mask = torch.empty_like(source), torch.empty_like(source, dtype=torch.bool)
        activated = None if replay else torch.empty_like(source)
        seed, offset = reserve_native_philox(self.reserve, self.device.index, self.advance)
        self.launch(
            source,
            dropped if replay else activated,
            dropped,
            mask,
            seed,
            offset,
            store=not replay,
            blocks=triton.cdiv(_ELEMENTS, _GROUPS_PER_CTA * 8),
        )
        if replay not in self.reported_roles:
            logger.info(
                "Nemotron fused ReLU-squared and native dropout on its first pinned %s.",
                "replay" if replay else "forward",
            )
            self.reported_roles.add(replay)
        return activated, dropped, mask
