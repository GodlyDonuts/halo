"""Pass encoded rows to the adjacent frozen contraction inside one Lightning expert."""

import logging
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import cache

import torch

from halo.env import env_non_negative_int
from halo.kernels.lowp.frozen_lightning import QAT_RELU2_GATE

JOINED_ROWS = env_non_negative_int("HALO_NEMOTRON_QAT_JOINED_ROWS", 0)
if JOINED_ROWS > 3 or (JOINED_ROWS and not QAT_RELU2_GATE):
    raise ValueError("Joined expert rows require the native Lightning QAT gate and a two-bit mode.")

_current = ContextVar("lightning_encoded_rows", default=None)


@cache
def _record(dx, rows):
    logging.getLogger(__name__).info(
        "Lightning reused %d joined expert rows for %s.", rows, "W1 backward" if dx else "W2 forward"
    )


class RowExchange:
    """One pair of producer and consumer, with independent lifetime per checkpoint."""

    def __init__(self, dx):
        self.dx = dx
        self.pending = None
        self.closed = False

    def publish(self, x, codes, scales):
        if (
            self.closed
            or self.pending is not None
            or x.ndim != 2
            or x.size(1) != 1856
            or x.dtype != torch.bfloat16
            or codes.dtype != torch.float8_e4m3fn
            or codes.shape != x.shape
            or scales.dtype != torch.float32
            or scales.shape != (x.size(0),)
            or any(t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16 for t in (x, codes, scales))
        ):
            raise RuntimeError("Unexpected Lightning row producer or storage.")
        self.pending = (x.detach(), x._version, codes, scales, codes._version, scales._version)

    def take(self, x):
        if self.closed or self.pending is None:
            raise RuntimeError("Missing or repeated Lightning row consumption.")
        value, version, codes, scales, cv, sv = self.pending
        if (
            x.data_ptr() != value.data_ptr()
            or x.dtype != value.dtype
            or x.shape != value.shape
            or x.stride() != value.stride()
            or x.device != value.device
            or value._version != version
            or x._version != version
            or codes._version != cv
            or scales._version != sv
        ):
            raise RuntimeError("The Lightning projection changed before its joined cast was read.")
        self.pending, self.closed = None, True
        if x.size(0) > 384:
            _record(self.dx, x.size(0))
        return codes, scales

    @contextmanager
    def bind(self):
        if _current.get() is not None or self.closed:
            raise RuntimeError("Invalid nested Lightning row exchange.")
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)


def current_rows(dx):
    exchange = _current.get()
    if exchange is None or exchange.dx != dx:
        raise RuntimeError("Incorrect Lightning expert row phase.")
    return exchange


@contextmanager
def expert_rows(replay):
    if JOINED_ROWS & (2 if replay else 1):
        exchange = RowExchange(replay)
        with exchange.bind():
            yield
        if not replay and not exchange.closed:
            raise RuntimeError("Missing W2 consumer for joined Lightning rows.")
    else:
        yield


def backward_rows(ctx, producer):
    if not JOINED_ROWS & 2:
        return nullcontext()
    exchange = ctx.joined_rows
    if producer != (exchange.pending is None):
        raise RuntimeError("W2 and W1 adjoints executed out of order.")
    return exchange.bind()
