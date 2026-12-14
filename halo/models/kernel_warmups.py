"""The load-time kernel warm-ups a family's patches register, run once by the post-load finalization so no kernel
compiles mid-run."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch
from torch import nn

KernelWarmup = Callable[[nn.Module], None]

_warmups: list[KernelWarmup] = []


def register_kernel_warmup(warmup: KernelWarmup) -> None:
    """Idempotent. ``warmup(model)`` is rank-local, takes no collective and compiles only what ``model``'s own
    modules run."""
    if warmup not in _warmups:
        _warmups.append(warmup)


def warm_registered_kernels(model: nn.Module) -> None:
    """Runs every registered warm-up with autograd on and inference mode off: a warm-up compiles the backward by
    running it, which a model loaded under ``no_grad`` or ``inference_mode`` would otherwise forbid."""
    with torch.inference_mode(False), torch.enable_grad():
        for warmup in _warmups:
            warmup(model)


_load_warmups: list[Callable] = []


def register_load_warmup(plan: Callable) -> None:
    """A plan returns independent, deterministic, weight-free jobs for an eligible configuration."""
    if plan not in _load_warmups:
        _load_warmups.append(plan)


@contextmanager
def warm_during_load(config, dtype, *, enabled: bool):
    """Join every compile before post-load finalization inspects the actual modules."""
    jobs = [job for plan in _load_warmups for job in plan(config, dtype)] if enabled else []
    if not jobs:
        yield
        return
    stream = torch.cuda.current_stream()

    def run(job):
        with (
            torch.cuda.device(stream.device),
            torch.cuda.stream(stream),
            torch.inference_mode(False),
            torch.enable_grad(),
        ):
            job()

    with ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="halo-warm") as pool:
        pending = [pool.submit(run, job) for job in jobs]
        yield
        for future in pending:
            future.result()
