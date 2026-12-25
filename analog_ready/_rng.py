"""Seeded, isolated RNG helpers that keep the CPU path fast.

`torch.manual_seed` also seeds CUDA, XPU and MTIA. When those back ends are not initialized (the
normal case for this CPU-first tool), each call queues a lazy seed call and records a full Python
stack trace for it. In the analyze path that happens thousands of times and took most of the run
time. These helpers give the same CPU random streams as `torch.random.fork_rng()` +
`torch.manual_seed(seed)`, bit for bit, without that cost. When an accelerator is already
initialized they fall back to the stock torch calls, so GPU behaviour does not change.
"""
from __future__ import annotations

import torch


def _accelerator_initialized() -> bool:
    for name in ("cuda", "xpu", "mtia"):
        mod = getattr(torch, name, None)
        is_init = getattr(mod, "is_initialized", None)
        if is_init is not None and is_init():
            return True
    return False


def fork_rng():
    """Like `torch.random.fork_rng()`: the global RNG state is restored on exit."""
    if _accelerator_initialized():
        return torch.random.fork_rng()
    return torch.random.fork_rng(devices=[])


def manual_seed(seed: int) -> None:
    """Like `torch.manual_seed(seed)` for every device that can be in use."""
    if _accelerator_initialized():
        torch.manual_seed(seed)
        return
    torch.default_generator.manual_seed(int(seed))
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(int(seed))
