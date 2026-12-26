# SPDX-License-Identifier: Apache-2.0
"""Optional process-local H3 phase measurements. No request data is recorded."""

import os
import time
from contextlib import contextmanager

import torch


@contextmanager
def measure_h3_phase(phase: str):
    """Record per-phase CUDA peaks in MiB only for explicit diagnostic runs."""
    if os.getenv("SGLANG_H3_MEMORY_PROBE") != "1" or not torch.cuda.is_available():
        yield
        return
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    ok = False
    try:
        yield
        torch.cuda.synchronize()
        ok = True
    finally:
        print(
            f"H3_PROBE phase={phase} ok={int(ok)} seconds={time.monotonic()-start:.2f} "
            f"allocated_mib={torch.cuda.memory_allocated() // 2**20} "
            f"peak_mib={torch.cuda.max_memory_allocated() // 2**20} "
            f"reserved_peak_mib={torch.cuda.max_memory_reserved() // 2**20}",
            flush=True,
        )
