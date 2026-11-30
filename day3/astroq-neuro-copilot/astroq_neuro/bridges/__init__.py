"""Bridge between Day 3 AstroQ-Neuro, Day 1 CUDA-Q/RTL, and Day 2 NeuroQ-Grid."""

from astroq_neuro.bridges.fpga_hil_bridge import (
    FPGAHILResult,
    export_fpga_mem_and_verify_rtl,
    export_spacecraft_ising_spin_op,
)

__all__ = [
    "FPGAHILResult",
    "export_fpga_mem_and_verify_rtl",
    "export_spacecraft_ising_spin_op",
]
