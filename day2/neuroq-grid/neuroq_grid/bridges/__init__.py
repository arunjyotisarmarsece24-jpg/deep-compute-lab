"""Bridge linking NeuroQ-Grid directly into deep-compute-lab (CUDA-Q & Spartan-7 FPGA RTL)."""

from neuroq_grid.bridges.deep_compute_bridge import (
    export_ising_to_deep_compute_spin_op,
    export_snn_weights_q8_8,
    quantize_q8_8,
)

__all__ = [
    "export_ising_to_deep_compute_spin_op",
    "export_snn_weights_q8_8",
    "quantize_q8_8",
]
