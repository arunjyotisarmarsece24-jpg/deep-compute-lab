"""deep-compute-lab Compatibility Bridge (CUDA-Q SpinOperator + Spartan-7 Q8.8 RTL).

Links NeuroQ-Grid directly with:
  https://github.com/arunjyotisarmarsece24-jpg/deep-compute-lab

Capabilities:
  1. Converts NeuroQ-Grid's 10-qubit Power Grid Ising Hamiltonian into
     deep-compute-lab's `SpinOperator` / `PauliTerm` format (and dynamically
     instantiates native `cudaq_runtime.SpinOperator` if deep-compute-lab is adjacent).
  2. Quantizes Neuromorphic ALIF / R-STDP synaptic weights into 16-bit signed Q8.8
     fixed-point integers compatible with `lif_neuron_q8_8.v` & `stdp_synapse.v`.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from neuroq_grid.quantum.ising_qaoa import GridIsingProblem


def quantize_q8_8(value: float) -> int:
    """Quantize floating-point weight/angle to 16-bit signed Q8.8 fixed-point integer."""
    scaled = int(round(float(value) * 256.0))
    return max(-32768, min(32767, scaled))


def export_snn_weights_q8_8(weights: np.ndarray) -> Dict[str, Any]:
    """Convert SNN weight matrix to Q8.8 fixed-point hex & decimal records for FPGA BRAM."""
    w = np.asarray(weights, dtype=np.float64)
    flat_q = [quantize_q8_8(val) for val in w.ravel()]
    hex_words = [f"{(q & 0xFFFF):04X}" for q in flat_q]
    return {
        "format": "Q8.8_signed_16bit",
        "shape": list(w.shape),
        "n_params": len(flat_q),
        "int_values": flat_q,
        "verilog_mem_hex": hex_words,
        "target_rtl": [
            "day1/gpu-quantum-sim/hardware/rtl/lif_neuron_q8_8.v",
            "day1/gpu-quantum-sim/hardware/rtl/stdp_synapse.v",
        ],
    }


def _find_deep_compute_lab_sim_dir() -> Optional[str]:
    """Locate sibling deep-compute-lab gpu-quantum-sim directory if present on disk."""
    here = os.path.dirname(os.path.abspath(__file__))
    parent_cool = os.path.abspath(os.path.join(here, "..", "..", ".."))
    repo_root_if_day2 = os.path.abspath(os.path.join(here, "..", "..", "..", ".."))
    candidates = [
        os.path.join(repo_root_if_day2, "day1", "gpu-quantum-sim"),
        os.path.join(parent_cool, "My_Quantum_computing_Project", "day1", "gpu-quantum-sim"),
        os.path.join(parent_cool, "deep-compute-lab", "day1", "gpu-quantum-sim"),
    ]
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "src", "cudaq_runtime.py")):
            return cand
    return None


def export_ising_to_deep_compute_spin_op(problem: GridIsingProblem) -> Dict[str, Any]:
    """Serialize GridIsingProblem into deep-compute-lab PauliTerm / SpinOperator schema."""
    pauli_terms: List[Dict[str, Any]] = [{"coeff": float(problem.offset), "ops": {}}]
    for i in range(problem.n_qubits):
        if abs(problem.h[i]) > 1e-9:
            pauli_terms.append({"coeff": float(problem.h[i]), "ops": {i: "Z"}})
    for i in range(problem.n_qubits):
        for j in range(i + 1, problem.n_qubits):
            if abs(problem.J[i, j]) > 1e-9:
                pauli_terms.append({"coeff": float(problem.J[i, j]), "ops": {i: "Z", j: "Z"}})

    native_spin_op = None
    dcl_dir = _find_deep_compute_lab_sim_dir()
    if dcl_dir is not None:
        if dcl_dir not in sys.path:
            sys.path.insert(0, dcl_dir)
        try:
            from src.cudaq_runtime import PauliTerm, SpinOperator  # type: ignore

            terms = [PauliTerm(t["coeff"], t["ops"]) for t in pauli_terms]
            native_spin_op = SpinOperator(terms)
        except Exception:
            native_spin_op = None

    return {
        "n_qubits": problem.n_qubits,
        "term_count": len(pauli_terms),
        "pauli_terms": pauli_terms,
        "deep_compute_lab_detected": dcl_dir is not None,
        "deep_compute_lab_path": dcl_dir,
        "native_spin_operator": native_spin_op,
    }
