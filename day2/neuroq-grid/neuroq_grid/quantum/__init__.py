"""Pure-software PyTorch Quantum AI Engine: Statevector, QAOA Ising, Kraus Noise & Quantum Kernels."""

from neuroq_grid.quantum.statevector_engine import (
    QuantumStatevectorCircuit,
    bipartite_entanglement_entropy,
    expectation_ising_diagonal,
    pauli_expectation,
)
from neuroq_grid.quantum.open_quantum_noise import (
    OpenQuantumDensitySimulator,
    amplitude_damping_kraus,
    depolarizing_kraus,
    phase_damping_kraus,
)
from neuroq_grid.quantum.ising_qaoa import (
    GridIsingProblem,
    QAOAResult,
    QAOASolver,
    build_grid_ising_problem,
    exact_ising_ground_state,
)
from neuroq_grid.quantum.quantum_kernel import (
    QuantumKernelClassifier,
    generate_grid_cyber_dataset,
)

__all__ = [
    "QuantumStatevectorCircuit",
    "bipartite_entanglement_entropy",
    "expectation_ising_diagonal",
    "pauli_expectation",
    "OpenQuantumDensitySimulator",
    "amplitude_damping_kraus",
    "depolarizing_kraus",
    "phase_damping_kraus",
    "GridIsingProblem",
    "QAOAResult",
    "QAOASolver",
    "build_grid_ising_problem",
    "exact_ising_ground_state",
    "QuantumKernelClassifier",
    "generate_grid_cyber_dataset",
]
