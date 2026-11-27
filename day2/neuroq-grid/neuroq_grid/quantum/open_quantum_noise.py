"""Open Quantum System Density-Matrix & Kraus Noise Channel Simulator.

Implements exact mixed-state density matrix evolution rho -> sum_k K_k rho K_k^dagger
for NISQ hardware noise modeling:
  - Depolarizing Channel (gate infidelity / Pauli errors)
  - Amplitude Damping Channel (T1 thermal energy relaxation)
  - Phase Damping Channel (T2 pure dephasing)
Computes Quantum Purity Tr(rho^2), von Neumann Entropy S(rho), and State Fidelity.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np


def depolarizing_kraus(p: float) -> List[np.ndarray]:
    """Single-qubit depolarizing Kraus operators with error probability p in [0, 1]."""
    p = float(np.clip(p, 0.0, 1.0))
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    k0 = math.sqrt(max(0.0, 1.0 - 0.75 * p)) * I
    kp = math.sqrt(p / 4.0)
    return [k0, kp * X, kp * Y, kp * Z]


def amplitude_damping_kraus(gamma: float) -> List[np.ndarray]:
    """Single-qubit T1 amplitude damping Kraus operators with decay gamma in [0, 1]."""
    g = float(np.clip(gamma, 0.0, 1.0))
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - g)]], dtype=np.complex128)
    k1 = np.array([[0.0, math.sqrt(g)], [0.0, 0.0]], dtype=np.complex128)
    return [k0, k1]


def phase_damping_kraus(lam: float) -> List[np.ndarray]:
    """Single-qubit T2 phase damping Kraus operators with dephasing lam in [0, 1]."""
    l = float(np.clip(lam, 0.0, 1.0))
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - l)]], dtype=np.complex128)
    k1 = np.array([[0.0, 0.0], [0.0, math.sqrt(l)]], dtype=np.complex128)
    return [k0, k1]


class OpenQuantumDensitySimulator:
    """Exact density-matrix open quantum simulator for NISQ noise benchmarking."""

    def __init__(self, n_qubits: int):
        if n_qubits < 1 or n_qubits > 8:
            raise ValueError(f"Density matrix mode supports n_qubits in [1, 8], got {n_qubits}")
        self.n_qubits = n_qubits
        self.dim = 1 << n_qubits
        self.reset()

    def reset(self) -> np.ndarray:
        """Initialize pure density matrix |0...0><0...0|."""
        self.rho = np.zeros((self.dim, self.dim), dtype=np.complex128)
        self.rho[0, 0] = 1.0 + 0.0j
        return self.rho

    def _embed_single_qubit_op(self, op_2x2: np.ndarray, qubit: int) -> np.ndarray:
        mats = [op_2x2 if q == qubit else np.eye(2, dtype=np.complex128) for q in range(self.n_qubits)]
        full = mats[0]
        for m in mats[1:]:
            full = np.kron(full, m)
        return full

    def _embed_two_qubit_rzz(self, q1: int, q2: int, theta: float) -> np.ndarray:
        Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        I = np.eye(2, dtype=np.complex128)
        mats = [Z if q in (q1, q2) else I for q in range(self.n_qubits)]
        zz = mats[0]
        for m in mats[1:]:
            zz = np.kron(zz, m)
        diag = np.diag(zz)
        return np.diag(np.exp(-0.5j * theta * diag))

    def apply_unitary(self, U: np.ndarray) -> None:
        self.rho = U @ self.rho @ U.conj().T

    def apply_h(self, qubit: int) -> None:
        H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
        self.apply_unitary(self._embed_single_qubit_op(H, qubit))

    def apply_rx(self, qubit: int, theta: float) -> None:
        c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
        RX = np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
        self.apply_unitary(self._embed_single_qubit_op(RX, qubit))

    def apply_rzz(self, q1: int, q2: int, theta: float) -> None:
        self.apply_unitary(self._embed_two_qubit_rzz(q1, q2, theta))

    def apply_single_qubit_kraus(self, kraus_ops: Sequence[np.ndarray], qubit: int) -> None:
        """Apply single-qubit Kraus channel rho <- sum_k E_k rho E_k^dagger."""
        new_rho = np.zeros_like(self.rho)
        for k_op in kraus_ops:
            full_k = self._embed_single_qubit_op(k_op, qubit)
            new_rho += full_k @ self.rho @ full_k.conj().T
        # Renormalize tiny floating drift while preserving Hermitian structure
        self.rho = 0.5 * (new_rho + new_rho.conj().T)

    def apply_global_noise(self, p_depol: float = 0.0, gamma_t1: float = 0.0, lam_t2: float = 0.0) -> None:
        """Apply combined depolarizing + T1 + T2 noise across all qubits."""
        if p_depol > 0.0:
            ops = depolarizing_kraus(p_depol)
            for q in range(self.n_qubits):
                self.apply_single_qubit_kraus(ops, q)
        if gamma_t1 > 0.0:
            ops = amplitude_damping_kraus(gamma_t1)
            for q in range(self.n_qubits):
                self.apply_single_qubit_kraus(ops, q)
        if lam_t2 > 0.0:
            ops = phase_damping_kraus(lam_t2)
            for q in range(self.n_qubits):
                self.apply_single_qubit_kraus(ops, q)

    def purity(self) -> float:
        """Return quantum state purity Tr(rho^2) in [1/2^n, 1]."""
        return float(np.real(np.trace(self.rho @ self.rho)))

    def von_neumann_entropy(self) -> float:
        """Return mixed-state von Neumann entropy S(rho) = -Tr(rho log2 rho)."""
        eigvals = np.linalg.eigvalsh(self.rho)
        eigvals = eigvals[eigvals > 1e-12]
        return float(-np.sum(eigvals * np.log2(eigvals)))

    def fidelity_with_pure(self, ideal_state: np.ndarray) -> float:
        """Return pure-state fidelity <psi| rho |psi>."""
        psi = ideal_state.reshape(-1, 1)
        val = (psi.conj().T @ self.rho @ psi)[0, 0]
        return float(np.real(val))

    def expectation_diagonal(self, diag_energies: np.ndarray) -> float:
        """Compute Tr(rho * H_diag)."""
        probs = np.real(np.diag(self.rho))
        return float(np.sum(probs * diag_energies))
