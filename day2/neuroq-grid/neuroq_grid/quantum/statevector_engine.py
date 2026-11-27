"""Differentiable PyTorch Vectorized Statevector Quantum Simulator.

Supports arbitrary n-qubit quantum circuits with complex128/complex64 precision,
automatic differentiation (PyTorch Autograd) through parameterized rotation gates,
exact Pauli/Ising expectations, shot sampling, and bipartite von Neumann entanglement entropy.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def get_compute_device(n_qubits: int = 10) -> torch.device:
    """Use CUDA GPU for large statevectors (>=13 qubits); L1-cached CPU for <=12 qubits."""
    if n_qubits >= 13 and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class QuantumStatevectorCircuit:
    """Pure-software differentiable n-qubit statevector simulator."""

    def __init__(
        self,
        n_qubits: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.complex128,
    ):
        if n_qubits < 1 or n_qubits > 20:
            raise ValueError(f"n_qubits must be in [1, 20], got {n_qubits}")
        self.n_qubits = n_qubits
        self.dim = 1 << n_qubits
        self.device = device or get_compute_device(n_qubits)
        self.dtype = dtype
        self.real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        self.reset()

    def reset(self) -> torch.Tensor:
        """Reset statevector to |0...0>."""
        psi = torch.zeros(self.dim, dtype=self.dtype, device=self.device)
        psi[0] = 1.0 + 0.0j
        self.state = psi
        return self.state

    def apply_single_qubit_gate(self, gate_2x2: torch.Tensor, qubit: int) -> None:
        """Apply a 2x2 unitary gate to target qubit in O(2^n) via tensor axis contraction."""
        if qubit < 0 or qubit >= self.n_qubits:
            raise IndexError(f"Qubit index {qubit} out of range for {self.n_qubits} qubits")
        psi_t = self.state.view([2] * self.n_qubits)
        psi_m = torch.movedim(psi_t, qubit, 0).reshape(2, -1)
        out = torch.matmul(gate_2x2.to(dtype=self.dtype, device=self.device), psi_m)
        out = out.reshape([2] * self.n_qubits)
        self.state = torch.movedim(out, 0, qubit).reshape(self.dim)

    def apply_two_qubit_gate(self, gate_4x4: torch.Tensor, control: int, target: int) -> None:
        """Apply an arbitrary 4x4 two-qubit unitary gate."""
        if control == target:
            raise ValueError("Control and target qubits must differ")
        psi_t = self.state.view([2] * self.n_qubits)
        # Move control -> axis 0, target -> axis 1
        perm = [control, target] + [i for i in range(self.n_qubits) if i not in (control, target)]
        inv_perm = [0] * self.n_qubits
        for idx, p in enumerate(perm):
            inv_perm[p] = idx
        psi_p = psi_t.permute(perm).reshape(4, -1)
        out = torch.matmul(gate_4x4.to(dtype=self.dtype, device=self.device), psi_p)
        out = out.reshape([2] * self.n_qubits).permute(inv_perm).reshape(self.dim)
        self.state = out

    def h(self, qubit: int) -> "QuantumStatevectorCircuit":
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        gate = torch.tensor(
            [[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]],
            dtype=self.dtype,
            device=self.device,
        )
        self.apply_single_qubit_gate(gate, qubit)
        return self

    def x(self, qubit: int) -> "QuantumStatevectorCircuit":
        gate = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=self.dtype, device=self.device)
        self.apply_single_qubit_gate(gate, qubit)
        return self

    def y(self, qubit: int) -> "QuantumStatevectorCircuit":
        gate = torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=self.dtype, device=self.device)
        self.apply_single_qubit_gate(gate, qubit)
        return self

    def z(self, qubit: int) -> "QuantumStatevectorCircuit":
        gate = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=self.dtype, device=self.device)
        self.apply_single_qubit_gate(gate, qubit)
        return self

    def rx(self, qubit: int, theta: torch.Tensor | float) -> "QuantumStatevectorCircuit":
        th = torch.as_tensor(theta, dtype=self.real_dtype, device=self.device)
        c = torch.cos(0.5 * th)
        s = torch.sin(0.5 * th)
        row0 = torch.stack([c.to(self.dtype), (-1j * s).to(self.dtype)])
        row1 = torch.stack([(-1j * s).to(self.dtype), c.to(self.dtype)])
        gate = torch.stack([row0, row1])
        self.apply_single_qubit_gate(gate, qubit)
        return self

    def apply_uniform_rx(self, theta: torch.Tensor | float) -> "QuantumStatevectorCircuit":
        """Apply identical RX(theta) to all qubits with a single shared gate tensor."""
        th = torch.as_tensor(theta, dtype=self.real_dtype, device=self.device)
        c = torch.cos(0.5 * th).to(self.dtype)
        ms = (-1j * torch.sin(0.5 * th)).to(self.dtype)
        gate = torch.stack([torch.stack([c, ms]), torch.stack([ms, c])])
        for q in range(self.n_qubits):
            self.apply_single_qubit_gate(gate, q)
        return self

    def ry(self, qubit: int, theta: torch.Tensor | float) -> "QuantumStatevectorCircuit":
        th = torch.as_tensor(theta, dtype=self.real_dtype, device=self.device)
        c = torch.cos(0.5 * th)
        s = torch.sin(0.5 * th)
        row0 = torch.stack([c.to(self.dtype), (-s).to(self.dtype)])
        row1 = torch.stack([s.to(self.dtype), c.to(self.dtype)])
        gate = torch.stack([row0, row1])
        self.apply_single_qubit_gate(gate, qubit)
        return self

    def rz(self, qubit: int, theta: torch.Tensor | float) -> "QuantumStatevectorCircuit":
        th = torch.as_tensor(theta, dtype=self.real_dtype, device=self.device)
        e_neg = torch.exp(-0.5j * th.to(self.dtype))
        e_pos = torch.exp(0.5j * th.to(self.dtype))
        zero = torch.zeros((), dtype=self.dtype, device=self.device)
        row0 = torch.stack([e_neg, zero])
        row1 = torch.stack([zero, e_pos])
        gate = torch.stack([row0, row1])
        self.apply_single_qubit_gate(gate, qubit)
        return self

    def cnot(self, control: int, target: int) -> "QuantumStatevectorCircuit":
        gate = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=self.dtype,
            device=self.device,
        )
        self.apply_two_qubit_gate(gate, control, target)
        return self

    def cz(self, control: int, target: int) -> "QuantumStatevectorCircuit":
        gate = torch.diag(torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=self.dtype, device=self.device))
        self.apply_two_qubit_gate(gate, control, target)
        return self

    def rzz(self, q1: int, q2: int, theta: torch.Tensor | float) -> "QuantumStatevectorCircuit":
        """Apply exp(-i * theta/2 * Z_q1 Z_q2)."""
        th = torch.as_tensor(theta, dtype=self.real_dtype, device=self.device)
        ep = torch.exp(-0.5j * th.to(self.dtype))
        em = torch.exp(0.5j * th.to(self.dtype))
        gate = torch.diag(torch.stack([ep, em, em, ep]))
        self.apply_two_qubit_gate(gate, q1, q2)
        return self

    def apply_diagonal_phase(self, diag_energies: torch.Tensor, gamma: torch.Tensor | float) -> None:
        """Apply exp(-i * gamma * H_diag) directly to statevector."""
        g = torch.as_tensor(gamma, dtype=self.real_dtype, device=self.device)
        phases = torch.exp(-1.0j * g.to(self.dtype) * diag_energies.to(self.dtype))
        self.state = self.state * phases

    def probabilities(self) -> torch.Tensor:
        """Return computational-basis probability vector |psi|^2."""
        return (self.state.real ** 2 + self.state.imag ** 2)

    def sample_shots(self, shots: int = 1024, seed: Optional[int] = None) -> Dict[str, int]:
        """Draw measurement shots from the computational basis distribution."""
        probs = self.probabilities().detach().cpu().numpy()
        probs = np.maximum(probs, 0.0)
        probs /= np.sum(probs)
        rng = np.random.default_rng(seed)
        indices = rng.choice(self.dim, size=shots, p=probs)
        counts: Dict[str, int] = {}
        for idx in indices:
            bits = format(int(idx), f"0{self.n_qubits}b")
            counts[bits] = counts.get(bits, 0) + 1
        return counts


def expectation_ising_diagonal(state: torch.Tensor, diag_energies: torch.Tensor) -> torch.Tensor:
    """Differentiable expectation value <psi| H_diag |psi>."""
    probs = state.real ** 2 + state.imag ** 2
    return torch.sum(probs * diag_energies.to(probs.dtype))


def pauli_expectation(
    state: torch.Tensor,
    n_qubits: int,
    pauli_ops: Dict[int, str],
) -> float:
    """Compute exact expectation <psi| P |psi> for an arbitrary Pauli string."""
    sim = QuantumStatevectorCircuit(n_qubits=n_qubits, device=state.device, dtype=state.dtype)
    sim.state = state.clone()
    for q, op in pauli_ops.items():
        if op == "X":
            sim.x(q)
        elif op == "Y":
            sim.y(q)
        elif op == "Z":
            sim.z(q)
    val = torch.vdot(state, sim.state)
    return float(val.real.item())


def bipartite_entanglement_entropy(state: torch.Tensor, n_qubits: int, n_subsystem_a: Optional[int] = None) -> float:
    """Compute bipartite von Neumann entanglement entropy S(A:B) = -Tr(rho_A log2 rho_A)."""
    if n_qubits < 2:
        return 0.0
    k = n_subsystem_a if n_subsystem_a is not None else n_qubits // 2
    dim_a = 1 << k
    dim_b = 1 << (n_qubits - k)
    psi_mat = state.detach().cpu().reshape(dim_a, dim_b)
    # Schmidt decomposition via SVD: eigenvalues of rho_A are singular values squared
    s = torch.linalg.svdvals(psi_mat)
    eigvals = (s ** 2).real
    eigvals = eigvals[eigvals > 1e-12]
    entropy = -torch.sum(eigvals * torch.log2(eigvals))
    return float(entropy.item())
