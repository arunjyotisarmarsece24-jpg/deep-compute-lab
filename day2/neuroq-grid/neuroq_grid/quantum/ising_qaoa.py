"""Grid Unit Commitment & Optimal Re-Dispatch Ising QUBO -> QAOA Quantum Solver.

Formulates the IEEE 14-Bus emergency power balance, line thermal relief, dispatch cost,
and carbon minimization problem as a 10-qubit QUBO / Ising Spin Hamiltonian:
    H_C = E_offset + sum_i h_i Z_i + sum_{i<j} J_{ij} Z_i Z_j
Solved using multi-layer QAOA in PyTorch with exact diagonalization ground-truth verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from neuroq_grid.physics.ieee14_grid import GridSnapshot, IEEE14GridSimulator
from neuroq_grid.quantum.statevector_engine import (
    QuantumStatevectorCircuit,
    bipartite_entanglement_entropy,
    expectation_ising_diagonal,
)


@dataclass
class GridIsingProblem:
    """Ising spin-glass formulation of the power-grid emergency re-dispatch."""

    n_qubits: int
    h: np.ndarray              # (n_qubits,) local Z fields
    J: np.ndarray              # (n_qubits, n_qubits) upper-triangular ZZ couplings
    offset: float              # constant energy offset
    diag_energies: np.ndarray  # (2^n_qubits,) exact spectrum for all basis bitstrings
    qubo_Q: np.ndarray         # (n_qubits, n_qubits) original QUBO matrix
    power_deficit_pu: float
    exact_min_energy: float
    exact_opt_bitstring: np.ndarray


@dataclass
class QAOAResult:
    """Output of a QAOA optimization run."""

    gammas: np.ndarray
    betas: np.ndarray
    energy_history: List[float]
    approx_ratio_history: List[float]
    entropy_history: List[float]
    best_bitstring: np.ndarray
    best_energy: float
    expected_energy: float
    approx_ratio: float
    final_probs: np.ndarray
    entanglement_entropy: float


def build_grid_ising_problem(
    sim: IEEE14GridSimulator,
    snapshot: GridSnapshot,
    carbon_weight: float = 0.65,
    cost_weight: float = 0.25,
    balance_weight: float = 4.50,
    congestion_weight: float = 1.60,
) -> GridIsingProblem:
    """Map real-time IEEE 14-bus imbalance & congestion onto a 10-qubit Ising Hamiltonian.

    Decision variables x_i in {0, 1} activate dispatch unit i (generating delta_p_i).
    Objective (QUBO):
        E(x) = balance_weight * (sum_i dp_i * x_i - deficit)^2
             + congestion_weight * (sum_i relief_i * x_i - target_relief)^2
             + sum_i (cost_weight * cost_i + carbon_weight * carbon_i) * x_i
             + diversity_coupling * sum_{i<j} C_{ij} x_i x_j
    Converted via x_i = (1 - Z_i) / 2 into exact Ising H_C = offset + sum h_i Z_i + sum J_ij Z_i Z_j.
    """
    units = sim.CONTROL_UNITS
    n = len(units)

    # Estimate total required dispatch from Swing-Equation RoCoF + already-online control action
    dp = np.array([float(u["delta_p"]) for u in units], dtype=float)
    online_dispatch = float(np.dot(dp, sim.control_action))
    mean_freq_dev = float(np.mean(snapshot.freq_hz) - sim.nominal_hz)
    swing_imbalance = float(np.sum((2.0 * sim.M / sim.nominal_hz) * snapshot.rocof_hz_s))
    # Required positive power injection (pu) to cancel deficit, restore 60 Hz, and relieve congestion
    raw_deficit = (
        online_dispatch
        - swing_imbalance
        - mean_freq_dev * 1.15
        + max(0.0, snapshot.max_line_loading - 0.85) * 0.25
    )
    deficit = float(np.clip(raw_deficit, 0.25, 1.65))

    costs = np.array([float(u["cost"]) for u in units], dtype=float)
    carbons = np.array([float(u["carbon"]) for u in units], dtype=float)
    buses = np.array([int(u["bus"]) for u in units], dtype=int)

    # Bus stress score & bottleneck penalty:
    # - Load/deficit buses with high frequency dip & negative RoCoF receive high relief value
    # - Generator buses that lost an adjacent branch receive congestion penalty (avoid overloading N-1 lines)
    bus_stress = np.zeros(sim.n_buses, dtype=float)
    bus_tripped = np.zeros(sim.n_buses, dtype=float)
    for b_idx in range(sim.n_branches):
        if sim.branch_active[b_idx]:
            over = max(0.0, float(snapshot.line_loading[b_idx]) - 0.65)
            bus_stress[sim.from_bus[b_idx]] += over
            bus_stress[sim.to_bus[b_idx]] += over
        else:
            bus_tripped[sim.from_bus[b_idx]] += 1.0
            bus_tripped[sim.to_bus[b_idx]] += 1.0
    bus_stress += np.maximum(0.0, sim.nominal_hz - snapshot.freq_hz) * 2.0
    bus_stress += np.maximum(0.0, -snapshot.rocof_hz_s) * 0.60
    unit_relief = np.array(
        [
            max(0.05, 0.15 + 0.50 * min(bus_stress[b], 2.5) - 0.15 * bus_tripped[b])
            for b in buses
        ],
        dtype=float,
    )
    target_relief = float(np.sum(unit_relief) * 0.48)

    # Assemble QUBO matrix Q where E(x) = x^T Q x + const
    Q = np.zeros((n, n), dtype=float)
    const_qubo = balance_weight * (deficit ** 2) + congestion_weight * (target_relief ** 2)

    for i in range(n):
        linear_i = (
            balance_weight * (dp[i] ** 2 - 2.0 * deficit * dp[i])
            + congestion_weight * (unit_relief[i] ** 2 - 2.0 * target_relief * unit_relief[i])
            + cost_weight * costs[i]
            + carbon_weight * carbons[i]
        )
        Q[i, i] += linear_i
        for j in range(i + 1, n):
            # Coupling from (sum dp_i x_i)^2 + (sum relief_i x_i)^2 + spatial proximity bonus
            coup = 2.0 * balance_weight * dp[i] * dp[j] + 2.0 * congestion_weight * unit_relief[i] * unit_relief[j]
            # Slight anti-ferromagnetic diversity term if two units sit on adjacent buses
            if sim.graph.has_edge(int(buses[i]), int(buses[j])):
                coup += 0.08
            Q[i, j] += coup

    # Map x_i = (1 - Z_i) / 2 to Ising coefficients
    # x_i^2 = x_i, so Q_ii x_i = Q_ii/2 - (Q_ii/2) Z_i
    # Q_ij x_i x_j = (Q_ij/4)(1 - Z_i - Z_j + Z_i Z_j)
    offset = const_qubo
    h = np.zeros(n, dtype=float)
    J = np.zeros((n, n), dtype=float)

    for i in range(n):
        offset += 0.5 * Q[i, i]
        h[i] -= 0.5 * Q[i, i]
        for j in range(i + 1, n):
            offset += 0.25 * Q[i, j]
            h[i] -= 0.25 * Q[i, j]
            h[j] -= 0.25 * Q[i, j]
            J[i, j] += 0.25 * Q[i, j]

    diag_energies = compute_exact_ising_spectrum(n, h, J, offset)
    min_idx = int(np.argmin(diag_energies))
    opt_bits = np.array([(min_idx >> (n - 1 - q)) & 1 for q in range(n)], dtype=int)

    return GridIsingProblem(
        n_qubits=n,
        h=h,
        J=J,
        offset=float(offset),
        diag_energies=diag_energies,
        qubo_Q=Q,
        power_deficit_pu=deficit,
        exact_min_energy=float(diag_energies[min_idx]),
        exact_opt_bitstring=opt_bits,
    )


def compute_exact_ising_spectrum(n_qubits: int, h: np.ndarray, J: np.ndarray, offset: float) -> np.ndarray:
    """Compute exact 2^n diagonal spectrum of H_C = offset + sum h_i Z_i + sum J_ij Z_i Z_j."""
    dim = 1 << n_qubits
    indices = np.arange(dim, dtype=np.int64)
    # z_vals[idx, q] in {+1, -1}: bit 0 -> +1, bit 1 -> -1
    bits = ((indices[:, None] >> np.arange(n_qubits - 1, -1, -1)) & 1).astype(np.float64)
    z = 1.0 - 2.0 * bits

    energies = np.full(dim, offset, dtype=np.float64)
    energies += z @ h
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if J[i, j] != 0.0:
                energies += J[i, j] * z[:, i] * z[:, j]
    return energies


def exact_ising_ground_state(problem: GridIsingProblem) -> Tuple[float, np.ndarray]:
    """Return exact minimum Ising energy and optimal bitstring."""
    return problem.exact_min_energy, problem.exact_opt_bitstring.copy()


class QAOASolver:
    """Multi-layer differentiable PyTorch QAOA solver for power-grid Ising Hamiltonians."""

    def __init__(self, n_layers: int = 3, lr: float = 0.08):
        self.n_layers = n_layers
        self.lr = lr

    def evaluate_circuit(
        self,
        problem: GridIsingProblem,
        gammas: torch.Tensor,
        betas: torch.Tensor,
    ) -> Tuple[torch.Tensor, QuantumStatevectorCircuit]:
        """Run p-layer QAOA circuit and return differentiable <H_C> and final circuit."""
        circ = QuantumStatevectorCircuit(n_qubits=problem.n_qubits)
        for q in range(problem.n_qubits):
            circ.h(q)

        diag_t = torch.tensor(problem.diag_energies, dtype=torch.float64, device=circ.device)
        for layer in range(self.n_layers):
            circ.apply_diagonal_phase(diag_t, gammas[layer])
            circ.apply_uniform_rx(2.0 * betas[layer])

        exp_energy = expectation_ising_diagonal(circ.state, diag_t)
        return exp_energy, circ

    def solve(
        self,
        problem: GridIsingProblem,
        steps: int = 45,
        init_gammas: Optional[np.ndarray] = None,
        init_betas: Optional[np.ndarray] = None,
        seed: int = 7,
    ) -> QAOAResult:
        """Optimize QAOA variational angles using PyTorch Adam autograd."""
        rng = np.random.default_rng(seed)
        if init_gammas is None:
            g_init = rng.uniform(0.05, 0.35, size=self.n_layers)
        else:
            g_init = np.asarray(init_gammas, dtype=np.float64).reshape(self.n_layers)

        if init_betas is None:
            b_init = rng.uniform(0.15, 0.55, size=self.n_layers)
        else:
            b_init = np.asarray(init_betas, dtype=np.float64).reshape(self.n_layers)

        gammas = torch.tensor(g_init, dtype=torch.float64, requires_grad=True)
        betas = torch.tensor(b_init, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([gammas, betas], lr=self.lr)

        e_max = float(np.max(problem.diag_energies))
        e_min = float(problem.exact_min_energy)
        denom = max(e_max - e_min, 1e-8)

        energy_hist: List[float] = []
        ratio_hist: List[float] = []
        entropy_hist: List[float] = []

        final_circ: Optional[QuantumStatevectorCircuit] = None
        for _ in range(steps):
            optimizer.zero_grad()
            exp_e, circ = self.evaluate_circuit(problem, gammas, betas)
            exp_e.backward()
            optimizer.step()

            e_val = float(exp_e.item())
            # Normalized approximation ratio in [0, 1] where 1.0 = exact ground state
            ratio = float(np.clip((e_max - e_val) / denom, 0.0, 1.0))
            ent = bipartite_entanglement_entropy(circ.state, problem.n_qubits)

            energy_hist.append(e_val)
            ratio_hist.append(ratio)
            entropy_hist.append(ent)
            final_circ = circ

        assert final_circ is not None
        probs = final_circ.probabilities().detach().cpu().numpy()
        probs = np.maximum(probs, 0.0)
        probs /= np.sum(probs)

        # Pick top-sampled high-probability bitstring among top 5 candidates with lowest energy
        top_k_idx = np.argsort(probs)[::-1][:16]
        best_idx = int(top_k_idx[np.argmin(problem.diag_energies[top_k_idx])])
        best_bits = np.array([(best_idx >> (problem.n_qubits - 1 - q)) & 1 for q in range(problem.n_qubits)], dtype=int)

        return QAOAResult(
            gammas=gammas.detach().cpu().numpy(),
            betas=betas.detach().cpu().numpy(),
            energy_history=energy_hist,
            approx_ratio_history=ratio_hist,
            entropy_history=entropy_hist,
            best_bitstring=best_bits,
            best_energy=float(problem.diag_energies[best_idx]),
            expected_energy=energy_hist[-1],
            approx_ratio=ratio_hist[-1],
            final_probs=probs,
            entanglement_entropy=entropy_hist[-1],
        )
