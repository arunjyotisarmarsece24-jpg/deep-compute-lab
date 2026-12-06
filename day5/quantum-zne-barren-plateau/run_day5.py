"""
Deep Compute Lab Day 05: Zero-Noise Extrapolation (ZNE) & Barren Plateaus
=========================================================================
1. Unitary-Folding Zero-Noise Extrapolation (c = 1, 3, 5) on a noisy density-matrix
   quantum circuit (depolarizing + amplitude damping Kraus channels), comparing
   raw noisy expectation, Linear ZNE, and Richardson Quadratic ZNE vs noiseless truth.
2. Barren Plateau Gradient Variance Scaling across n = 2, 4, 6, 8 qubits comparing
   Global cost H_global = I - |0><0|^n (exponential decay) vs Local cost
   H_local = I - (1/n) sum_i |0><0|_i (polynomial preservation).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _single_qubit_op(op: torch.Tensor, target: int, n_qubits: int) -> torch.Tensor:
    eye = torch.eye(2, dtype=op.dtype, device=op.device)
    mats = [op if i == target else eye for i in range(n_qubits)]
    out = mats[0]
    for m in mats[1:]:
        out = torch.kron(out, m)
    return out


def _cnot_op(ctrl: int, tgt: int, n_qubits: int, device: torch.device) -> torch.Tensor:
    p0 = torch.tensor([[1, 0], [0, 0]], dtype=torch.complex64, device=device)
    p1 = torch.tensor([[0, 0], [0, 1]], dtype=torch.complex64, device=device)
    eye = torch.eye(2, dtype=torch.complex64, device=device)
    x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64, device=device)

    term0 = [p0 if i == ctrl else eye for i in range(n_qubits)]
    term1 = [p1 if i == ctrl else (x if i == tgt else eye) for i in range(n_qubits)]
    m0, m1 = term0[0], term1[0]
    for a, b in zip(term0[1:], term1[1:]):
        m0 = torch.kron(m0, a)
        m1 = torch.kron(m1, b)
    return m0 + m1


def _ry_matrix(theta: float, device: torch.device) -> torch.Tensor:
    c = float(np.cos(theta / 2.0))
    s = float(np.sin(theta / 2.0))
    return torch.tensor([[c, -s], [s, c]], dtype=torch.complex64, device=device)


def _apply_depolarizing_1q(rho: torch.Tensor, target: int, n_qubits: int, p: float) -> torch.Tensor:
    if p <= 0.0:
        return rho
    paulis = [
        torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64, device=rho.device),
        torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64, device=rho.device),
        torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64, device=rho.device),
    ]
    out = (1.0 - p) * rho
    for p_mat in paulis:
        op = _single_qubit_op(p_mat, target, n_qubits)
        out = out + (p / 3.0) * (op @ rho @ op.conj().T)
    return out


def _apply_amp_damping_1q(rho: torch.Tensor, target: int, n_qubits: int, gamma: float) -> torch.Tensor:
    if gamma <= 0.0:
        return rho
    k0 = torch.tensor([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=torch.complex64, device=rho.device)
    k1 = torch.tensor([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=torch.complex64, device=rho.device)
    e0 = _single_qubit_op(k0, target, n_qubits)
    e1 = _single_qubit_op(k1, target, n_qubits)
    return e0 @ rho @ e0.conj().T + e1 @ rho @ e1.conj().T


def run_folded_circuit_expectation(
    n_qubits: int = 4,
    depth: int = 4,
    fold_k: int = 0,
    p_depol: float = 0.015,
    gamma_t1: float = 0.010,
) -> float:
    """
    Simulate U (U^dag U)^fold_k on |0...0> under noisy Kraus channels and return <Z_0 Z_1 ... Z_{n-1}>.
    Noise scale factor is c = 1 + 2 * fold_k.
    """
    device = torch.device("cpu")
    dim = 1 << n_qubits
    rho = torch.zeros((dim, dim), dtype=torch.complex64, device=device)
    rho[0, 0] = 1.0

    # Build deterministic layer unitaries
    rng = np.random.default_rng(101)
    layer_unitaries: List[torch.Tensor] = []
    for d in range(depth):
        u = torch.eye(dim, dtype=torch.complex64, device=device)
        for q in range(n_qubits):
            u = _single_qubit_op(_ry_matrix(float(rng.uniform(0.3, 1.1)), device), q, n_qubits) @ u
        for q in range(d % 2, n_qubits - 1, 2):
            u = _cnot_op(q, q + 1, n_qubits, device) @ u
        layer_unitaries.append(u)

    def _apply_noisy_step(state: torch.Tensor, u_mat: torch.Tensor) -> torch.Tensor:
        state = u_mat @ state @ u_mat.conj().T
        for q in range(n_qubits):
            state = _apply_depolarizing_1q(state, q, n_qubits, p_depol)
            state = _apply_amp_damping_1q(state, q, n_qubits, gamma_t1)
        return state

    # Forward U followed by fold_k pairs of (U^dag, U)
    for u in layer_unitaries:
        rho = _apply_noisy_step(rho, u)
    for _ in range(fold_k):
        for u in reversed(layer_unitaries):
            rho = _apply_noisy_step(rho, u.conj().T)
        for u in layer_unitaries:
            rho = _apply_noisy_step(rho, u)

    z = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex64, device=device)
    obs = z
    for _ in range(n_qubits - 1):
        obs = torch.kron(obs, z)
    return float(torch.real(torch.trace(rho @ obs)).item())


def richardson_zne_audit() -> Dict[str, float]:
    """Evaluate exact, raw noisy (c=1), Linear ZNE (c=1,3), and Richardson Quadratic ZNE (c=1,3,5)."""
    exact = run_folded_circuit_expectation(fold_k=0, p_depol=0.0, gamma_t1=0.0)
    scales = np.array([1.0, 3.0, 5.0])
    vals = np.array([
        run_folded_circuit_expectation(fold_k=0),
        run_folded_circuit_expectation(fold_k=1),
        run_folded_circuit_expectation(fold_k=2),
    ])

    # Linear fit on (1, 3) extrapolated to c = 0
    lin_coeffs = np.polyfit(scales[:2], vals[:2], 1)
    zne_linear = float(np.polyval(lin_coeffs, 0.0))

    # Quadratic Richardson extrapolation on (1, 3, 5) to c = 0
    quad_coeffs = np.polyfit(scales, vals, 2)
    zne_quad = float(np.polyval(quad_coeffs, 0.0))

    raw_err = float(abs(vals[0] - exact))
    lin_err = float(abs(zne_linear - exact))
    quad_err = float(abs(zne_quad - exact))
    return {
        "exact": round(exact, 6),
        "raw_c1": round(float(vals[0]), 6),
        "noisy_c3": round(float(vals[1]), 6),
        "noisy_c5": round(float(vals[2]), 6),
        "zne_linear": round(zne_linear, 6),
        "zne_quad": round(zne_quad, 6),
        "raw_err": round(raw_err, 6),
        "lin_err": round(lin_err, 6),
        "quad_err": round(quad_err, 6),
    }


def _apply_1q_state(psi: torch.Tensor, gate: torch.Tensor, target: int, n_qubits: int) -> torch.Tensor:
    """Apply a 2x2 single-qubit gate to statevector tensor via O(2^n) axis contraction."""
    psi_t = psi.view([2] * n_qubits)
    psi_t = torch.movedim(psi_t, target, 0)
    out = torch.matmul(gate, psi_t.reshape(2, -1)).reshape(psi_t.shape)
    return torch.movedim(out, 0, target).reshape(-1)


def _apply_cnot_state(psi: torch.Tensor, ctrl: int, tgt: int, n_qubits: int) -> torch.Tensor:
    """Apply CNOT(ctrl -> tgt) directly on reshaped statevector tensor in O(2^n)."""
    psi_t = psi.view([2] * n_qubits).clone()
    idx1 = [slice(None)] * n_qubits
    idx1[ctrl] = 1
    sub = psi_t[tuple(idx1)]
    tgt_in_sub = tgt if tgt < ctrl else tgt - 1
    psi_t[tuple(idx1)] = torch.flip(sub, dims=[tgt_in_sub])
    return psi_t.reshape(-1)


def _cost_for_state(n_qubits: int, depth: int, theta0: float, other_angles: np.ndarray, cost_type: str) -> float:
    """Pure-state ansatz circuit returning Global or Local cost expectation."""
    dim = 1 << n_qubits
    psi = torch.zeros(dim, dtype=torch.complex64)
    psi[0] = 1.0

    for d in range(depth):
        for q in range(n_qubits):
            ang = theta0 if (d == 0 and q == 0) else float(other_angles[d, q])
            psi = _apply_1q_state(psi, _ry_matrix(ang, psi.device), q, n_qubits)
        for q in range(n_qubits - 1):
            psi = _apply_cnot_state(psi, q, q + 1, n_qubits)

    probs = torch.abs(psi) ** 2
    if cost_type == "global":
        # <I - |0...0><0...0|> = 1 - P(0...0)
        return float(1.0 - probs[0].item())
    if cost_type == "local":
        # 1 - (1/n) sum_q P(q == 0)
        probs_nd = probs.view([2] * n_qubits)
        p0_sum = 0.0
        for q in range(n_qubits):
            axes = tuple(i for i in range(n_qubits) if i != q)
            p0_sum += float(probs_nd.sum(dim=axes)[0].item())
        return 1.0 - p0_sum / n_qubits
    raise ValueError(cost_type)


def barren_plateau_variance_scaling(
    qubit_counts: Tuple[int, ...] = (2, 4, 6, 8),
    n_samples: int = 32,
) -> Dict[str, List[float]]:
    """Estimate Var[dC/dtheta_0] via parameter-shift rule for Global vs Local cost."""
    rng = np.random.default_rng(77)
    global_vars: List[float] = []
    local_vars: List[float] = []

    for n in qubit_counts:
        depth = max(4, 2 * n)
        g_grads: List[float] = []
        l_grads: List[float] = []
        for _ in range(n_samples):
            theta0 = float(rng.uniform(0.0, 2.0 * np.pi))
            others = rng.uniform(0.0, 2.0 * np.pi, size=(depth, n))

            gp = _cost_for_state(n, depth, theta0 + np.pi / 2.0, others, "global")
            gm = _cost_for_state(n, depth, theta0 - np.pi / 2.0, others, "global")
            g_grads.append(0.5 * (gp - gm))

            lp = _cost_for_state(n, depth, theta0 + np.pi / 2.0, others, "local")
            lm = _cost_for_state(n, depth, theta0 - np.pi / 2.0, others, "local")
            l_grads.append(0.5 * (lp - lm))

        global_vars.append(float(np.var(g_grads)))
        local_vars.append(float(np.var(l_grads)))

    return {
        "qubits": list(qubit_counts),
        "global_var": global_vars,
        "local_var": local_vars,
    }


def save_day5_plot(zne: Dict[str, float], bp: Dict[str, List[float]], out_path: Path) -> None:
    """Save 2-panel dark-mode ZNE + Barren Plateau scaling figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)
    fig.patch.set_facecolor("#090d16")
    for ax in axes:
        ax.set_facecolor("#101726")

    scales = np.array([1.0, 3.0, 5.0])
    vals = np.array([zne["raw_c1"], zne["noisy_c3"], zne["noisy_c5"]])
    c_grid = np.linspace(0.0, 5.2, 60)
    quad_fit = np.polyval(np.polyfit(scales, vals, 2), c_grid)
    lin_fit = np.polyval(np.polyfit(scales[:2], vals[:2], 1), c_grid)

    axes[0].plot(c_grid, quad_fit, color="#22c55e", linewidth=2.0, label=f"Quad ZNE (c=0: {zne['zne_quad']:.4f})")
    axes[0].plot(c_grid, lin_fit, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"Lin ZNE (c=0: {zne['zne_linear']:.4f})")
    axes[0].scatter(scales, vals, color="#38bdf8", s=65, zorder=5, label="Folded Noisy Samples")
    axes[0].scatter([0.0], [zne["exact"]], color="#ef4444", marker="*", s=160, zorder=6, label=f"Exact Noiseless ({zne['exact']:.4f})")
    axes[0].set_title("Unitary-Folding Richardson ZNE")
    axes[0].set_xlabel("Noise Scale Factor c = 1 + 2k")
    axes[0].set_ylabel("<Z0 Z1 Z2 Z3>")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.22)

    qs = bp["qubits"]
    axes[1].semilogy(qs, bp["local_var"], "o-", color="#22c55e", linewidth=2.2, label="Local Cost Var[dC/dtheta]")
    axes[1].semilogy(qs, bp["global_var"], "s-", color="#ef4444", linewidth=2.2, label="Global Cost Var[dC/dtheta]")
    axes[1].set_title("Barren Plateau Gradient Variance Scaling")
    axes[1].set_xlabel("Number of Qubits (n)")
    axes[1].set_ylabel("Gradient Variance (log scale)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.22, which="both")

    plt.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep Compute Lab Day 05 ZNE & Barren Plateau Runner")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving PNG")
    args = parser.parse_args()

    zne = richardson_zne_audit()
    print("=== Deep Compute Lab Day 05: ZNE & Barren Plateau Scaling ===")
    print(f"1. Richardson ZNE Audit : {zne}")
    bp = barren_plateau_variance_scaling()
    print(f"2. Barren Plateau Vars  : qubits={bp['qubits']}")
    print(f"   Local  Var[grad]     : {[round(v, 6) for v in bp['local_var']]}")
    print(f"   Global Var[grad]     : {[round(v, 6) for v in bp['global_var']]}")

    if not args.no_plot:
        out_png = Path(__file__).resolve().parent / "results" / "01_zne_and_barren_plateau.png"
        save_day5_plot(zne, bp, out_png)
        print(f"Saved plot: {out_png}")


if __name__ == "__main__":
    main()
