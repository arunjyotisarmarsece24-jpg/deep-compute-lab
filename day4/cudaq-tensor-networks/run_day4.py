"""
Deep Compute Lab Day 04 Runner:
  1. 12-Qubit MPS vs Exact Statevector Fidelity Audit (Area-Law vs Volume-Law)
  2. 50-Qubit GHZ State & Exact Bipartite Entanglement Entropy on RTX 4050 CUDA
  3. 50-Qubit 1D TFIM Imaginary-Time TEBD Ground-State Convergence vs Analytical Limit
Generates publication-grade dark-mode plots in `results/`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mps_engine import (
    ExactStatevectorRef,
    MatrixProductState,
    gate_cnot,
    gate_h,
    gate_rx,
    gate_ry,
    gate_rz,
    get_device,
    run_tfim_tebd_50q,
)


def benchmark_area_vs_volume_law(n_qubits: int = 10) -> Dict[str, object]:
    """Compare MPS fidelity vs exact statevector on shallow Area-Law vs deep Volume-Law."""
    dev = get_device()
    rng = np.random.default_rng(7)
    chis = [2, 4, 8, 16, 32]

    def run_circuit(depth: int) -> Tuple[List[float], List[float]]:
        # Pre-generate random brickwork layers so MPS and Exact run identical circuit
        layers = []
        for d in range(depth):
            ang = rng.uniform(0.1, 2.5, size=(n_qubits, 2))
            offset = d % 2
            pairs = [(q, q + 1) for q in range(offset, n_qubits - 1, 2)]
            layers.append((ang, pairs))

        ref = ExactStatevectorRef(n_qubits, device=dev)
        cnot = gate_cnot(dev)
        for ang, pairs in layers:
            for q in range(n_qubits):
                ref.apply_1q(gate_ry(float(ang[q, 0]), dev), q)
                ref.apply_1q(gate_rz(float(ang[q, 1]), dev), q)
            for q1, q2 in pairs:
                ref.apply_2q(cnot, q1, q2)

        fidelities: List[float] = []
        trunc_errs: List[float] = []
        for chi in chis:
            mps = MatrixProductState(n_qubits, max_bond_dim=chi, device=dev)
            for ang, pairs in layers:
                for q in range(n_qubits):
                    mps.apply_1q(gate_ry(float(ang[q, 0]), dev), q)
                    mps.apply_1q(gate_rz(float(ang[q, 1]), dev), q)
                for q1, q2 in pairs:
                    mps.apply_2q(cnot, q1, q2)
            psi_mps = mps.to_statevector()
            psi_mps = psi_mps / torch.linalg.norm(psi_mps)
            overlap = torch.vdot(ref.state, psi_mps)
            fid = float((overlap.abs() ** 2).item())
            fidelities.append(fid)
            trunc_errs.append(mps.cumulative_trunc_error)
        return fidelities, trunc_errs

    area_fid, area_err = run_circuit(depth=4)
    vol_fid, vol_err = run_circuit(depth=12)
    return {
        "chis": chis,
        "area_fid": area_fid,
        "area_err": area_err,
        "vol_fid": vol_fid,
        "vol_err": vol_err,
    }


def benchmark_50q_ghz() -> Dict[str, float]:
    """Build 50-qubit GHZ state on CUDA/CPU and verify exact S=1.0 bit entanglement."""
    dev = get_device()
    t0 = time.perf_counter()
    mps = MatrixProductState(num_qubits=50, max_bond_dim=16, device=dev)
    mps.apply_1q(gate_h(dev), 0)
    cnot = gate_cnot(dev)
    for q in range(49):
        mps.apply_2q_adjacent(cnot, q)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    zz_end = mps.expectation_2q_zz(0, 49)
    s_mid = mps.entanglement_entropy(24)
    return {
        "elapsed_ms": elapsed_ms,
        "zz_0_49": zz_end,
        "mid_entropy_bits": s_mid,
        "max_bond_dim": float(max(mps.bond_dims)),
    }


def main() -> None:
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    print(f"=== Deep Compute Lab Day 04: Tensor Networks (Device: {dev}) ===")

    # 1. 10q Fidelity Audit
    fid_res = benchmark_area_vs_volume_law(n_qubits=10)
    print("1. 10q Area-Law Fidelity (chi=2..32):", [round(x, 4) for x in fid_res["area_fid"]])
    print("   10q Volume-Law Fidelity (chi=2..32):", [round(x, 4) for x in fid_res["vol_fid"]])

    # 2. 50q GHZ
    ghz_res = benchmark_50q_ghz()
    print(f"2. 50-Qubit GHZ: time={ghz_res['elapsed_ms']:.2f} ms | <Z0 Z49>={ghz_res['zz_0_49']:.6f} | S_mid={ghz_res['mid_entropy_bits']:.6f} bits")

    # 3. 50q TFIM TEBD across transverse fields h
    h_vals = [0.2, 0.5, 1.0, 1.5]
    tebd_e: List[float] = []
    exact_e: List[float] = []
    entropies: List[float] = []
    for hv in h_vals:
        r = run_tfim_tebd_50q(num_qubits=50, J=1.0, h=hv, max_bond_dim=16, steps=25, dtau=0.08, device=dev)
        tebd_e.append(float(r["tebd_energy_per_site"]))
        exact_e.append(float(r["exact_thermodynamic_e_per_site"]))
        entropies.append(float(r["midchain_entropy_bits"]))
        print(f"3. 50q TFIM TEBD (h={hv:.1f}): E/N={r['tebd_energy_per_site']:.5f} vs Exact(inf)={r['exact_thermodynamic_e_per_site']:.5f} | S_mid={r['midchain_entropy_bits']:.3f} bits")

    # Plots
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)

    axes[0].plot(fid_res["chis"], fid_res["area_fid"], "o-", color="#69f0ae", lw=2, label="Area-Law Brickwork (d=4)")
    axes[0].plot(fid_res["chis"], fid_res["vol_fid"], "s--", color="#ff5252", lw=2, label="Volume-Law Scrambler (d=12)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_title("10-Qubit MPS Fidelity vs Exact Statevector\n(Area-Law vs Volume-Law Cliff)")
    axes[0].set_xlabel("Max Bond Dimension (chi)")
    axes[0].set_ylabel("Fidelity |<psi_exact | psi_MPS>|^2")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(h_vals, exact_e, "o-", color="#00e5ff", lw=2, label="Exact Thermodynamic E0/N")
    axes[1].plot(h_vals, tebd_e, "s--", color="#ffd740", lw=2, label="50-Qubit TEBD MPS (chi=16)")
    axes[1].set_title("50-Qubit 1D TFIM Ground-State Energy\n(Imaginary-Time TEBD on PyTorch)")
    axes[1].set_xlabel("Transverse Field h / J")
    axes[1].set_ylabel("Ground Energy per Site E0 / N")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    out_png = results_dir / "01_mps_fidelity_and_50q_tebd.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {out_png}")


if __name__ == "__main__":
    main()
