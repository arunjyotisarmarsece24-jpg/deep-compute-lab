"""Tests for Deep Compute Lab Day 04: High-Bond-Dimension MPS & 50-Qubit TEBD."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

DAY4_DIR = Path(__file__).resolve().parent.parent
if str(DAY4_DIR) not in sys.path:
    sys.path.insert(0, str(DAY4_DIR))

from mps_engine import (
    ExactStatevectorRef,
    MatrixProductState,
    gate_cnot,
    gate_h,
    gate_rx,
    gate_ry,
    run_tfim_tebd_50q,
)


def test_mps_matches_exact_statevector_with_nonlocal_gates() -> None:
    dev = torch.device("cpu")
    n = 6
    mps = MatrixProductState(n, max_bond_dim=32, device=dev)
    ref = ExactStatevectorRef(n, device=dev)

    ops_1q = [(0, gate_h(dev)), (2, gate_ry(0.9, dev)), (5, gate_rx(1.3, dev))]
    for q, g in ops_1q:
        mps.apply_1q(g, q)
        ref.apply_1q(g, q)

    cnot = gate_cnot(dev)
    for q1, q2 in [(0, 4), (4, 1), (1, 5)]:
        mps.apply_2q(cnot, q1, q2)
        ref.apply_2q(cnot, q1, q2)

    psi_mps = mps.to_statevector()
    psi_mps = psi_mps / torch.linalg.norm(psi_mps)
    fidelity = float((torch.vdot(ref.state, psi_mps).abs() ** 2).item())
    assert fidelity > 0.999999


def test_50_qubit_ghz_entanglement_and_correlations() -> None:
    dev = torch.device("cpu")
    mps = MatrixProductState(50, max_bond_dim=8, device=dev)
    mps.apply_1q(gate_h(dev), 0)
    cnot = gate_cnot(dev)
    for q in range(49):
        mps.apply_2q_adjacent(cnot, q)

    assert abs(mps.expectation_2q_zz(0, 49) - 1.0) < 1e-6
    assert abs(mps.entanglement_entropy(24) - 1.0) < 1e-5
    assert max(mps.bond_dims) == 2


def test_50_qubit_tfim_tebd_ground_state_energy() -> None:
    dev = torch.device("cpu")
    res = run_tfim_tebd_50q(num_qubits=50, J=1.0, h=0.5, max_bond_dim=16, steps=25, dtau=0.08, device=dev)
    # Open boundaries have 49 ZZ bonds vs 50 in infinite chain -> small O(1/N) ~ 0.02 gap
    assert abs(res["tebd_energy_per_site"] - res["exact_thermodynamic_e_per_site"]) < 0.04
    assert res["midchain_entropy_bits"] > 0.01


def test_day4_web_dashboard_endpoints() -> None:
    from web_dashboard.app import create_app

    app = create_app()
    client = app.test_client()
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"deep-compute-lab Day 04" in r_home.data
    assert b'+"\\n"' in r_home.data or b'\\n"' in r_home.data

    r_ghz = client.post("/api/run/ghz")
    assert r_ghz.status_code == 200
    assert abs(r_ghz.get_json()["zz_0_49"] - 1.0) < 1e-6

    r_tebd = client.post(
        "/api/run/tebd",
        json={"num_qubits": 12, "h": 0.5, "max_bond_dim": 8, "steps": 6},
    )
    assert r_tebd.status_code == 200
    d = r_tebd.get_json()
    assert len(d["energy_curve"]) == 6
    assert len(d["bond_entropies"]) > 0
