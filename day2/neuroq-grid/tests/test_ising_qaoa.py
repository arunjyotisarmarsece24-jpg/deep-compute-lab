import numpy as np

from neuroq_grid.physics.ieee14_grid import IEEE14GridSimulator, build_scenario
from neuroq_grid.quantum.ising_qaoa import QAOASolver, build_grid_ising_problem


def test_ising_spectrum_matches_qubo_and_qaoa_converges():
    sim = IEEE14GridSimulator()
    scen = build_scenario("ai_surge_cascade")
    rng = np.random.default_rng(42)
    for _ in range(120):
        snap = sim.step(scen, rng=rng)

    prob = build_grid_ising_problem(sim, snap)
    assert prob.n_qubits == 10
    assert prob.diag_energies.shape == (1024,)

    # Verify exact algebraic parity for the optimal bitstring between QUBO and Ising
    x_opt = prob.exact_opt_bitstring.astype(np.float64)
    # Recompute QUBO directly from x^T Q x + const
    qubo_const = prob.offset - (
        0.5 * np.sum(np.diag(prob.qubo_Q))
        + 0.25 * np.sum(np.triu(prob.qubo_Q, k=1))
    )
    e_qubo = float(x_opt @ prob.qubo_Q @ x_opt + qubo_const)
    assert abs(e_qubo - prob.exact_min_energy) < 1e-8

    solver = QAOASolver(n_layers=3, lr=0.10)
    res = solver.solve(prob, steps=35, seed=7)
    assert res.approx_ratio > 0.75
    assert res.energy_history[-1] <= res.energy_history[0]
