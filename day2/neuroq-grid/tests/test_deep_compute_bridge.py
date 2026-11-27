import numpy as np

from neuroq_grid.bridges.deep_compute_bridge import (
    export_ising_to_deep_compute_spin_op,
    export_snn_weights_q8_8,
    quantize_q8_8,
)
from neuroq_grid.physics.ieee14_grid import IEEE14GridSimulator, build_scenario
from neuroq_grid.quantum.ising_qaoa import build_grid_ising_problem


def test_q8_8_quantization_and_spin_operator_export():
    assert quantize_q8_8(1.0) == 256
    assert quantize_q8_8(-0.5) == -128

    w = np.array([[0.5, -0.25], [1.0, -1.0]])
    q_exp = export_snn_weights_q8_8(w)
    assert q_exp["int_values"] == [128, -64, 256, -256]
    assert q_exp["verilog_mem_hex"] == ["0080", "FFC0", "0100", "FF00"]

    sim = IEEE14GridSimulator()
    scen = build_scenario("ai_surge_cascade")
    snap = sim.step(scen)
    prob = build_grid_ising_problem(sim, snap)
    spin_exp = export_ising_to_deep_compute_spin_op(prob)
    assert spin_exp["n_qubits"] == 10
    assert spin_exp["term_count"] > 10
