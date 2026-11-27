import numpy as np

from neuroq_grid.physics.ieee14_grid import IEEE14GridSimulator, build_scenario


def test_ieee14_equilibrium_remains_stable():
    sim = IEEE14GridSimulator()
    scen = build_scenario("ai_surge_cascade")
    scen.fault_time_s = 100.0  # No fault triggered
    scen.duration_s = 0.5
    rng = np.random.default_rng(1)
    for _ in range(50):
        snap = sim.step(scen, rng=rng)
    assert snap.max_freq_dev_hz < 0.05
    assert snap.active_trips == 0
    assert not snap.blackout_flag


def test_ai_surge_causes_severe_stress_or_blackout():
    sim = IEEE14GridSimulator()
    scen = build_scenario("ai_surge_cascade")
    rng = np.random.default_rng(42)
    n_steps = int(scen.duration_s / scen.dt_s)
    max_dev = 0.0
    for _ in range(n_steps):
        snap = sim.step(scen, rng=rng)
        max_dev = max(max_dev, snap.max_freq_dev_hz)
    assert max_dev > 0.35
    assert snap.active_trips >= 1
