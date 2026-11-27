import numpy as np

from neuroq_grid.quantum.open_quantum_noise import (
    OpenQuantumDensitySimulator,
    amplitude_damping_kraus,
    depolarizing_kraus,
    phase_damping_kraus,
)


def test_kraus_completeness_and_trace_preservation():
    for ops in (depolarizing_kraus(0.15), amplitude_damping_kraus(0.25), phase_damping_kraus(0.3)):
        ident = sum(k.conj().T @ k for k in ops)
        assert np.allclose(ident, np.eye(2), atol=1e-12)

    sim = OpenQuantumDensitySimulator(n_qubits=3)
    sim.apply_h(0)
    sim.apply_rzz(0, 1, 0.8)
    sim.apply_global_noise(p_depol=0.08, gamma_t1=0.05, lam_t2=0.07)

    assert abs(np.real(np.trace(sim.rho)) - 1.0) < 1e-10
    assert sim.purity() < 1.0
    assert sim.von_neumann_entropy() > 0.0
