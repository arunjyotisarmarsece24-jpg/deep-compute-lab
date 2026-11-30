import torch

from astroq_neuro.quantum.zne_mitigator import (
    _evaluate_folded_qaoa,
    build_spacecraft_allocation_qubo,
    run_zne_mitigated_qaoa,
)


def test_unitary_folding_identity_at_zero_noise():
    prob = build_spacecraft_allocation_qubo(n_qubits=8, seed=7)
    gammas = torch.tensor([0.3, 0.5], dtype=torch.float32)
    betas = torch.tensor([0.4, 0.2], dtype=torch.float32)
    e1, _ = _evaluate_folded_qaoa(prob, gammas, betas, noise_rate=0.0, fold_factor=1, n_trajectories=1, device=torch.device("cpu"))
    e3, _ = _evaluate_folded_qaoa(prob, gammas, betas, noise_rate=0.0, fold_factor=3, n_trajectories=1, device=torch.device("cpu"))
    assert abs(e1 - e3) < 1e-4


def test_zne_and_snn_mitigate_radiation_noise():
    res = run_zne_mitigated_qaoa(
        n_qubits=12,
        p_layers=2,
        qaoa_steps=16,
        noise_rate=0.045,
        n_trajectories=12,
        seed=42,
    )
    assert res.ideal_approx_ratio > 0.75
    assert res.snn_approx_ratio >= res.unmitigated_approx_ratio - 0.02
    assert res.richardson_approx_ratio >= res.unmitigated_approx_ratio - 0.02
