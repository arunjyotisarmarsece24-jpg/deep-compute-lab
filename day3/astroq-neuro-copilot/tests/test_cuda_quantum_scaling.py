import torch

from astroq_neuro.quantum.cuda_quantum_engine import (
    CudaStatevectorEngine,
    MPSQuantumEngine,
    benchmark_cuda_vs_cpu,
    check_vram_guard,
)


def test_vram_guard_protects_excessive_qubits():
    ok = check_vram_guard(16, prefer_cuda=torch.cuda.is_available())
    assert ok.fits is True
    too_big = check_vram_guard(38, prefer_cuda=torch.cuda.is_available())
    assert too_big.fits is False


def test_cuda_and_mps_40_qubit_ghz_exact():
    # 16-qubit statevector GHZ on CUDA (if available) or CPU
    sim = CudaStatevectorEngine(n_qubits=14)
    sim.h(0)
    for q in range(13):
        sim.cnot(q, q + 1)
    probs = sim.probabilities().cpu()
    assert abs(float(probs[0].item()) - 0.5) < 1e-5
    assert abs(float(probs[-1].item()) - 0.5) < 1e-5

    # 40-qubit Matrix Product State tensor-network GHZ
    mps = MPSQuantumEngine(n_qubits=40, max_bond_dim=16)
    ent = mps.prepare_ghz()
    stats = mps.estimate_ghz_fidelity_stats()
    assert abs(ent - 1.0) < 1e-4
    assert abs(stats["ghz_fidelity"] - 1.0) < 1e-4
    assert mps.max_bond_dimension() == 2


def test_cuda_benchmark_runs_cleanly():
    pts = benchmark_cuda_vs_cpu(qubit_counts=(10, 14), mps_qubits=24)
    assert len(pts) == 2
    assert pts[0].cpu_ms > 0.0
    assert pts[-1].mps_40q_ms is not None
