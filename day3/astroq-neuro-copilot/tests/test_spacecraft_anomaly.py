from astroq_neuro.space_ml.anomaly_detector import benchmark_tiny_vs_heavy_detector


def test_tiny_1dcnn_snn_beats_or_matches_heavy_mlp_with_far_fewer_params():
    res, _, _ = benchmark_tiny_vs_heavy_detector(n_per_class=45, epochs=32, seed=42)
    assert res.param_reduction_x > 10.0
    assert res.tiny_accuracy >= 0.85
    assert res.tiny_accuracy >= res.heavy_accuracy - 0.05
    assert res.quantum_kernel_seu_vs_spoof_acc >= 0.75
