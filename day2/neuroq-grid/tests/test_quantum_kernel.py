import numpy as np

from neuroq_grid.quantum.quantum_kernel import QuantumKernelClassifier, generate_grid_cyber_dataset


def test_quantum_kernel_psd_and_fdia_classification():
    X, y = generate_grid_cyber_dataset(n_samples=40, seed=42)
    X_tr, y_tr = X[:28], y[:28]
    X_te, y_te = X[28:], y[28:]

    qkc = QuantumKernelClassifier(n_qubits=4, reps=2, reg_lambda=0.05)
    K = qkc.compute_kernel_matrix(X_tr, X_tr)

    # Gram matrix must be symmetric, unit-diagonal, PSD
    assert np.allclose(K, K.T, atol=1e-6)
    assert np.allclose(np.diag(K), 1.0, atol=1e-6)
    eigvals = np.linalg.eigvalsh(K)
    assert np.min(eigvals) >= -1e-6

    qkc.fit(X_tr, y_tr)
    metrics = qkc.evaluate(X_te, y_te)
    assert metrics["accuracy"] >= 0.85
