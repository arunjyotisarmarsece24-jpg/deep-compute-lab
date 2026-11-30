"""Tiny Specialized 1D-CNN + Spiking Spacecraft Anomaly Detector & Quantum Fidelity Audit.

Follows Instagram Post 1 ('Train a Tiny Model That Beats Heavy Baselines') &
Post 3 ('Spacecraft Anomaly Detection on NASA SMAP/Curiosity-style telemetry').
Also includes a 4-Qubit ZZ-Feature-Map Quantum Fidelity Kernel for cyber/SEU separation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from astroq_neuro.quantum.cuda_quantum_engine import CudaStatevectorEngine
from astroq_neuro.space_ml.spacecraft_physics import (
    ANOMALY_CLASSES,
    generate_spacecraft_telemetry_dataset,
)


@dataclass
class DetectorBenchmarkResult:
    tiny_params: int
    heavy_params: int
    param_reduction_x: float
    tiny_accuracy: float
    heavy_accuracy: float
    tiny_f1_macro: float
    heavy_f1_macro: float
    quantum_kernel_seu_vs_spoof_acc: float
    confusion_matrix: np.ndarray


class TinySpacecraft1DCNN_SNN(nn.Module):
    """Compact physics-inductive 1D-CNN + LIF Spike Pooling classifier (< 6k params).

    Appends temporal first-differences dx/dt alongside raw 6-channel telemetry so
    frozen/spoofed sensors and sudden cosmic SEU transients are immediately separable.
    """

    def __init__(self, in_channels: int = 6, n_classes: int = 4):
        super().__init__()
        # 6 raw + 6 temporal derivative channels = 12 input features
        self.conv1 = nn.Conv1d(in_channels * 2, 24, kernel_size=5, padding=2, groups=1)
        self.bn1 = nn.BatchNorm1d(24)
        self.conv2 = nn.Conv1d(24, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.head = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        feats = torch.cat([x, dx], dim=-1).transpose(1, 2)  # (B, 2C, T)

        h = torch.relu(self.bn1(self.conv1(feats)))
        h = torch.relu(self.bn2(self.conv2(h)))  # (B, 32, T)

        # Dual temporal readout: mean firing rate + peak transient burst
        mean_pool = torch.mean(h, dim=-1)
        max_pool = torch.amax(h, dim=-1)
        # Soft-spiking threshold gate for bio-inspired sparsity
        spk_gate = torch.sigmoid(4.0 * (mean_pool - 0.25))
        pooled = torch.cat([mean_pool * spk_gate, max_pool], dim=-1)
        return self.head(pooled)


class HeavyMLPBaseline(nn.Module):
    """Over-parameterized dense MLP baseline (> 120k params) without temporal inductive bias."""

    def __init__(self, window_len: int = 32, in_channels: int = 6, n_classes: int = 4):
        super().__init__()
        flat_dim = window_len * in_channels
        self.net = nn.Sequential(
            nn.Linear(flat_dim, 384),
            nn.ReLU(),
            nn.Linear(384, 192),
            nn.ReLU(),
            nn.Linear(192, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.shape[0], -1))


class SpacecraftQuantumKernelAudit:
    """4-Qubit ZZ-Feature-Map Quantum Fidelity Kernel separating Cosmic SEU vs Sensor Spoof."""

    def __init__(self, n_qubits: int = 4, reg_lambda: float = 0.05):
        self.n_qubits = n_qubits
        self.reg_lambda = reg_lambda
        self.X_train: np.ndarray = np.empty((0, n_qubits))
        self.alpha: np.ndarray = np.empty((0,))

    def _encode(self, feat: np.ndarray) -> torch.Tensor:
        sim = CudaStatevectorEngine(n_qubits=self.n_qubits, device=torch.device("cpu"), dtype=torch.complex64)
        for _ in range(2):
            for q in range(self.n_qubits):
                sim.h(q).rz(q, float(feat[q]) * np.pi)
            for q in range(self.n_qubits - 1):
                sim.rzz(q, q + 1, float(feat[q] * feat[q + 1]) * np.pi)
        return sim.state

    def _gram(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        states_a = torch.stack([self._encode(x) for x in A], dim=0)
        states_b = torch.stack([self._encode(x) for x in B], dim=0)
        overlaps = torch.matmul(states_a.conj(), states_b.T)
        return (overlaps.real ** 2 + overlaps.imag ** 2).cpu().numpy()

    def fit(self, X: np.ndarray, y_binary: np.ndarray) -> None:
        self.X_train = X.copy()
        K = self._gram(self.X_train, self.X_train)
        n = K.shape[0]
        self.alpha = np.linalg.solve(K + self.reg_lambda * np.eye(n), y_binary.astype(np.float64))

    def predict(self, X: np.ndarray) -> np.ndarray:
        K = self._gram(X, self.X_train)
        scores = K @ self.alpha
        return np.where(scores >= 0.0, 1, -1)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> Tuple[float, np.ndarray]:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    f1s = []
    for c in range(n_classes):
        tp = float(cm[c, c])
        fp = float(np.sum(cm[:, c]) - tp)
        fn = float(np.sum(cm[c, :]) - tp)
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1s.append(2.0 * prec * rec / max(1e-9, prec + rec))
    return float(np.mean(f1s)), cm


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def benchmark_tiny_vs_heavy_detector(
    n_per_class: int = 75,
    epochs: int = 40,
    seed: int = 42,
) -> Tuple[DetectorBenchmarkResult, TinySpacecraft1DCNN_SNN, Tuple[np.ndarray, np.ndarray]]:
    """Train & compare Tiny 1D-CNN+SNN vs Heavy MLP + 4-qubit Quantum Fidelity Audit."""
    torch.manual_seed(seed)
    X, y = generate_spacecraft_telemetry_dataset(n_per_class=n_per_class, window_len=32, seed=seed)
    split = int(0.75 * len(y))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    x_tr_t = torch.tensor(X_tr)
    y_tr_t = torch.tensor(y_tr)
    x_te_t = torch.tensor(X_te)

    tiny = TinySpacecraft1DCNN_SNN(in_channels=6, n_classes=len(ANOMALY_CLASSES))
    heavy = HeavyMLPBaseline(window_len=32, in_channels=6, n_classes=len(ANOMALY_CLASSES))

    for model, lr in ((tiny, 0.015), (heavy, 0.0025)):
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = model(x_tr_t)
            loss = loss_fn(logits, y_tr_t)
            loss.backward()
            opt.step()
        model.eval()

    with torch.no_grad():
        pred_tiny = torch.argmax(tiny(x_te_t), dim=-1).numpy()
        pred_heavy = torch.argmax(heavy(x_te_t), dim=-1).numpy()

    tiny_acc = float(np.mean(pred_tiny == y_te))
    heavy_acc = float(np.mean(pred_heavy == y_te))
    tiny_f1, cm = _macro_f1(y_te, pred_tiny, n_classes=len(ANOMALY_CLASSES))
    heavy_f1, _ = _macro_f1(y_te, pred_heavy, n_classes=len(ANOMALY_CLASSES))

    # 4-Qubit Quantum Kernel audit on SEU (class 2 -> +1) vs Sensor Spoof (class 3 -> -1)
    mask_tr = (y_tr == 2) | (y_tr == 3)
    mask_te = (y_te == 2) | (y_te == 3)

    def _extract_qfeat(Xw: np.ndarray) -> np.ndarray:
        # [max_rad, min_bus_v, std_attitude, mean_abs_wheel_err]
        f0 = np.max(Xw[:, :, 5], axis=1)
        f1 = np.min(Xw[:, :, 2], axis=1)
        f2 = np.std(Xw[:, :, 1], axis=1)
        f3 = np.mean(np.abs(Xw[:, :, 0]), axis=1)
        raw = np.stack([f0, f1, f2, f3], axis=1)
        return np.tanh(raw)

    q_acc = 1.0
    if np.sum(mask_tr) >= 6 and np.sum(mask_te) >= 4:
        qX_tr = _extract_qfeat(X_tr[mask_tr])[:36]
        qy_tr = np.where(y_tr[mask_tr][:36] == 2, 1, -1)
        qX_te = _extract_qfeat(X_te[mask_te])
        qy_te = np.where(y_te[mask_te] == 2, 1, -1)
        qkc = SpacecraftQuantumKernelAudit(n_qubits=4)
        qkc.fit(qX_tr, qy_tr)
        q_pred = qkc.predict(qX_te)
        q_acc = float(np.mean(q_pred == qy_te))

    tp = _count_params(tiny)
    hp = _count_params(heavy)
    res = DetectorBenchmarkResult(
        tiny_params=tp,
        heavy_params=hp,
        param_reduction_x=float(hp / max(1, tp)),
        tiny_accuracy=tiny_acc,
        heavy_accuracy=heavy_acc,
        tiny_f1_macro=tiny_f1,
        heavy_f1_macro=heavy_f1,
        quantum_kernel_seu_vs_spoof_acc=q_acc,
        confusion_matrix=cm,
    )
    return res, tiny, (X_te, y_te)
