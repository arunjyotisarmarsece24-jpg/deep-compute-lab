"""4-Bit INT4 & 16-Bit Q8.8 Model Weight Quantization for Spartan-7 FPGA Deployment.

Directly implements Instagram Post 1 ('Quantize Your Own Model — 4-bit quantization')
and extends deep-compute-lab's Q8.8 fixed-point RTL pipeline with INT4 compression
and Signal-to-Quantization-Noise Ratio (SQNR) / accuracy Pareto analysis.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class QuantizationReport:
    n_params: int
    fp32_kib: float
    q8_8_kib: float
    int4_kib: float
    compression_fp32_to_int4: float
    fp32_accuracy: float
    q8_8_accuracy: float
    int4_accuracy: float
    q8_8_sqnr_db: float
    int4_sqnr_db: float
    fits_spartan7_bram: bool


def quantize_q8_8(tensor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize floating-point weights to 16-bit signed Q8.8 integers and dequantized floats."""
    w = np.asarray(tensor, dtype=np.float64)
    q_int = np.clip(np.round(w * 256.0), -32768, 32767).astype(np.int16)
    return q_int, (q_int.astype(np.float64) / 256.0)


def quantize_int4(tensor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-tensor/channel 4-bit signed INT4 quantization in [-7, 7]."""
    w = np.asarray(tensor, dtype=np.float64)
    if w.ndim >= 2:
        # Per-output-channel symmetric scale for high fidelity
        axes = tuple(range(1, w.ndim))
        max_abs = np.max(np.abs(w), axis=axes, keepdims=True)
    else:
        max_abs = np.max(np.abs(w), keepdims=True)
    scales = np.maximum(max_abs / 7.0, 1e-8)
    q_int4 = np.clip(np.round(w / scales), -7, 7).astype(np.int8)
    return q_int4, scales


def dequantize_int4(q_int4: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q_int4.astype(np.float64) * scales


def _sqnr_db(orig: np.ndarray, recon: np.ndarray) -> float:
    sig = float(np.sum(orig ** 2))
    err = float(np.sum((orig - recon) ** 2))
    if err < 1e-15:
        return 80.0
    return float(10.0 * np.log10(max(sig, 1e-12) / err))


def evaluate_quantized_detector(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> QuantizationReport:
    """Compare FP32 vs Q8.8 (16-bit) vs INT4 (4-bit) accuracy, SQNR, and FPGA BRAM fit."""
    model.eval()
    x_t = torch.tensor(X_test, dtype=torch.float32)

    with torch.no_grad():
        fp32_acc = float(np.mean(torch.argmax(model(x_t), dim=-1).numpy() == y_test))

    model_q88 = copy.deepcopy(model)
    model_int4 = copy.deepcopy(model)

    orig_all, q88_all, int4_all = [], [], []
    n_params = 0

    with torch.no_grad():
        for (name, p_q88), (_, p_i4) in zip(model_q88.named_parameters(), model_int4.named_parameters()):
            arr = p_q88.detach().cpu().numpy()
            n_params += arr.size
            if p_q88.ndim >= 2:
                _, deq88 = quantize_q8_8(arr)
                qi4, sc4 = quantize_int4(arr)
                deq4 = dequantize_int4(qi4, sc4)
                p_q88.copy_(torch.tensor(deq88, dtype=p_q88.dtype))
                p_i4.copy_(torch.tensor(deq4, dtype=p_i4.dtype))
                orig_all.append(arr.ravel())
                q88_all.append(deq88.ravel())
                int4_all.append(deq4.ravel())

        q88_acc = float(np.mean(torch.argmax(model_q88(x_t), dim=-1).numpy() == y_test))
        int4_acc = float(np.mean(torch.argmax(model_int4(x_t), dim=-1).numpy() == y_test))

    orig_cat = np.concatenate(orig_all)
    q88_cat = np.concatenate(q88_all)
    int4_cat = np.concatenate(int4_all)

    fp32_kib = (n_params * 4.0) / 1024.0
    q88_kib = (n_params * 2.0) / 1024.0
    int4_kib = (n_params * 0.5) / 1024.0
    # Xilinx Spartan-7 XC7S50 has 2,700 Kb = 337.5 KiB BRAM
    fits_bram = q88_kib <= 337.5 and int4_kib <= 337.5

    return QuantizationReport(
        n_params=n_params,
        fp32_kib=fp32_kib,
        q8_8_kib=q88_kib,
        int4_kib=int4_kib,
        compression_fp32_to_int4=fp32_kib / max(int4_kib, 1e-6),
        fp32_accuracy=fp32_acc,
        q8_8_accuracy=q88_acc,
        int4_accuracy=int4_acc,
        q8_8_sqnr_db=_sqnr_db(orig_cat, q88_cat),
        int4_sqnr_db=_sqnr_db(orig_cat, int4_cat),
        fits_spartan7_bram=fits_bram,
    )
