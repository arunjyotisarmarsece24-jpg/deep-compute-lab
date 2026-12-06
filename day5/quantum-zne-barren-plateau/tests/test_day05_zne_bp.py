"""Tests for Deep Compute Lab Day 05: ZNE & Barren Plateau Variance Scaling."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

DAY5_FILE = Path(__file__).resolve().parent.parent / "run_day5.py"


def _load_day5():
    spec = importlib.util.spec_from_file_location("run_day5", DAY5_FILE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_richardson_zne_reduces_noise_bias() -> None:
    mod = _load_day5()
    zne = mod.richardson_zne_audit()
    assert abs(zne["noisy_c5"]) < abs(zne["noisy_c3"]) < abs(zne["raw_c1"]) < abs(zne["exact"])
    assert zne["lin_err"] < zne["raw_err"]
    assert zne["quad_err"] < zne["lin_err"]
    assert zne["quad_err"] < 0.045


def test_barren_plateau_global_decays_faster_than_local() -> None:
    mod = _load_day5()
    bp = mod.barren_plateau_variance_scaling(qubit_counts=(2, 4, 6), n_samples=24)
    g_vars = bp["global_var"]
    l_vars = bp["local_var"]
    # Global gradient variance decays exponentially faster than local cost
    assert g_vars[-1] < g_vars[0] * 0.25
    assert l_vars[-1] > g_vars[-1]
