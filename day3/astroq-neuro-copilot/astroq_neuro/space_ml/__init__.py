"""Deep-space spacecraft telemetry physics, NASA-style anomalies, and tiny ML + Quantum detectors."""

from astroq_neuro.space_ml.anomaly_detector import (
    DetectorBenchmarkResult,
    SpacecraftQuantumKernelAudit,
    TinySpacecraft1DCNN_SNN,
    benchmark_tiny_vs_heavy_detector,
)
from astroq_neuro.space_ml.spacecraft_physics import (
    ANOMALY_CLASSES,
    SpacecraftState,
    SpacecraftTelemetrySimulator,
    generate_spacecraft_telemetry_dataset,
)

__all__ = [
    "ANOMALY_CLASSES",
    "DetectorBenchmarkResult",
    "SpacecraftQuantumKernelAudit",
    "SpacecraftState",
    "SpacecraftTelemetrySimulator",
    "TinySpacecraft1DCNN_SNN",
    "benchmark_tiny_vs_heavy_detector",
    "generate_spacecraft_telemetry_dataset",
]
