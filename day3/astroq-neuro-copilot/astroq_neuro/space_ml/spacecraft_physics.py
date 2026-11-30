"""6-DOF Spacecraft Attitude, Reaction-Wheel & Power-Thermal Physics Simulator.

Generates realistic NASA SMAP / Curiosity-style multivariate telemetry streams and
labeled anomaly windows:
  0: nominal          - Healthy orbital attitude & 28V solar bus regulation
  1: wheel_drift      - Gradual reaction-wheel bearing friction drift (attitude ramp)
  2: cosmic_seu_spike - Solar particle Single-Event Upset spike + bus droop
  3: sensor_spoof     - Frozen/spoofed sensor channel inconsistent with dynamics
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


ANOMALY_CLASSES: Tuple[str, ...] = (
    "nominal",
    "wheel_drift",
    "cosmic_seu_spike",
    "sensor_spoof",
)

CHANNEL_NAMES: Tuple[str, ...] = (
    "wheel_rpm_err",
    "attitude_err_deg",
    "bus_voltage_v",
    "solar_flux_norm",
    "thermal_rad_c",
    "cosmic_rad_dose",
)


@dataclass
class SpacecraftState:
    t_sec: float
    attitude_err_deg: float
    attitude_rate_dps: float
    wheel_rpm_err: float
    bus_voltage_v: float
    solar_flux_norm: float
    thermal_rad_c: float
    cosmic_rad_dose: float
    active_fault: str
    safe_mode_triggered: bool

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.wheel_rpm_err / 100.0,
                self.attitude_err_deg / 5.0,
                (self.bus_voltage_v - 28.0) / 4.0,
                self.solar_flux_norm,
                (self.thermal_rad_c - 25.0) / 40.0,
                self.cosmic_rad_dose,
            ],
            dtype=np.float32,
        )


class SpacecraftTelemetrySimulator:
    """Continuous-time spacecraft attitude, reaction-wheel & power simulator."""

    def __init__(self, dt: float = 0.25, seed: int = 42):
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.t_sec = 0.0
        self.attitude_err = 0.04
        self.attitude_rate = 0.0
        self.wheel_rpm_err = 0.0
        self.bus_voltage = 28.0
        self.thermal_rad = 24.0
        self.cosmic_dose = 0.08
        self.active_fault = "nominal"
        self.fault_timer = 0.0
        self.spoof_frozen_val = 0.0
        self.drift_accum = 0.0

    def inject_fault(self, kind: str, duration_sec: float = 8.0) -> None:
        if kind not in ANOMALY_CLASSES:
            raise ValueError(f"Unknown fault kind '{kind}'")
        self.active_fault = kind
        self.fault_timer = duration_sec
        if kind == "sensor_spoof":
            self.spoof_frozen_val = self.attitude_err
        elif kind == "wheel_drift":
            self.drift_accum = 0.0

    def step(self, control_torque: float = 0.0, power_assist_v: float = 0.0) -> SpacecraftState:
        """Advance spacecraft physics by dt seconds with closed-loop control torque."""
        self.t_sec += self.dt
        if self.fault_timer > 0.0:
            self.fault_timer = max(0.0, self.fault_timer - self.dt)
            if self.fault_timer == 0.0:
                self.active_fault = "nominal"

        # Orbital solar illumination cycle
        solar_flux = 0.85 + 0.15 * np.sin(0.08 * self.t_sec)
        rad_base = 0.08 + 0.02 * self.rng.normal()

        disturbance_torque = 0.02 * np.sin(0.3 * self.t_sec) + 0.015 * self.rng.normal()
        bus_drop = 0.0

        if self.active_fault == "wheel_drift":
            self.drift_accum += 0.22 * self.dt
            disturbance_torque += 0.48 + self.drift_accum
        elif self.active_fault == "cosmic_seu_spike":
            rad_base = 0.82 + 0.12 * abs(self.rng.normal())
            bus_drop = 2.6 + 0.5 * abs(self.rng.normal())
            disturbance_torque += 0.35 * self.rng.normal()
        elif self.active_fault == "sensor_spoof":
            # Underlying physical wheel spins up due to spoofed bias while reported attitude freezes
            disturbance_torque += 0.55

        # Reaction wheel & rigid-body attitude dynamics (PD + NeuroQ control torque)
        kp, kd = 1.4, 0.9
        pd_ctrl = -kp * self.attitude_err - kd * self.attitude_rate
        net_accel = pd_ctrl + control_torque + disturbance_torque

        self.attitude_rate = 0.92 * self.attitude_rate + net_accel * self.dt
        self.attitude_err = self.attitude_err + self.attitude_rate * self.dt
        self.wheel_rpm_err = 0.85 * self.wheel_rpm_err + 18.0 * disturbance_torque - 12.0 * control_torque

        # 28V Power bus & radiator thermal equations
        target_v = 28.0 + 0.5 * (solar_flux - 0.85) - bus_drop + power_assist_v
        self.bus_voltage = 0.72 * self.bus_voltage + 0.28 * target_v + 0.03 * self.rng.normal()
        heat_load = 23.0 + 0.18 * abs(self.wheel_rpm_err) + 12.0 * max(0.0, rad_base - 0.2)
        self.thermal_rad = 0.90 * self.thermal_rad + 0.10 * heat_load + 0.05 * self.rng.normal()
        self.cosmic_dose = float(np.clip(rad_base, 0.01, 1.25))

        reported_att = (
            self.spoof_frozen_val + 0.0005 * self.rng.normal()
            if self.active_fault == "sensor_spoof"
            else self.attitude_err + 0.01 * self.rng.normal()
        )
        safe_mode = bool(abs(self.attitude_err) > 2.5 or self.bus_voltage < 24.5)

        return SpacecraftState(
            t_sec=float(self.t_sec),
            attitude_err_deg=float(reported_att),
            attitude_rate_dps=float(self.attitude_rate),
            wheel_rpm_err=float(self.wheel_rpm_err),
            bus_voltage_v=float(self.bus_voltage),
            solar_flux_norm=float(solar_flux),
            thermal_rad_c=float(self.thermal_rad),
            cosmic_rad_dose=float(self.cosmic_dose),
            active_fault=self.active_fault,
            safe_mode_triggered=safe_mode,
        )


def generate_spacecraft_telemetry_dataset(
    n_per_class: int = 90,
    window_len: int = 32,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate labeled multivariate spacecraft windows (N, window_len, 6) across 4 classes."""
    rng = np.random.default_rng(seed)
    xs: List[np.ndarray] = []
    ys: List[int] = []

    for cls_idx, cls_name in enumerate(ANOMALY_CLASSES):
        for sample_i in range(n_per_class):
            sim = SpacecraftTelemetrySimulator(dt=0.25, seed=seed + cls_idx * 1000 + sample_i)
            # Warmup nominal orbit
            for _ in range(8):
                sim.step()
            if cls_name != "nominal":
                onset = int(rng.integers(4, 14))
                seq = []
                for step_i in range(window_len):
                    if step_i == onset:
                        sim.inject_fault(cls_name, duration_sec=10.0)
                    st = sim.step()
                    seq.append(st.to_vector())
            else:
                seq = [sim.step().to_vector() for _ in range(window_len)]
            xs.append(np.stack(seq, axis=0))
            ys.append(cls_idx)

    X = np.stack(xs, axis=0).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]
