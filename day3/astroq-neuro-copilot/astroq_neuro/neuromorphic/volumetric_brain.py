"""3D Volumetric Cortical Slice Brain & Spiking Region Activation Engine.

Inspired by interactive 2D-MRI-to-3D-brain reconstruction & region tracking:
  - Builds a 6-slice 2D anatomical brain volume (24x24 per axial slice) inside an
    explodable 3D cranial/spacecraft wireframe shell.
  - Simulates 48 Leaky Integrate-and-Fire (LIF) neurons across 4 functional brain regions:
      0: sensory_cortex      (Reaction-wheel & attitude telemetry encoder)
      1: radiation_amygdala  (Cosmic radiation & bus-stress alarm region)
      2: quantum_prefrontal  (QAOA phase-steering & ZNE error-mitigation planner)
      3: motor_thruster      (Corrective attitude torque & power-bus stabilizer)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


BRAIN_REGIONS: Tuple[str, ...] = (
    "sensory_cortex",
    "radiation_amygdala",
    "quantum_prefrontal",
    "motor_thruster",
)

REGION_COLORS: Dict[str, str] = {
    "sensory_cortex": "#00e5ff",
    "radiation_amygdala": "#ff2e93",
    "quantum_prefrontal": "#a855f7",
    "motor_thruster": "#39ff14",
}


@dataclass
class VolumetricBrainSnapshot:
    t_sec: float
    slices_2d: np.ndarray          # (6, 24, 24) anatomical + live activation intensity
    brain_mask: np.ndarray         # (6, 24, 24) boolean cortical tissue mask
    region_activations: Dict[str, float]
    v_mem: np.ndarray              # (48,) membrane potentials
    spikes: np.ndarray             # (48,) binary spikes
    voxel_points: List[Dict[str, float]]  # 3D cortical nodes for interactive Web/3D render


class VolumetricBrainEngine:
    """Reconstructs 3D brain activation from 6 axial 2D MRI-style slices driven by LIF spikes."""

    def __init__(self, n_slices: int = 6, grid_size: int = 24, seed: int = 42):
        self.n_slices = n_slices
        self.grid_size = grid_size
        self.n_regions = len(BRAIN_REGIONS)
        self.neurons_per_region = 12
        self.n_neurons = self.n_regions * self.neurons_per_region
        self.rng = np.random.default_rng(seed)

        self.v_rest = -70.0
        self.v_reset = -75.0
        self.v_thresh = -52.0
        self.leak = 0.88
        self.v_mem = np.full(self.n_neurons, self.v_rest, dtype=np.float32)
        self.region_rates = np.zeros(self.n_regions, dtype=np.float32)

        self._build_anatomical_atlas()

    def _build_anatomical_atlas(self) -> None:
        """Build 6 axial 2D MRI-style slices (brain lobes, fissure, ventricles, region kernels)."""
        S, G = self.n_slices, self.grid_size
        yy, xx = np.mgrid[0:G, 0:G]
        nx = (xx - (G - 1) / 2.0) / (G / 2.0)  # [-1, 1] left-right
        ny = (yy - (G - 1) / 2.0) / (G / 2.0)  # [-1, 1] posterior-anterior

        self.brain_mask = np.zeros((S, G, G), dtype=bool)
        self.anatomy_base = np.zeros((S, G, G), dtype=np.float32)
        self.region_kernels = np.zeros((self.n_regions, S, G, G), dtype=np.float32)

        # Region centers in normalized (nx, ny, nz) brain space
        centers = {
            0: (0.0, -0.45, -0.25),   # sensory_cortex (posterior)
            1: (0.28, -0.05, -0.45),  # radiation_amygdala (deep limbic)
            2: (0.0, 0.48, 0.15),     # quantum_prefrontal (anterior frontal)
            3: (-0.25, 0.05, 0.55),   # motor_thruster (superior motor)
        }

        for s_idx in range(S):
            nz = -0.75 + 1.5 * (s_idx / max(1, S - 1))
            # Ellipsoid radius shrinks near top/bottom slices
            z_scale = max(0.45, math_sqrt := np.sqrt(max(0.15, 1.0 - 0.65 * (nz ** 2))))
            rx = 0.78 * z_scale
            ry = 0.90 * z_scale
            ell = (nx / rx) ** 2 + (ny / ry) ** 2
            # Longitudinal fissure notch separating left & right hemispheres
            fissure = (np.abs(nx) < 0.065) & (np.abs(ny) < 0.85 * ry)
            mask = (ell <= 1.0) & (~fissure)
            self.brain_mask[s_idx] = mask

            # MRI-style cortical gray/white matter intensity
            rim = np.exp(-((np.sqrt(np.maximum(ell, 1e-6)) - 0.82) ** 2) / 0.04)
            core = 0.45 * np.exp(-ell / 0.45)
            anat = (0.35 + 0.45 * rim + core) * mask.astype(np.float32)
            self.anatomy_base[s_idx] = anat

            for r_idx, (cx, cy, cz) in centers.items():
                # Mirror bilaterally for cortex/motor symmetry
                d2_a = (nx - cx) ** 2 + (ny - cy) ** 2 + (nz - cz) ** 2
                d2_b = (nx + cx) ** 2 + (ny - cy) ** 2 + (nz - cz) ** 2
                k = 0.5 * (np.exp(-d2_a / 0.16) + np.exp(-d2_b / 0.16))
                self.region_kernels[r_idx, s_idx] = k * mask.astype(np.float32)

        # Precompute sampled 3D cortical voxel points for fast interactive rendering
        self._voxel_coords: List[Tuple[int, int, int, float, float, float, int]] = []
        for s_idx in range(S):
            nz = -0.75 + 1.5 * (s_idx / max(1, S - 1))
            for y_idx in range(0, G, 2):
                for x_idx in range(0, G, 2):
                    if self.brain_mask[s_idx, y_idx, x_idx]:
                        dom_reg = int(np.argmax(self.region_kernels[:, s_idx, y_idx, x_idx]))
                        self._voxel_coords.append(
                            (s_idx, y_idx, x_idx, float(nx[y_idx, x_idx]), float(ny[y_idx, x_idx]), float(nz), dom_reg)
                        )

    def step(
        self,
        t_sec: float,
        telemetry_vec: np.ndarray,
        cosmic_rad: float,
        zne_gain: float,
        control_effort: float,
    ) -> VolumetricBrainSnapshot:
        """Drive 48 LIF neurons from live spacecraft state & project spikes onto 3D MRI slices."""
        att_mag = float(abs(telemetry_vec[1]))
        wheel_mag = float(abs(telemetry_vec[0]))
        bus_err = float(abs(telemetry_vec[2]))

        # Compute drive currents per functional brain region
        drives = np.array(
            [
                3.5 + 14.0 * (att_mag + 0.6 * wheel_mag),          # sensory_cortex
                2.5 + 18.0 * max(0.0, cosmic_rad - 0.12) + 8.0 * bus_err,  # radiation_amygdala
                3.8 + 11.0 * zne_gain + 6.0 * att_mag,             # quantum_prefrontal
                3.2 + 13.0 * min(1.5, abs(control_effort) + att_mag),  # motor_thruster
            ],
            dtype=np.float32,
        )

        # Update 48 LIF neurons (12 per region with heterogeneous noise)
        i_syn = np.repeat(drives, self.neurons_per_region) + self.rng.normal(0.0, 1.4, self.n_neurons).astype(np.float32)
        v_next = self.v_rest + self.leak * (self.v_mem - self.v_rest) + i_syn
        spikes = (v_next >= self.v_thresh).astype(np.float32)
        self.v_mem = np.where(spikes > 0.5, self.v_reset, np.clip(v_next, -85.0, -45.0))

        inst_rates = spikes.reshape(self.n_regions, self.neurons_per_region).mean(axis=1)
        self.region_rates = 0.72 * self.region_rates + 0.28 * inst_rates
        # Ensure readable dynamic range [0.05, 1.0]
        norm_act = np.clip(self.region_rates * 1.85 + 0.06 * drives / 15.0, 0.04, 1.0)

        # Reconstruct 6 axial 2D MRI-style activation slices
        slices = self.anatomy_base.copy()
        for r_idx in range(self.n_regions):
            slices += float(norm_act[r_idx]) * 1.25 * self.region_kernels[r_idx]
        slices = np.clip(slices, 0.0, 1.5)

        voxel_points = []
        for s_idx, y_idx, x_idx, vx, vy, vz, dom_reg in self._voxel_coords:
            act_val = float(slices[s_idx, y_idx, x_idx])
            voxel_points.append(
                {
                    "x": vx,
                    "y": vy,
                    "z": vz,
                    "slice": float(s_idx),
                    "region": float(dom_reg),
                    "intensity": act_val,
                }
            )

        reg_dict = {BRAIN_REGIONS[i]: float(norm_act[i]) for i in range(self.n_regions)}
        return VolumetricBrainSnapshot(
            t_sec=float(t_sec),
            slices_2d=slices,
            brain_mask=self.brain_mask,
            region_activations=reg_dict,
            v_mem=self.v_mem.copy(),
            spikes=spikes,
            voxel_points=voxel_points,
        )
