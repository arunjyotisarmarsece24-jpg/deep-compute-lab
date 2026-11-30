"""3D Volumetric Cortical MRI-Slice Brain & Spiking Region Activation Engine.

Reconstructs a 3D volumetric brain from 6 high-resolution axial T1-weighted MRI-style
slices (cortical gyri/sulci folds, skull rim, corpus callosum, butterfly lateral ventricles)
inside an explodable 3D cranial shell, driven in real time by 48 Leaky Integrate-and-Fire
(LIF) spiking neurons across 4 functional cortical regions:
  0: sensory_cortex      (Reaction-wheel & attitude telemetry encoder)
  1: radiation_amygdala  (Cosmic radiation & Day-2 grid stress alarm region)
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
    slices_2d: np.ndarray          # (S, G, G) T1 MRI anatomy + functional activation
    mri_anatomy: np.ndarray        # (S, G, G) pure grayscale T1 MRI anatomical slices [0..1]
    activation_2d: np.ndarray      # (S, G, G) live neural fMRI activation overlay [0..1]
    brain_mask: np.ndarray         # (S, G, G) boolean cortical tissue mask
    region_activations: Dict[str, float]
    v_mem: np.ndarray              # (48,) membrane potentials (mV)
    spikes: np.ndarray             # (48,) binary spikes
    voxel_points: List[Dict[str, float]]  # 3D cortical + skull nodes for interactive 3D render


class VolumetricBrainEngine:
    """Reconstructs 3D cortical brain & fMRI activation from 6 axial T1 MRI slices."""

    def __init__(self, n_slices: int = 6, grid_size: int = 48, seed: int = 42):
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
        """Build 6 realistic axial T1 MRI slices (skull, gyri/sulci, white matter, ventricles)."""
        S, G = self.n_slices, self.grid_size
        yy, xx = np.mgrid[0:G, 0:G]
        nx = (xx - (G - 1) / 2.0) / (G / 2.0)
        ny = (yy - (G - 1) / 2.0) / (G / 2.0)
        theta = np.arctan2(ny, nx)

        self.brain_mask = np.zeros((S, G, G), dtype=bool)
        self.anatomy_base = np.zeros((S, G, G), dtype=np.float32)
        self.region_kernels = np.zeros((self.n_regions, S, G, G), dtype=np.float32)

        centers = {
            0: (0.28, -0.44, -0.20),  # sensory_cortex (posterior temporal/parietal)
            1: (0.20, -0.04, -0.42),  # radiation_amygdala (deep limbic)
            2: (0.22, 0.46, 0.15),    # quantum_prefrontal (anterior frontal lobes)
            3: (0.26, 0.06, 0.52),    # motor_thruster (superior motor strip)
        }

        for s_idx in range(S):
            nz = -0.75 + 1.5 * (s_idx / max(1, S - 1))
            z_scale = float(max(0.48, np.sqrt(max(0.18, 1.0 - 0.62 * (nz ** 2)))))
            rx = 0.74 * z_scale
            ry = 0.88 * z_scale

            # Organic cortical folding (gyri & sulci modulation around perimeter)
            gyri_mod = 1.0 + 0.055 * np.cos(8.0 * theta + s_idx * 0.9) + 0.032 * np.sin(13.0 * theta - s_idx * 1.1)
            ell = ((nx / (rx * gyri_mod)) ** 2) + ((ny / (ry * gyri_mod)) ** 2)
            r_ell = np.sqrt(np.maximum(ell, 1e-6))

            # Subtle skull outer bone ring (T1 bright cortical bone + dark CSF gap)
            skull_ring = np.exp(-((r_ell - 1.11) ** 2) / 0.0025) * 0.42
            mask = r_ell <= 1.0
            self.brain_mask[s_idx] = mask

            # Cortical gray matter ribbon (outer 0.78..1.0) + internal white matter arborization
            gray_ribbon = np.exp(-((r_ell - 0.88) ** 2) / 0.015) * 0.46
            sulci_folds = 0.12 * np.sin(18.0 * nx + 5.0 * np.cos(6.0 * ny)) * np.cos(16.0 * ny + s_idx)
            white_matter = 0.68 * np.exp(-ell / 0.52) + sulci_folds * np.exp(-ell / 0.8)

            # Thin anatomical longitudinal fissure (subtle dark midline, interrupted by corpus callosum in Z=2..4)
            fissure_w = 0.022 if G >= 36 else 0.045
            has_cc = (1 <= s_idx <= 4) and (np.abs(ny) < 0.24 * z_scale)
            fissure_mask = (np.abs(nx) < fissure_w) & (r_ell < 0.98) & np.logical_not(has_cc)

            # Butterfly-shaped lateral ventricles in mid-axial slices (dark CSF)
            ventricles = np.zeros_like(ell)
            if 1 <= s_idx <= 4:
                v_l = np.exp(-(((nx + 0.13 * z_scale) / 0.075) ** 2 + ((ny - 0.03 * z_scale + 0.14 * np.abs(nx)) / 0.20) ** 2))
                v_r = np.exp(-(((nx - 0.13 * z_scale) / 0.075) ** 2 + ((ny - 0.03 * z_scale + 0.14 * np.abs(nx)) / 0.20) ** 2))
                ventricles = 0.65 * np.maximum(v_l, v_r)

            t1_brain = np.where(mask, np.clip(0.28 + gray_ribbon + white_matter - ventricles, 0.06, 0.96), 0.0)
            t1_brain = np.where(fissure_mask, 0.06, t1_brain)
            t1_slice = np.clip(t1_brain + skull_ring, 0.0, 1.0).astype(np.float32)
            self.anatomy_base[s_idx] = t1_slice

            for r_idx, (cx, cy, cz) in centers.items():
                d2_a = (nx - cx) ** 2 + (ny - cy) ** 2 + (nz - cz) ** 2
                d2_b = (nx + cx) ** 2 + (ny - cy) ** 2 + (nz - cz) ** 2
                k = 0.55 * (np.exp(-d2_a / 0.11) + np.exp(-d2_b / 0.11))
                self.region_kernels[r_idx, s_idx] = k * mask.astype(np.float32)

        # Build dense anatomical 3D cortical surface & deep-region points for 3D brain render
        self._voxel_coords: List[Tuple[int, int, int, float, float, float, int]] = []
        n_z_layers = 14
        for z_i in range(n_z_layers):
            nz = -0.82 + 1.64 * (z_i / (n_z_layers - 1))
            s_idx = min(S - 1, int(round((z_i / (n_z_layers - 1)) * (S - 1))))
            z_scale = float(max(0.38, np.sqrt(max(0.12, 1.0 - 0.72 * (nz ** 2)))))
            # Anatomical brain silhouette: wider temporal/parietal rear, tapered frontal, midline fissure pinch
            for y_idx in range(0, G, 3):
                for x_idx in range(0, G, 3):
                    vx = float(nx[y_idx, x_idx])
                    vy = float(ny[y_idx, x_idx])
                    # Longitudinal fissure separation in superior/middle cortex
                    if abs(vx) < 0.055 and nz > -0.25:
                        continue
                    # Slight temporal lobe flare & frontal taper
                    taper = 1.0 - 0.14 * max(0.0, vy)
                    ell_3d = (vx / (0.76 * z_scale * taper)) ** 2 + (vy / (0.92 * z_scale)) ** 2
                    # Keep cortical shell (0.42 <= ell <= 1.0) + core limbic nodes for clean 3D depth
                    if 0.38 <= ell_3d <= 1.0 or (ell_3d < 0.25 and abs(nz) < 0.45):
                        # Subtle organic gyral jitter in 3D coordinates so it looks sculpted, not a rigid grid
                        gyri_z = 0.03 * np.sin(8.0 * vx + 6.0 * vy)
                        dom_reg = int(np.argmax(self.region_kernels[:, s_idx, y_idx, x_idx]))
                        self._voxel_coords.append(
                            (s_idx, y_idx, x_idx, vx, vy, float(nz + gyri_z), dom_reg)
                        )

    def step(
        self,
        t_sec: float,
        telemetry_vec: np.ndarray,
        cosmic_rad: float,
        zne_gain: float,
        control_effort: float,
    ) -> VolumetricBrainSnapshot:
        """Drive 48 LIF neurons from live telemetry & project spikes onto 6 T1 MRI slices."""
        att_mag = float(abs(telemetry_vec[1]))
        wheel_mag = float(abs(telemetry_vec[0]))
        bus_err = float(abs(telemetry_vec[2]))

        drives = np.array(
            [
                3.5 + 14.0 * (att_mag + 0.6 * wheel_mag),                  # sensory_cortex
                2.5 + 18.0 * max(0.0, cosmic_rad - 0.12) + 8.0 * bus_err,  # radiation_amygdala
                3.8 + 11.0 * zne_gain + 6.0 * att_mag,                     # quantum_prefrontal
                3.2 + 13.0 * min(1.5, abs(control_effort) + att_mag),      # motor_thruster
            ],
            dtype=np.float32,
        )

        i_syn = np.repeat(drives, self.neurons_per_region) + self.rng.normal(0.0, 1.4, self.n_neurons).astype(np.float32)
        v_next = self.v_rest + self.leak * (self.v_mem - self.v_rest) + i_syn
        spikes = (v_next >= self.v_thresh).astype(np.float32)
        self.v_mem = np.where(spikes > 0.5, self.v_reset, np.clip(v_next, -85.0, -45.0))

        inst_rates = spikes.reshape(self.n_regions, self.neurons_per_region).mean(axis=1)
        self.region_rates = 0.72 * self.region_rates + 0.28 * inst_rates
        norm_act = np.clip(self.region_rates * 1.85 + 0.06 * drives / 15.0, 0.04, 1.0)

        activation_map = np.zeros_like(self.anatomy_base)
        for r_idx in range(self.n_regions):
            activation_map += float(norm_act[r_idx]) * self.region_kernels[r_idx]
        activation_map = np.clip(activation_map, 0.0, 1.0)

        combined = np.clip(self.anatomy_base + 0.75 * activation_map, 0.0, 1.4)

        voxel_points = []
        for s_idx, y_idx, x_idx, vx, vy, vz, dom_reg in self._voxel_coords:
            act_val = float(activation_map[s_idx, y_idx, x_idx])
            anat_val = float(self.anatomy_base[s_idx, y_idx, x_idx])
            voxel_points.append(
                {
                    "x": vx,
                    "y": vy,
                    "z": vz,
                    "slice": float(s_idx),
                    "region": float(dom_reg),
                    "intensity": float(min(1.2, 0.25 * anat_val + 1.1 * act_val)),
                }
            )

        reg_dict = {BRAIN_REGIONS[i]: float(norm_act[i]) for i in range(self.n_regions)}
        return VolumetricBrainSnapshot(
            t_sec=float(t_sec),
            slices_2d=combined,
            mri_anatomy=self.anatomy_base.copy(),
            activation_2d=activation_map,
            brain_mask=self.brain_mask,
            region_activations=reg_dict,
            v_mem=self.v_mem.copy(),
            spikes=spikes,
            voxel_points=voxel_points,
        )
