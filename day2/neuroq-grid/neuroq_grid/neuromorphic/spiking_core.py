"""Biophysical Neuromorphic Spiking Core: Delta Encoder, Dale's Law ALIF & Surrogate BPTT.

Implements:
  1. Asynchronous Delta-Modulated Spike Encoder (ON/OFF channels for grid telemetry)
  2. Custom PyTorch Surrogate-Gradient Heaviside Spike Function (Fast-Sigmoid)
  3. Recurrent Adaptive Leaky Integrate-and-Fire (ALIF) Reservoir with Dale's Principle
     (80% Excitatory / 20% Inhibitory) and Spike-Frequency Adaptation
  4. Synaptic Operation (SOP) vs Dense ANN FLOP Dynamic Energy Telemetry (pJ)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class SurrogateSpikeFn(torch.autograd.Function):
    """Heaviside step forward with Fast-Sigmoid surrogate gradient backward."""

    alpha: float = 5.0

    @staticmethod
    def forward(ctx, membrane_excess: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(membrane_excess)
        return (membrane_excess >= 0.0).to(membrane_excess.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (excess,) = ctx.saved_tensors
        denom = 1.0 + SurrogateSpikeFn.alpha * torch.abs(excess)
        grad = grad_output / (denom * denom)
        return grad


def surrogate_spike(membrane_excess: torch.Tensor) -> torch.Tensor:
    return SurrogateSpikeFn.apply(membrane_excess)


@dataclass
class EnergyTelemetry:
    """Comparison of event-driven Neuromorphic SOP energy vs dense ANN MAC energy."""

    total_spikes: int
    total_sops: int
    equivalent_ann_macs: int
    sparsity_ratio: float
    snn_energy_pj: float
    ann_energy_pj: float
    energy_reduction_factor: float


class DeltaSpikeEncoder:
    """Asynchronous ON/OFF delta-modulated spike encoder for power-grid telemetry."""

    def __init__(self, n_features: int = 8, thresholds: Optional[np.ndarray] = None):
        self.n_features = n_features
        self.thresholds = (
            np.asarray(thresholds, dtype=np.float32)
            if thresholds is not None
            else np.full(n_features, 0.04, dtype=np.float32)
        )
        self.last_ref = np.zeros(n_features, dtype=np.float32)

    def reset(self, initial_obs: Optional[np.ndarray] = None) -> None:
        if initial_obs is not None:
            self.last_ref = np.asarray(initial_obs, dtype=np.float32).copy()
        else:
            self.last_ref = np.zeros(self.n_features, dtype=np.float32)

    def encode_step(self, obs: np.ndarray) -> np.ndarray:
        """Convert continuous observation vector (D,) into binary ON/OFF spikes (2D,)."""
        x = np.asarray(obs, dtype=np.float32).reshape(self.n_features)
        diff = x - self.last_ref
        on_spikes = (diff >= self.thresholds).astype(np.float32)
        off_spikes = (diff <= -self.thresholds).astype(np.float32)
        # Update reference level only where spikes fired (send-on-delta)
        self.last_ref += (on_spikes - off_spikes) * self.thresholds
        return np.concatenate([on_spikes, off_spikes], axis=0)

    def encode_sequence(self, seq: np.ndarray) -> np.ndarray:
        """Encode trajectory (T, D) into spike train (T, 2D)."""
        self.reset(seq[0])
        spikes = [self.encode_step(row) for row in seq]
        return np.stack(spikes, axis=0)


class DaleALIFReservoir(nn.Module):
    """Recurrent Adaptive LIF Spiking Network respecting Dale's Principle (80% E / 20% I)."""

    def __init__(
        self,
        n_inputs: int = 16,
        n_hidden: int = 64,
        beta_mem: float = 0.85,
        rho_adapt: float = 0.92,
        adapt_gamma: float = 0.18,
        v_thresh_base: float = 0.65,
    ):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.beta_mem = beta_mem
        self.rho_adapt = rho_adapt
        self.adapt_gamma = adapt_gamma
        self.v_thresh_base = v_thresh_base

        # Input projection
        self.w_in = nn.Parameter(torch.randn(n_hidden, n_inputs) * (0.45 / np.sqrt(n_inputs)))
        # Recurrent weight magnitudes (enforced positive via softplus/abs, signed by Dale mask)
        self.w_rec_raw = nn.Parameter(torch.randn(n_hidden, n_hidden) * (0.25 / np.sqrt(n_hidden)))

        n_exc = int(0.8 * n_hidden)
        dale_sign = torch.ones(n_hidden, dtype=torch.float32)
        dale_sign[n_exc:] = -1.0
        self.register_buffer("dale_sign", dale_sign)
        self.register_buffer("no_self_mask", 1.0 - torch.eye(n_hidden, dtype=torch.float32))

    def effective_w_rec(self) -> torch.Tensor:
        w_mag = torch.abs(self.w_rec_raw) * self.no_self_mask
        return w_mag * self.dale_sign.unsqueeze(0)

    def forward(
        self,
        spike_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Simulate sequence (B, T, n_inputs) -> (spikes (B, T, H), mem (B, T, H), adapt (B, T, H))."""
        batch_size, time_steps, _ = spike_seq.shape
        device = spike_seq.device

        v_mem = torch.zeros(batch_size, self.n_hidden, device=device)
        adapt = torch.zeros(batch_size, self.n_hidden, device=device)
        prev_spk = torch.zeros(batch_size, self.n_hidden, device=device)

        w_rec = self.effective_w_rec()
        spk_list: List[torch.Tensor] = []
        mem_list: List[torch.Tensor] = []
        adp_list: List[torch.Tensor] = []

        for t in range(time_steps):
            i_in = torch.matmul(spike_seq[:, t, :], self.w_in.t())
            i_rec = torch.matmul(prev_spk, w_rec.t())
            v_mem = self.beta_mem * v_mem + i_in + i_rec - self.v_thresh_base * prev_spk

            theta = self.v_thresh_base + adapt
            spk = surrogate_spike(v_mem - theta)
            adapt = self.rho_adapt * adapt + self.adapt_gamma * spk

            spk_list.append(spk)
            mem_list.append(v_mem)
            adp_list.append(adapt)
            prev_spk = spk

        return torch.stack(spk_list, dim=1), torch.stack(mem_list, dim=1), torch.stack(adp_list, dim=1)


class NeuromorphicQAOAPredictor(nn.Module):
    """Trained SNN that encodes grid fault spike trains into warm-start QAOA angles."""

    def __init__(self, n_features: int = 8, n_hidden: int = 64, n_qaoa_layers: int = 3):
        super().__init__()
        self.n_features = n_features
        self.n_inputs = 2 * n_features
        self.n_hidden = n_hidden
        self.n_qaoa_layers = n_qaoa_layers

        self.reservoir = DaleALIFReservoir(n_inputs=self.n_inputs, n_hidden=n_hidden)
        # Readout maps temporal firing rates -> (gamma_0..p-1, beta_0..p-1, urgency)
        self.readout = nn.Linear(n_hidden, 2 * n_qaoa_layers + 1)

    def forward(self, spike_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (gammas, betas, urgency, hidden_spikes, hidden_mem)."""
        spk, mem, _ = self.reservoir(spike_seq)
        # Exponentially weighted recent firing rate
        rate = torch.mean(spk, dim=1)
        out = self.readout(rate)
        gammas = 0.45 * torch.sigmoid(out[:, : self.n_qaoa_layers]) + 0.05
        betas = 0.65 * torch.sigmoid(out[:, self.n_qaoa_layers : 2 * self.n_qaoa_layers]) + 0.10
        urgency = torch.sigmoid(out[:, -1])
        return gammas, betas, urgency, spk, mem

    def train_on_grid_faults(self, epochs: int = 60, seed: int = 42) -> List[float]:
        """Train SNN via Surrogate-Gradient BPTT to predict near-optimal QAOA warm starts."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.Adam(self.parameters(), lr=0.012)
        encoder = DeltaSpikeEncoder(n_features=self.n_features, thresholds=np.full(self.n_features, 0.03))

        # Build synthetic multi-severity grid transient trajectories & adiabatic QAOA ramp targets
        n_traj = 32
        t_steps = 25
        batch_spikes = []
        target_g = []
        target_b = []
        target_u = []

        for _ in range(n_traj):
            severity = float(rng.uniform(0.15, 1.35))
            t_ax = np.linspace(0.0, 1.0, t_steps)
            traj = np.zeros((t_steps, self.n_features), dtype=np.float32)
            # Features: [freq_dev, rocof, line_loading, imbalance, thermal_margin, ...]
            traj[:, 0] = -severity * 0.45 * (1.0 - np.exp(-3.5 * t_ax))
            traj[:, 1] = -severity * 0.60 * np.exp(-2.2 * t_ax) * np.sin(4.0 * t_ax + 0.3)
            traj[:, 2] = 0.60 + severity * 0.55 * t_ax
            traj[:, 3] = severity * 0.80 * (1.0 - np.exp(-4.0 * t_ax))
            traj[:, 4:] = rng.normal(0.0, 0.05, size=(t_steps, self.n_features - 4))

            spk = encoder.encode_sequence(traj)
            batch_spikes.append(spk)

            # Adiabatic QAOA warm-start schedule scaled by problem severity
            p = self.n_qaoa_layers
            ramp = np.linspace(0.25, 1.0, p)
            g_t = (0.18 + 0.14 * min(severity, 1.2)) * ramp
            b_t = (0.48 - 0.08 * min(severity, 1.2)) * (1.0 - 0.55 * ramp)
            target_g.append(g_t)
            target_b.append(b_t)
            target_u.append(1.0 if severity > 0.45 else 0.15)

        x_t = torch.tensor(np.stack(batch_spikes, axis=0), dtype=torch.float32)
        tg_t = torch.tensor(np.stack(target_g, axis=0), dtype=torch.float32)
        tb_t = torch.tensor(np.stack(target_b, axis=0), dtype=torch.float32)
        tu_t = torch.tensor(target_u, dtype=torch.float32)

        losses: List[float] = []
        for _ in range(epochs):
            optimizer.zero_grad()
            g_pred, b_pred, u_pred, spk, _ = self.forward(x_t)
            loss_angle = torch.mean((g_pred - tg_t) ** 2) + torch.mean((b_pred - tb_t) ** 2)
            loss_urg = torch.mean((u_pred - tu_t) ** 2)
            # Homeostatic spike-rate regularization (keep firing sparse ~10-20%)
            loss_sparse = 0.02 * torch.mean((torch.mean(spk) - 0.14) ** 2)
            loss = loss_angle + 0.5 * loss_urg + loss_sparse
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        return losses

    @staticmethod
    def compute_energy_telemetry(
        input_spikes: np.ndarray,
        hidden_spikes: np.ndarray,
        n_inputs: int,
        n_hidden: int,
        n_outputs: int,
    ) -> EnergyTelemetry:
        """Compute neuromorphic SOP energy (0.9 pJ/SOP) vs dense ANN energy (4.6 pJ/MAC)."""
        t_steps = hidden_spikes.shape[0]
        in_count = int(np.sum(input_spikes > 0.5))
        hid_count = int(np.sum(hidden_spikes > 0.5))

        # Event-driven SOPs: input spike triggers n_hidden fan-out; hidden spike triggers (n_hidden + n_outputs)
        total_sops = in_count * n_hidden + hid_count * (n_hidden + n_outputs)
        dense_macs_per_step = n_inputs * n_hidden + n_hidden * n_hidden + n_hidden * n_outputs
        equivalent_ann_macs = t_steps * dense_macs_per_step

        total_possible_spikes = max(1, t_steps * (n_inputs + n_hidden))
        firing_density = (in_count + hid_count) / total_possible_spikes
        sparsity_ratio = float(1.0 - firing_density)

        snn_pj = float(total_sops * 0.9)
        ann_pj = float(equivalent_ann_macs * 4.6)
        reduction = ann_pj / max(snn_pj, 1e-6)

        return EnergyTelemetry(
            total_spikes=in_count + hid_count,
            total_sops=total_sops,
            equivalent_ann_macs=equivalent_ann_macs,
            sparsity_ratio=sparsity_ratio,
            snn_energy_pj=snn_pj,
            ann_energy_pj=ann_pj,
            energy_reduction_factor=float(reduction),
        )
