"""Closed-Loop NeuroQ-Grid Co-Processor: SNN Warm-Started QAOA + Online R-STDP Control.

Integrates:
  - IEEE 14-Bus Nonlinear Power Grid Simulator
  - Delta Spike Encoder + Dale's Law ALIF Reservoir (Surrogate BPTT)
  - Online Three-Factor R-STDP Plasticity
  - PyTorch QAOA Ising Quantum Optimizer
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from neuroq_grid.neuromorphic.rstdp_plasticity import ThreeFactorRSTDP
from neuroq_grid.neuromorphic.spiking_core import (
    DeltaSpikeEncoder,
    EnergyTelemetry,
    NeuromorphicQAOAPredictor,
)
from neuroq_grid.physics.ieee14_grid import (
    GridScenario,
    GridSnapshot,
    IEEE14GridSimulator,
    build_scenario,
)
from neuroq_grid.quantum.ising_qaoa import (
    GridIsingProblem,
    QAOAResult,
    QAOASolver,
    build_grid_ising_problem,
)


@dataclass
class ClosedLoopEpisodeResult:
    """Complete comparative telemetry between Uncontrolled Grid and NeuroQ-Grid."""

    scenario: GridScenario
    time_s: np.ndarray
    uncontrolled_freq_hz: np.ndarray       # (T, 14)
    uncontrolled_max_loading: np.ndarray   # (T,)
    uncontrolled_trips: np.ndarray         # (T,)
    uncontrolled_blackout: bool
    neuroq_freq_hz: np.ndarray             # (T, 14)
    neuroq_max_loading: np.ndarray         # (T,)
    neuroq_trips: np.ndarray               # (T,)
    neuroq_blackout: bool
    neuroq_carbon_kg_s: np.ndarray         # (T,)
    uncontrolled_carbon_kg_s: np.ndarray   # (T,)
    neuroq_final_branch_active: np.ndarray # (20,)
    neuroq_final_branch_loading: np.ndarray# (20,)
    neuroq_branch_loading_history: np.ndarray # (T, 20)
    neuroq_branch_active_history: np.ndarray  # (T, 20)
    rstdp_reward_history: np.ndarray       # (T,)
    rstdp_weight_norm_history: np.ndarray  # (T,)
    rstdp_snapshots: np.ndarray            # (T_sub, 10, 16)
    input_spikes: np.ndarray               # (T, 16)
    hidden_spikes: np.ndarray              # (T, 64)
    hidden_mem: np.ndarray                 # (T, 64)
    rstdp_weights_initial: np.ndarray      # (10, 64)
    rstdp_weights_final: np.ndarray        # (10, 64)
    energy_telemetry: EnergyTelemetry
    ising_problem: GridIsingProblem
    qaoa_cold_result: QAOAResult
    qaoa_warm_result: QAOAResult
    snn_train_losses: List[float]
    dispatch_trigger_time_s: Optional[float]


class NeuroQuantumCoProcessor:
    """Autonomous Neuromorphic-Quantum Co-Processor for Smart Grid Stabilization."""

    def __init__(self, n_hidden: int = 64, n_qaoa_layers: int = 3, seed: int = 42):
        self.n_features = 8
        self.n_hidden = n_hidden
        self.n_qaoa_layers = n_qaoa_layers
        self.seed = seed

        self.snn = NeuromorphicQAOAPredictor(
            n_features=self.n_features,
            n_hidden=n_hidden,
            n_qaoa_layers=n_qaoa_layers,
        )
        self.snn_train_losses = self.snn.train_on_grid_faults(epochs=55, seed=seed)
        self.qaoa_solver = QAOASolver(n_layers=n_qaoa_layers, lr=0.09)

    @staticmethod
    def _extract_telemetry_features(snap: GridSnapshot, nominal_hz: float = 60.0) -> np.ndarray:
        """Convert physical GridSnapshot into normalized 8D telemetry vector."""
        freq_dev = snap.freq_hz - nominal_hz
        return np.array(
            [
                float(np.mean(freq_dev)),
                float(np.mean(snap.rocof_hz_s)),
                float(snap.max_line_loading),
                float(np.min(freq_dev)),
                float(np.std(snap.delta_rad)),
                float(snap.active_trips) * 0.25,
                float(np.max(np.abs(snap.rocof_hz_s))) * 0.2,
                float(snap.carbon_rate_kg_s) * 0.05,
            ],
            dtype=np.float32,
        )

    def run_episode(
        self,
        scenario_kind: str = "ai_surge_cascade",
        qaoa_steps: int = 35,
    ) -> ClosedLoopEpisodeResult:
        """Run both Uncontrolled and NeuroQ-Grid episodes on the exact same scenario."""
        scenario = build_scenario(scenario_kind)
        n_steps = int(round(scenario.duration_s / scenario.dt_s))

        # 1) Uncontrolled baseline
        sim_base = IEEE14GridSimulator()
        rng_base = np.random.default_rng(scenario.seed)
        times = []
        u_freqs, u_load, u_trips, u_carbon = [], [], [], []
        for _ in range(n_steps):
            snap = sim_base.step(scenario, rng=rng_base)
            times.append(snap.time_s)
            u_freqs.append(snap.freq_hz)
            u_load.append(snap.max_line_loading)
            u_trips.append(snap.active_trips)
            u_carbon.append(snap.carbon_rate_kg_s)

        # 2) NeuroQ-Grid closed-loop episode
        sim_nq = IEEE14GridSimulator()
        rng_nq = np.random.default_rng(scenario.seed)
        encoder = DeltaSpikeEncoder(
            n_features=self.n_features,
            thresholds=np.array([0.015, 0.03, 0.03, 0.02, 0.02, 0.1, 0.05, 0.05], dtype=np.float32),
        )
        rstdp = ThreeFactorRSTDP(n_pre=self.n_hidden, n_post=len(sim_nq.CONTROL_UNITS), seed=self.seed)
        w_init = rstdp.weights.copy()

        init_snap = sim_nq.snapshot(sim_nq.p_base.copy())
        encoder.reset(self._extract_telemetry_features(init_snap, sim_nq.nominal_hz))

        nq_freqs, nq_load, nq_trips, nq_carbon = [], [], [], []
        nq_br_load, nq_br_act = [], []
        rstdp_rewards, rstdp_norms, rstdp_snaps = [], [], []
        last_nq_snap = init_snap
        in_spikes_list: List[np.ndarray] = []
        feat_buffer: List[np.ndarray] = []

        # Live reservoir state for step-by-step streaming
        v_mem = torch.zeros(1, self.n_hidden)
        adapt = torch.zeros(1, self.n_hidden)
        prev_spk = torch.zeros(1, self.n_hidden)
        w_rec = self.snn.reservoir.effective_w_rec().detach()
        w_in = self.snn.reservoir.w_in.detach()

        hid_spikes_list: List[np.ndarray] = []
        hid_mem_list: List[np.ndarray] = []

        dispatched = False
        retrigger_count = 0
        last_dispatch_t = -10.0
        prev_trips = 0
        dispatch_trigger_time: Optional[float] = None
        ising_prob: Optional[GridIsingProblem] = None
        qaoa_cold: Optional[QAOAResult] = None
        qaoa_warm: Optional[QAOAResult] = None
        active_qaoa_bits = np.zeros(len(sim_nq.CONTROL_UNITS), dtype=float)

        for step_idx in range(n_steps):
            snap = sim_nq.step(scenario, rng=rng_nq)
            feats = self._extract_telemetry_features(snap, sim_nq.nominal_hz)
            feat_buffer.append(feats)
            in_spk = encoder.encode_step(feats)
            in_spikes_list.append(in_spk)

            # One-step ALIF reservoir inference
            with torch.no_grad():
                x_step = torch.tensor(in_spk, dtype=torch.float32).unsqueeze(0)
                i_in = torch.matmul(x_step, w_in.t())
                i_rec = torch.matmul(prev_spk, w_rec.t())
                v_mem = (
                    self.snn.reservoir.beta_mem * v_mem
                    + i_in
                    + i_rec
                    - self.snn.reservoir.v_thresh_base * prev_spk
                )
                theta = self.snn.reservoir.v_thresh_base + adapt
                spk = (v_mem >= theta).to(torch.float32)
                adapt = self.snn.reservoir.rho_adapt * adapt + self.snn.reservoir.adapt_gamma * spk
                prev_spk = spk

            hid_spk_np = spk.squeeze(0).numpy()
            hid_spikes_list.append(hid_spk_np)
            hid_mem_list.append(v_mem.squeeze(0).numpy())

            # Detect genuine system contingency via Swing-Equation mean RoCoF / frequency / overload
            mean_freq_dev = abs(float(np.mean(snap.freq_hz) - sim_nq.nominal_hz))
            mean_rocof = abs(float(np.mean(snap.rocof_hz_s)))
            contingency_hit = (
                mean_rocof > 0.35
                or mean_freq_dev > 0.08
                or snap.max_line_loading > 1.05
                or snap.active_trips > prev_trips
            )
            retrigger_needed = (
                dispatched
                and retrigger_count < 2
                and (snap.time_s - last_dispatch_t >= 0.25)
                and (snap.max_freq_dev_hz > 0.25 or snap.max_line_loading > 1.08 or snap.active_trips > prev_trips)
            )
            cur_reward = 0.0
            if (not dispatched and contingency_hit) or retrigger_needed:
                if dispatched:
                    retrigger_count += 1
                dispatched = True
                last_dispatch_t = snap.time_s
                prev_trips = snap.active_trips
                if dispatch_trigger_time is None:
                    dispatch_trigger_time = snap.time_s

                # SNN predicts warm-start QAOA angles from recent spike window
                window_spk = np.stack(in_spikes_list[-min(25, len(in_spikes_list)) :], axis=0)
                with torch.no_grad():
                    g_pred, b_pred, _, _, _ = self.snn.forward(
                        torch.tensor(window_spk, dtype=torch.float32).unsqueeze(0)
                    )
                g_warm = g_pred.squeeze(0).numpy()
                b_warm = b_pred.squeeze(0).numpy()

                ising_prob = build_grid_ising_problem(sim_nq, snap)
                # Benchmark cold-start vs neuromorphic warm-start QAOA on initial contingency
                if qaoa_cold is None:
                    qaoa_cold = self.qaoa_solver.solve(ising_prob, steps=qaoa_steps, seed=self.seed + 11)
                qaoa_warm = self.qaoa_solver.solve(
                    ising_prob,
                    steps=qaoa_steps,
                    init_gammas=g_warm,
                    init_betas=b_warm,
                    seed=self.seed,
                )
                # Accumulate or update dispatch unit commitments
                active_qaoa_bits = np.maximum(active_qaoa_bits, qaoa_warm.best_bitstring.astype(float))
                sim_nq.apply_dispatch_bitstring(active_qaoa_bits)

            elif dispatched:
                # Online Three-Factor R-STDP refines dispatch around QAOA solution
                cur_reward = (
                    1.0
                    - 2.2 * snap.max_freq_dev_hz
                    - 0.6 * max(0.0, snap.max_line_loading - 0.90)
                    - 0.05 * snap.carbon_rate_kg_s
                )
                rstdp.step(hid_spk_np, active_qaoa_bits, reward=cur_reward)
                if step_idx % 5 == 0:
                    refined = rstdp.modulate_dispatch(hid_spk_np, active_qaoa_bits)
                    sim_nq.apply_dispatch_bitstring(refined)

            nq_freqs.append(snap.freq_hz)
            nq_load.append(snap.max_line_loading)
            nq_trips.append(snap.active_trips)
            nq_carbon.append(snap.carbon_rate_kg_s)
            nq_br_load.append(snap.line_loading.copy())
            nq_br_act.append(snap.branch_active.copy())
            rstdp_rewards.append(float(cur_reward))
            rstdp_norms.append(float(np.linalg.norm(rstdp.weights)))
            if step_idx % 10 == 0:
                rstdp_snaps.append(rstdp.weights[:, :16].copy())
            last_nq_snap = snap

        # Fallback if scenario never tripped threshold
        if ising_prob is None:
            ising_prob = build_grid_ising_problem(sim_nq, sim_nq.snapshot(sim_nq.p_base.copy()))
            qaoa_cold = self.qaoa_solver.solve(ising_prob, steps=qaoa_steps, seed=self.seed + 11)
            qaoa_warm = self.qaoa_solver.solve(ising_prob, steps=qaoa_steps, seed=self.seed)

        assert qaoa_cold is not None and qaoa_warm is not None
        in_spk_arr = np.stack(in_spikes_list, axis=0)
        hid_spk_arr = np.stack(hid_spikes_list, axis=0)
        hid_mem_arr = np.stack(hid_mem_list, axis=0)

        energy_tel = self.snn.compute_energy_telemetry(
            in_spk_arr,
            hid_spk_arr,
            n_inputs=2 * self.n_features,
            n_hidden=self.n_hidden,
            n_outputs=2 * self.n_qaoa_layers + 1,
        )

        return ClosedLoopEpisodeResult(
            scenario=scenario,
            time_s=np.array(times),
            uncontrolled_freq_hz=np.stack(u_freqs, axis=0),
            uncontrolled_max_loading=np.array(u_load),
            uncontrolled_trips=np.array(u_trips),
            uncontrolled_blackout=sim_base.blackout_triggered,
            neuroq_freq_hz=np.stack(nq_freqs, axis=0),
            neuroq_max_loading=np.array(nq_load),
            neuroq_trips=np.array(nq_trips),
            neuroq_blackout=sim_nq.blackout_triggered,
            neuroq_carbon_kg_s=np.array(nq_carbon),
            uncontrolled_carbon_kg_s=np.array(u_carbon),
            neuroq_final_branch_active=last_nq_snap.branch_active.copy(),
            neuroq_final_branch_loading=last_nq_snap.line_loading.copy(),
            neuroq_branch_loading_history=np.stack(nq_br_load, axis=0),
            neuroq_branch_active_history=np.stack(nq_br_act, axis=0),
            rstdp_reward_history=np.array(rstdp_rewards),
            rstdp_weight_norm_history=np.array(rstdp_norms),
            rstdp_snapshots=np.stack(rstdp_snaps, axis=0),
            input_spikes=in_spk_arr,
            hidden_spikes=hid_spk_arr,
            hidden_mem=hid_mem_arr,
            rstdp_weights_initial=w_init,
            rstdp_weights_final=rstdp.weights.copy(),
            energy_telemetry=energy_tel,
            ising_problem=ising_prob,
            qaoa_cold_result=qaoa_cold,
            qaoa_warm_result=qaoa_warm,
            snn_train_losses=self.snn_train_losses,
            dispatch_trigger_time_s=dispatch_trigger_time,
        )
