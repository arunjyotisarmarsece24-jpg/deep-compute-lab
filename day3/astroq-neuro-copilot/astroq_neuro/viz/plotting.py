"""Publication-Grade Dark-Mode Telemetry Visualizations & Animated 3D Brain GIF."""

from __future__ import annotations

import os
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from astroq_neuro.agent.agent_harness import AgentHarnessReport
from astroq_neuro.bridges.fpga_hil_bridge import FPGAHILResult
from astroq_neuro.bridges.unified_day123_engine import UnifiedDay123Result
from astroq_neuro.neuromorphic.quantization import QuantizationReport
from astroq_neuro.neuromorphic.volumetric_brain import BRAIN_REGIONS, VolumetricBrainEngine
from astroq_neuro.quantum.cuda_quantum_engine import CUDABenchmarkPoint
from astroq_neuro.quantum.zne_mitigator import ZNEResult
from astroq_neuro.space_ml.anomaly_detector import DetectorBenchmarkResult
from astroq_neuro.space_ml.spacecraft_physics import ANOMALY_CLASSES, SpacecraftTelemetrySimulator


def _style_dark() -> None:
    plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "figure.facecolor": "#050811",
            "axes.facecolor": "#0c1322",
            "axes.edgecolor": "#1e293b",
            "grid.color": "#1e293b",
            "grid.alpha": 0.65,
            "font.size": 9,
        }
    )


def plot_cuda_scaling(points: Sequence[CUDABenchmarkPoint], out_path: str) -> None:
    _style_dark()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    ns = [p.n_qubits for p in points]
    cpu_ms = [p.cpu_ms for p in points]
    gpu_ms = [p.gpu_ms if p.gpu_ms is not None else np.nan for p in points]
    bw = [p.gpu_bandwidth_gbps if p.gpu_bandwidth_gbps is not None else 0.0 for p in points]

    ax1.plot(ns, cpu_ms, "o-", color="#ff2e93", lw=2.2, label="Host CPU (complex64)")
    if any(not np.isnan(v) for v in gpu_ms):
        ax1.plot(ns, gpu_ms, "s-", color="#76b900", lw=2.4, label="NVIDIA RTX 4050 CUDA")
    ax1.set_yscale("log")
    ax1.set_title("Statevector Circuit Runtime (10-20 Qubits)", color="#00e5ff", fontweight="bold")
    ax1.set_xlabel("Qubits (n)")
    ax1.set_ylabel("Kernel Latency (ms, log)")
    ax1.grid(True, linestyle="--")
    ax1.legend()

    bars = ax2.bar([str(n) for n in ns], bw, color="#76b900", alpha=0.88, edgecolor="#a3e635")
    ax2.set_ylim(0, max(bw + [1.0]) * 1.18)
    for b, p in zip(bars, points):
        if p.speedup is not None:
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + max(bw + [1.0]) * 0.03,
                f"{p.speedup:.1f}x",
                ha="center",
                va="bottom",
                color="#00e5ff",
                fontsize=8,
                fontweight="bold",
            )
    mps_txt = f" | 40q MPS: {points[-1].mps_40q_ms:.1f} ms" if points and points[-1].mps_40q_ms else ""
    ax2.set_title(f"CUDA Memory Bandwidth (GB/s) & Speedup{mps_txt}", color="#00e5ff", fontweight="bold")
    ax2.set_xlabel("Qubits (n)")
    ax2.set_ylabel("Effective GPU Bandwidth (GB/s)")
    ax2.grid(True, axis="y", linestyle="--")

    fig.suptitle("Day 3 // NVIDIA RTX 4050 CUDA 20-Qubit Statevector & 40-Qubit MPS Scaling", color="#e2e8f0", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_zne_mitigation(zne: ZNEResult, out_path: str) -> None:
    _style_dark()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    lambdas = np.array([1.0, 3.0, 5.0])
    energies = np.array([zne.noisy_energy_l1, zne.noisy_energy_l3, zne.noisy_energy_l5])
    ax1.plot(lambdas, energies, "o-", color="#ff2e93", lw=2.3, ms=8, label="Folded Noisy QAOA (lam=1,3,5)")
    ax1.plot([0.0, 1.0], [zne.richardson_zne_energy, zne.noisy_energy_l1], "--", color="#ffb300", lw=1.8)
    ax1.scatter([0.0], [zne.richardson_zne_energy], color="#ffb300", s=95, marker="D", zorder=5, label=f"Richardson ZNE ({zne.richardson_zne_energy:.3f})")
    ax1.scatter([0.0], [zne.snn_mitigated_energy], color="#39ff14", s=115, marker="*", zorder=6, label=f"Tiny SNN Mitigator ({zne.snn_mitigated_energy:.3f})")
    ax1.axhline(zne.ideal_energy, color="#00e5ff", ls=":", lw=2.0, label=f"Noiseless Ideal ({zne.ideal_energy:.3f})")
    ax1.set_title(f"{zne.n_qubits}-Qubit Unitary Gate-Folding & ZNE Extrapolation", color="#00e5ff", fontweight="bold")
    ax1.set_xlabel("Noise Scale Factor (lambda)")
    ax1.set_ylabel("Ising Hamiltonian Energy <H>")
    ax1.set_xlim(-0.4, 5.4)
    ax1.grid(True, linestyle="--")
    ax1.legend(fontsize=8)

    labels = ["Noisy (lam=1)", "Richardson ZNE", "Tiny SNN ZNE", "Ideal Reference"]
    ratios = [
        zne.unmitigated_approx_ratio * 100.0,
        zne.richardson_approx_ratio * 100.0,
        zne.snn_approx_ratio * 100.0,
        zne.ideal_approx_ratio * 100.0,
    ]
    colors = ["#ff2e93", "#ffb300", "#39ff14", "#00e5ff"]
    bars = ax2.bar(labels, ratios, color=colors, alpha=0.9)
    for b, val in zip(bars, ratios):
        ax2.text(b.get_x() + b.get_width() / 2.0, val + 1.0, f"{val:.1f}%", ha="center", color="#ffffff", fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("QAOA Approximation Ratio (%)")
    ax2.set_title(f"Cosmic Radiation Error Mitigation ({zne.mitigation_error_reduction_pct:.1f}% Error Reduced)", color="#00e5ff", fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--")

    fig.suptitle("Day 3 // Quantum Error Mitigation (ZNE) & Neuromorphic Decoherence Compensation", color="#e2e8f0", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_spacecraft_detector(det: DetectorBenchmarkResult, out_path: str) -> None:
    _style_dark()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel 1: Simulated telemetry sequence with fault onset
    sim = SpacecraftTelemetrySimulator(dt=0.25, seed=7)
    att, bus, rad, t_ax = [], [], [], []
    for i in range(60):
        if i == 20:
            sim.inject_fault("cosmic_seu_spike", duration_sec=4.5)
        st = sim.step(control_torque=-0.15 if i > 36 else 0.0, power_assist_v=1.5 if i > 36 else 0.0)
        t_ax.append(st.t_sec)
        att.append(st.attitude_err_deg)
        bus.append(st.bus_voltage_v)
        rad.append(st.cosmic_rad_dose)
    ax1.plot(t_ax, att, color="#00e5ff", lw=1.8, label="Attitude Err (deg)")
    ax1.plot(t_ax, rad, color="#ff2e93", lw=1.8, label="Cosmic SEU Dose")
    ax1.axvspan(t_ax[20], t_ax[38], color="#ff2e93", alpha=0.14, label="Solar SEU Storm")
    ax1.set_title("Spacecraft Telemetry & SEU Storm", color="#00e5ff", fontweight="bold")
    ax1.set_xlabel("Mission Time (s)")
    ax1.grid(True, linestyle="--")
    ax1.legend(fontsize=8)

    # Panel 2: Tiny 1D-CNN+SNN vs Heavy MLP
    models = [f"Tiny 1D-CNN+SNN\n({det.tiny_params:,} params)", f"Heavy Dense MLP\n({det.heavy_params:,} params)", "4q Quantum Kernel\n(SEU vs Spoof)"]
    accs = [det.tiny_accuracy * 100.0, det.heavy_accuracy * 100.0, det.quantum_kernel_seu_vs_spoof_acc * 100.0]
    bars = ax2.bar(models, accs, color=["#39ff14", "#64748b", "#a855f7"])
    for b, v in zip(bars, accs):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", color="#ffffff")
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title(f"Tiny Beats Heavy ({det.param_reduction_x:.1f}x Smaller)", color="#00e5ff", fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--")

    # Panel 3: Confusion Matrix
    cm = det.confusion_matrix
    im = ax3.imshow(cm, cmap="magma")
    ax3.set_xticks(range(len(ANOMALY_CLASSES)))
    ax3.set_yticks(range(len(ANOMALY_CLASSES)))
    short = ["Nom", "Drift", "SEU", "Spoof"]
    ax3.set_xticklabels(short)
    ax3.set_yticklabels(short)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt_col = "#050811" if cm[i, j] > cm.max() * 0.55 else "white"
            ax3.text(j, i, str(cm[i, j]), ha="center", va="center", color=txt_col, fontweight="bold")
    ax3.set_title("4-Class Anomaly Confusion Matrix", color="#00e5ff", fontweight="bold")
    fig.colorbar(im, ax=ax3, fraction=0.046)

    fig.suptitle("Day 3 // Deep-Space Spacecraft Telemetry & Tiny ML + Quantum Kernel Defense", color="#e2e8f0", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_volumetric_brain_slices(out_path: str) -> None:
    _style_dark()
    brain = VolumetricBrainEngine(seed=42)
    snap = None
    for step_i in range(14):
        snap = brain.step(
            t_sec=step_i * 0.25,
            telemetry_vec=np.array([0.45, 0.52, -0.35, 0.8, 0.2, 0.85], dtype=np.float32),
            cosmic_rad=0.88 if step_i >= 6 else 0.12,
            zne_gain=0.72,
            control_effort=0.65,
        )
    assert snap is not None

    fig = plt.figure(figsize=(15, 6.2))
    gs = fig.add_gridspec(2, 5, width_ratios=[1.8, 1, 1, 1, 1])

    # Left: 3D Volumetric Brain Scatter inside wireframe shell
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax3d.set_facecolor("#070b15")
    pts = snap.voxel_points
    xs = [p["x"] for p in pts]
    ys = [p["y"] for p in pts]
    zs = [p["z"] for p in pts]
    cs = [p["intensity"] for p in pts]
    ax3d.scatter(xs, ys, zs, c=cs, cmap="plasma", s=26, alpha=0.88)

    # Outer explodable cranial/spacecraft hull wireframe
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 14)
    sx = 1.08 * np.outer(np.cos(u), np.sin(v))
    sy = 1.15 * np.outer(np.sin(u), np.sin(v))
    sz = 1.05 * np.outer(np.ones_like(u), np.cos(v))
    ax3d.plot_wireframe(sx, sy, sz, color="#00e5ff", alpha=0.14, lw=0.6)
    ax3d.set_title("3D Volumetric Cortical Brain\n(Reconstructed from 2D Slices)", color="#00e5ff", fontweight="bold")
    ax3d.set_xlim(-1.2, 1.2)
    ax3d.set_ylim(-1.2, 1.2)
    ax3d.set_zlim(-1.1, 1.1)

    # Right: 6 axial 2D T1-MRI slices (grayscale anatomy + glowing neural fMRI overlay)
    for s_idx in range(6):
        r, c = divmod(s_idx, 3)
        ax = fig.add_subplot(gs[r, c + 1])
        ax.imshow(snap.mri_anatomy[s_idx], cmap="gray", vmin=0.0, vmax=1.0)
        act_overlay = np.ma.masked_where(snap.activation_2d[s_idx] < 0.08, snap.activation_2d[s_idx])
        ax.imshow(act_overlay, cmap="plasma", alpha=0.78, vmin=0.05, vmax=0.85)
        ax.set_title(f"T1 MRI Slice Z={s_idx+1}/6", color="#e2e8f0", fontsize=8.5)
        ax.axis("off")

    # Region activation bars
    ax_reg = fig.add_subplot(gs[0, 4])
    regs = list(snap.region_activations.keys())
    vals = [snap.region_activations[k] * 100.0 for k in regs]
    short_regs = ["Sensory", "Rad Amyg", "Q-Prefront", "Motor"]
    ax_reg.barh(short_regs, vals, color=["#00e5ff", "#ff2e93", "#a855f7", "#39ff14"])
    ax_reg.set_xlim(0, 105)
    ax_reg.set_title("Region Activation (%)", color="#00e5ff", fontsize=8.5, fontweight="bold")

    # 48-Neuron LIF membrane snapshot
    ax_mem = fig.add_subplot(gs[1, 4])
    ax_mem.bar(range(len(snap.v_mem)), snap.v_mem, color="#ffb300", width=0.8)
    ax_mem.axhline(-52.0, color="#ff2e93", ls="--", lw=1.2)
    ax_mem.set_ylim(-80, -45)
    ax_mem.set_title("48 LIF V_mem (mV)", color="#00e5ff", fontsize=8.5, fontweight="bold")

    fig.suptitle("Day 3 // 3D Volumetric MRI-Slice Brain & Real-Time Cortical Telemetry Mapping", color="#e2e8f0", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_quantization_and_rtl(qrep: QuantizationReport, fpga: FPGAHILResult, out_path: str) -> None:
    _style_dark()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel 1: Precision vs Accuracy & Footprint
    precs = ["FP32\n(32-bit)", "Q8.8 FPGA\n(16-bit)", "INT4 Packed\n(4-bit)"]
    accs = [qrep.fp32_accuracy * 100.0, qrep.q8_8_accuracy * 100.0, qrep.int4_accuracy * 100.0]
    kibs = [qrep.fp32_kib, qrep.q8_8_kib, qrep.int4_kib]
    b1 = ax1.bar(precs, accs, color=["#00e5ff", "#ffb300", "#39ff14"], alpha=0.9)
    for b, a, kb in zip(b1, accs, kibs):
        ax1.text(b.get_x() + b.get_width() / 2.0, a + 1.2, f"{a:.1f}%\n({kb:.2f} KiB)", ha="center", fontsize=8, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Spacecraft Detector Accuracy (%)")
    ax1.set_title(f"4-Bit Quantization ({qrep.compression_fp32_to_int4:.1f}x Smaller)", color="#00e5ff", fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--")

    # Panel 2: Cycle-accurate Spartan-7 V_mem & Spike trace
    cyc = fpga.rtl_trace["cycle"]
    ax2.plot(cyc, fpga.rtl_trace["v_mem_mv"], color="#ffb300", lw=1.8, label="v_mem Q8.8 (mV)")
    ax2.axhline(-50.0, color="#ff2e93", ls=":", lw=1.4, label="V_THRESH (-50 mV)")
    spk_t = [c for c, s in zip(cyc, fpga.rtl_trace["spike"]) if s > 0.5]
    if spk_t:
        ax2.scatter(spk_t, [-49.0] * len(spk_t), color="#39ff14", marker="^", s=55, label=f"Spikes ({fpga.rtl_total_spikes})")
    ax2.set_title("Spartan-7 RTL LIF Membrane (100 MHz)", color="#00e5ff", fontweight="bold")
    ax2.set_xlabel("Clock Cycle")
    ax2.set_ylabel("Membrane Voltage (mV)")
    ax2.grid(True, linestyle="--")
    ax2.legend(fontsize=8)

    # Panel 3: Quantum Phase Accumulator Register theta_rad
    ax3.step(cyc, fpga.rtl_trace["theta_rad"], where="post", color="#a855f7", lw=2.2, label="theta_q8_8 (rad)")
    ax3.set_title(f"AXI Phase Accumulator (Match={fpga.mac_bit_exact_match})", color="#00e5ff", fontweight="bold")
    ax3.set_xlabel("Clock Cycle")
    ax3.set_ylabel("Quantum Rotation Angle (rad)")
    ax3.grid(True, linestyle="--")
    ax3.legend(fontsize=8)

    fig.suptitle("Day 3 // 4-Bit INT4 / Q8.8 Quantization & Spartan-7 FPGA .mem RTL Verification", color="#e2e8f0", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def export_live_telemetry_gif(out_path: str, n_frames: int = 28) -> None:
    _style_dark()
    sim = SpacecraftTelemetrySimulator(dt=0.25, seed=99)
    brain = VolumetricBrainEngine(seed=99)

    frames_att, frames_rad, frames_brain, frames_regs = [], [], [], []
    t_hist, att_hist, rad_hist = [], [], []

    for f_i in range(n_frames):
        if f_i == 7:
            sim.inject_fault("cosmic_seu_spike", duration_sec=2.5)
        ctrl = -0.22 if f_i >= 14 else 0.0
        pwr = 1.6 if f_i >= 14 else 0.0
        st = sim.step(control_torque=ctrl, power_assist_v=pwr)
        snap = brain.step(
            t_sec=st.t_sec,
            telemetry_vec=st.to_vector(),
            cosmic_rad=st.cosmic_rad_dose,
            zne_gain=0.80 if f_i >= 12 else 0.35,
            control_effort=abs(ctrl),
        )
        t_hist.append(st.t_sec)
        att_hist.append(st.attitude_err_deg)
        rad_hist.append(st.cosmic_rad_dose)
        frames_att.append((list(t_hist), list(att_hist)))
        frames_rad.append((list(t_hist), list(rad_hist)))
        frames_brain.append(snap)
        frames_regs.append(snap.region_activations)

    fig = plt.figure(figsize=(12.5, 5.0))
    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    ax_slice = fig.add_subplot(1, 3, 2)
    ax_tel = fig.add_subplot(1, 3, 3)

    def _update(idx: int) -> None:
        ax3d.clear()
        ax_slice.clear()
        ax_tel.clear()
        snap = frames_brain[idx]
        pts = snap.voxel_points
        ax3d.set_facecolor("#070b15")
        ax3d.scatter(
            [p["x"] for p in pts],
            [p["y"] for p in pts],
            [p["z"] for p in pts],
            c=[p["intensity"] for p in pts],
            cmap="plasma",
            s=22,
            vmin=0.0,
            vmax=1.35,
        )
        ax3d.view_init(elev=22, azim=idx * 10)
        ax3d.set_xlim(-1.1, 1.1)
        ax3d.set_ylim(-1.1, 1.1)
        ax3d.set_zlim(-1.0, 1.0)
        ax3d.set_title("3D Volumetric Brain", color="#00e5ff", fontweight="bold")

        ax_slice.imshow(snap.mri_anatomy[idx % 6], cmap="gray", vmin=0.0, vmax=1.0)
        act_ov = np.ma.masked_where(snap.activation_2d[idx % 6] < 0.08, snap.activation_2d[idx % 6])
        ax_slice.imshow(act_ov, cmap="plasma", alpha=0.80, vmin=0.05, vmax=0.85)
        ax_slice.set_title(f"T1 MRI + fMRI Z={(idx % 6)+1}/6 | Rad={frames_rad[idx][1][-1]:.2f}", color="#ffb300", fontweight="bold")
        ax_slice.axis("off")

        t_l, a_l = frames_att[idx]
        _, r_l = frames_rad[idx]
        ax_tel.plot(t_l, a_l, color="#00e5ff", lw=2.0, label="Attitude Err (deg)")
        ax_tel.plot(t_l, r_l, color="#ff2e93", lw=1.8, label="Cosmic SEU")
        ax_tel.set_xlim(0, n_frames * 0.25 + 0.2)
        ax_tel.set_ylim(-0.6, 1.4)
        ax_tel.set_title("ZNE + SNN Fault Arrest", color="#39ff14", fontweight="bold")
        ax_tel.grid(True, linestyle="--")
        ax_tel.legend(loc="upper right", fontsize=8)
        fig.suptitle(f"AstroQ-Neuro // Live 3D Brain + Spacecraft SEU Recovery (t = {t_l[-1]:.2f}s)", color="#ffffff", fontweight="bold")

    anim = FuncAnimation(fig, _update, frames=n_frames, interval=160)
    anim.save(out_path, writer=PillowWriter(fps=6))
    plt.close(fig)


def plot_unified_day123_upgrade(uni: UnifiedDay123Result, out_path: str) -> None:
    _style_dark()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.9))

    # Panel 1: Day 1 H2 VQE Error under Noise -> Day 3 ZNE Mitigation
    errs = [uni.h2_noisy_err_mha, uni.h2_zne_err_mha]
    b1 = ax1.bar(["Day 1 H2 VQE\n(Noisy NISQ)", "Day 1 + Day 3\n(ZNE Mitigated)"], errs, color=["#ff2e93", "#39ff14"])
    for b, v in zip(b1, errs):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + max(errs) * 0.03, f"{v:.2f} mHa", ha="center", fontweight="bold")
    ax1.set_ylim(0, max(errs) * 1.25)
    ax1.set_ylabel("|E - E_FCI| Error (mHa)")
    ax1.set_title(f"Day 1 H2 VQE Upgrade ({uni.h2_error_reduction_pct:.1f}% Reduced)", color="#00e5ff", fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--")

    # Panel 2: Day 2 IEEE 14-Bus (10q) -> Day 3 Coupled Terrestrial-Orbital (16q) CUDA ZNE
    ratios = [
        uni.coupled_16q_noisy_ratio * 100.0,
        uni.coupled_16q_richardson_ratio * 100.0,
        uni.coupled_16q_snn_zne_ratio * 100.0,
    ]
    b2 = ax2.bar(["16q Coupled\nNoisy", "16q Coupled\nRichardson ZNE", "16q Coupled\nTiny SNN ZNE"], ratios, color=["#ff2e93", "#ffb300", "#39ff14"])
    for b, v in zip(b2, ratios):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Approximation Ratio (%)")
    ax2.set_title(f"Day 2->3 16q Grid+Space ({uni.coupled_16q_error_reduction_pct:.1f}% Err Cut)", color="#00e5ff", fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--")

    # Panel 3: Day 2 R-STDP Weights -> Day 3 INT4 Compression & Spartan-7 RTL
    sizes = [uni.rstdp_fp32_kib, uni.rstdp_int4_kib]
    b3 = ax3.bar(["Day 2 R-STDP\n(FP32)", "Day 3 INT4\n(Spartan-7 .mem)"], sizes, color=["#00e5ff", "#a855f7"])
    for b, v in zip(b3, sizes):
        ax3.text(b.get_x() + b.get_width() / 2.0, v + max(sizes) * 0.03, f"{v:.2f} KiB", ha="center", fontweight="bold")
    ax3.set_ylim(0, max(sizes) * 1.25)
    ax3.set_ylabel("BRAM Footprint (KiB)")
    ax3.set_title(f"R-STDP INT4 ({uni.rstdp_int4_compression_x:.1f}x) | Spikes={uni.rtl_spikes}", color="#00e5ff", fontweight="bold")
    ax3.grid(True, axis="y", linestyle="--")

    fig.suptitle("Unified Day 1 (H2 VQE) + Day 2 (IEEE 14-Bus R-STDP) + Day 3 (CUDA ZNE & INT4 RTL) Upgrade", color="#e2e8f0", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_day3_artifacts(
    out_dir: str,
    cuda_points: Sequence[CUDABenchmarkPoint],
    zne_res: ZNEResult,
    det_res: DetectorBenchmarkResult,
    q_rep: QuantizationReport,
    fpga_res: FPGAHILResult,
    uni_res: UnifiedDay123Result | None = None,
) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "cuda_scaling": os.path.join(out_dir, "01_cuda_20q_scaling_and_mps40.png"),
        "zne_mitigation": os.path.join(out_dir, "02_zne_error_mitigation_curves.png"),
        "spacecraft_ml": os.path.join(out_dir, "03_spacecraft_anomaly_tiny_vs_heavy.png"),
        "volumetric_brain": os.path.join(out_dir, "04_3d_volumetric_brain_slices.png"),
        "quant_rtl": os.path.join(out_dir, "05_int4_q88_quantization_and_fpga_rtl.png"),
        "live_gif": os.path.join(out_dir, "06_astroq_live_3d_telemetry.gif"),
    }
    plot_cuda_scaling(cuda_points, paths["cuda_scaling"])
    plot_zne_mitigation(zne_res, paths["zne_mitigation"])
    plot_spacecraft_detector(det_res, paths["spacecraft_ml"])
    plot_volumetric_brain_slices(paths["volumetric_brain"])
    plot_quantization_and_rtl(q_rep, fpga_res, paths["quant_rtl"])
    export_live_telemetry_gif(paths["live_gif"], n_frames=24)
    if uni_res is not None:
        paths["unified_day123"] = os.path.join(out_dir, "07_unified_day1_day2_day3_upgrade.png")
        plot_unified_day123_upgrade(uni_res, paths["unified_day123"])
    return paths
