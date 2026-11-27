"""Publication-Grade Dark-Mode Telemetry Plots & Animated GIF Generator."""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

from neuroq_grid.neuromorphic.neuro_quantum_bridge import ClosedLoopEpisodeResult
from neuroq_grid.quantum.open_quantum_noise import OpenQuantumDensitySimulator
from neuroq_grid.quantum.quantum_kernel import QuantumKernelClassifier, generate_grid_cyber_dataset


BG = "#0B0F19"
PANEL = "#121826"
FG = "#E2E8F0"
GRID_C = "#1E293B"
CYAN = "#00E5FF"
PINK = "#FF2E93"
LIME = "#39FF14"
AMBER = "#FFB300"
VIOLET = "#A855F7"


def _style_ax(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=FG, fontsize=11, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=FG, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=FG, fontsize=9)
    ax.tick_params(colors=FG, labelsize=8)
    ax.grid(True, color=GRID_C, linestyle="--", linewidth=0.6, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_color("#334155")


def plot_grid_cascade(res: ClosedLoopEpisodeResult, out_dir: str) -> str:
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), facecolor=BG, sharex=True)
    t = res.time_s

    # Panel 1: Bus Frequencies
    ax = axes[0]
    _style_ax(ax, f"IEEE 14-Bus Frequency Collapse vs NeuroQ-Grid Stabilization ({res.scenario.name})", ylabel="Freq (Hz)")
    for b in range(res.uncontrolled_freq_hz.shape[1]):
        lbl_u = "Uncontrolled (Blackout)" if b == 0 else None
        lbl_n = "NeuroQ-Grid Stabilized" if b == 0 else None
        ax.plot(t, res.uncontrolled_freq_hz[:, b], color=PINK, alpha=0.28, linewidth=1.0, label=lbl_u)
        ax.plot(t, res.neuroq_freq_hz[:, b], color=CYAN, alpha=0.42, linewidth=1.1, label=lbl_n)
    ax.axhline(60.0, color=LIME, linestyle=":", linewidth=1.0, label="60.0 Hz Nominal")
    ax.axhline(59.3, color="#EF4444", linestyle="--", linewidth=0.9, label="NERC UFLS Blackout Limit (59.3 Hz)")
    if res.dispatch_trigger_time_s is not None:
        ax.axvline(res.dispatch_trigger_time_s, color=AMBER, linestyle="-.", linewidth=1.3, label=f"QAOA Dispatch (t={res.dispatch_trigger_time_s:.2f}s)")
    ax.legend(loc="lower left", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=8, ncol=3)

    # Panel 2: Max Line Thermal Loading & Tripped Lines
    ax = axes[1]
    _style_ax(ax, "Transmission Thermal Stress & Cascading Breaker Trips", ylabel="Max Loading (pu)")
    ax.plot(t, res.uncontrolled_max_loading, color=PINK, linewidth=2.0, label=f"Uncontrolled Max Loading (Trips={int(res.uncontrolled_trips[-1])})")
    ax.plot(t, res.neuroq_max_loading, color=CYAN, linewidth=2.0, label=f"NeuroQ-Grid Max Loading (Trips={int(res.neuroq_trips[-1])})")
    ax.axhline(1.25, color=AMBER, linestyle="--", linewidth=1.0, label="Thermal Trip Threshold (1.25 pu)")
    ax.legend(loc="upper left", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=8)

    # Panel 3: Carbon Emissions
    ax = axes[2]
    _style_ax(ax, "Real-Time Grid Carbon Emission Intensity (Clean BESS vs Fossil Peaker)", xlabel="Time (s)", ylabel="CO2 Rate (kg/s)")
    ax.plot(t, res.uncontrolled_carbon_kg_s, color=AMBER, linewidth=1.8, linestyle="--", label="Baseline Grid Carbon")
    ax.plot(t, res.neuroq_carbon_kg_s, color=LIME, linewidth=1.8, label="NeuroQ-Grid Carbon-Aware Dispatch")
    ax.legend(loc="upper right", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=8)

    plt.tight_layout()
    path = os.path.join(out_dir, "01_grid_cascade_vs_neuroq.png")
    fig.savefig(path, dpi=180, facecolor=BG)
    plt.close(fig)
    return path


def plot_qaoa_warmstart(res: ClosedLoopEpisodeResult, out_dir: str) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=BG)

    cold = res.qaoa_cold_result
    warm = res.qaoa_warm_result
    iters = np.arange(1, len(warm.energy_history) + 1)

    # Panel 1: Energy descent
    ax = axes[0]
    _style_ax(ax, "Ising QAOA Descent: Cold vs SNN Warm-Start", xlabel="QAOA Iteration", ylabel="<H_C> Energy")
    ax.plot(iters, cold.energy_history, color=PINK, linewidth=2.0, linestyle="--", label="Cold-Start QAOA")
    ax.plot(iters, warm.energy_history, color=CYAN, linewidth=2.2, label="Neuromorphic Warm-Start QAOA")
    ax.axhline(res.ising_problem.exact_min_energy, color=LIME, linestyle=":", linewidth=1.4, label=f"Exact Ising Min ({res.ising_problem.exact_min_energy:.3f})")
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=8)

    # Panel 2: Approximation ratio & Entanglement Entropy
    ax = axes[1]
    _style_ax(ax, "QAOA Approximation Ratio & Entanglement Entropy", xlabel="QAOA Iteration", ylabel="Approx. Ratio")
    ax.plot(iters, cold.approx_ratio_history, color=PINK, linestyle="--", linewidth=1.8, label="Cold Approx. Ratio")
    ax.plot(iters, warm.approx_ratio_history, color=LIME, linewidth=2.2, label="Warm Approx. Ratio")
    ax2 = ax.twinx()
    ax2.plot(iters, warm.entropy_history, color=VIOLET, linewidth=1.6, alpha=0.85, label="Entropy S(A:B)")
    ax2.set_ylabel("Entropy S(A:B) [bits]", color=VIOLET, fontsize=9)
    ax2.tick_params(colors=VIOLET, labelsize=8)
    ax.legend(loc="lower right", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=8)

    # Panel 3: Top-10 Quantum Statevector Bitstring Probabilities
    ax = axes[2]
    _style_ax(ax, "10-Qubit QAOA Top Basis States", xlabel="Probability", ylabel="Dispatch Bitstring")
    probs = warm.final_probs
    top_idx = np.argsort(probs)[::-1][:10]
    labels = [format(int(i), f"0{res.ising_problem.n_qubits}b") for i in top_idx]
    vals = probs[top_idx]
    opt_str = "".join(str(b) for b in res.ising_problem.exact_opt_bitstring)
    colors = [LIME if lbl == opt_str else CYAN for lbl in labels]
    ax.barh(range(len(labels))[::-1], vals, color=colors, edgecolor="#0F172A")
    ax.set_yticks(range(len(labels))[::-1])
    ax.set_yticklabels(labels, fontsize=7, family="monospace")

    plt.tight_layout()
    path = os.path.join(out_dir, "02_qaoa_landscape_and_neuro_warmstart.png")
    fig.savefig(path, dpi=180, facecolor=BG)
    plt.close(fig)
    return path


def plot_open_quantum_noise(out_dir: str) -> str:
    """Sweep NISQ Depolarizing + T1/T2 Kraus noise on a 4-qubit QAOA circuit."""
    noise_levels = np.linspace(0.0, 0.14, 15)
    purities, fidelities, entropies = [], [], []

    # Ideal 4-qubit QAOA-like entangled state
    ideal_sim = OpenQuantumDensitySimulator(n_qubits=4)
    for q in range(4):
        ideal_sim.apply_h(q)
    for q in range(3):
        ideal_sim.apply_rzz(q, q + 1, 0.7)
    for q in range(4):
        ideal_sim.apply_rx(q, 0.5)
    eigvals, eigvecs = np.linalg.eigh(ideal_sim.rho)
    ideal_psi = eigvecs[:, np.argmax(eigvals)]

    for p in noise_levels:
        sim = OpenQuantumDensitySimulator(n_qubits=4)
        for q in range(4):
            sim.apply_h(q)
        sim.apply_global_noise(p_depol=p, gamma_t1=0.5 * p, lam_t2=0.8 * p)
        for q in range(3):
            sim.apply_rzz(q, q + 1, 0.7)
        sim.apply_global_noise(p_depol=p, gamma_t1=0.5 * p, lam_t2=0.8 * p)
        for q in range(4):
            sim.apply_rx(q, 0.5)
        purities.append(sim.purity())
        fidelities.append(sim.fidelity_with_pure(ideal_psi))
        entropies.append(sim.von_neumann_entropy())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BG)
    ax = axes[0]
    _style_ax(ax, "NISQ Open-Quantum Kraus Noise: Purity & State Fidelity", xlabel="Gate Noise Probability p", ylabel="Metric Value")
    ax.plot(noise_levels, fidelities, color=CYAN, marker="o", linewidth=2.0, label="Fidelity <psi|rho|psi>")
    ax.plot(noise_levels, purities, color=LIME, marker="s", linewidth=2.0, label="Purity Tr(rho^2)")
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=9)

    ax = axes[1]
    _style_ax(ax, "Decoherence Mixed-State von Neumann Entropy S(rho)", xlabel="Gate Noise Probability p", ylabel="Entropy S(rho) [bits]")
    ax.plot(noise_levels, entropies, color=PINK, marker="^", linewidth=2.2, label="S(rho) = -Tr(rho log2 rho)")
    ax.axhline(4.0, color=AMBER, linestyle="--", linewidth=1.0, label="Max Mixed Entropy (n=4 bits)")
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=9)

    plt.tight_layout()
    path = os.path.join(out_dir, "03_open_quantum_lindblad_noise.png")
    fig.savefig(path, dpi=180, facecolor=BG)
    plt.close(fig)
    return path


def plot_neuromorphic_telemetry(res: ClosedLoopEpisodeResult, out_dir: str) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), facecolor=BG)
    t = res.time_s

    # 1: Membrane Potentials
    ax = axes[0, 0]
    _style_ax(ax, "ALIF Membrane Potentials (First 6 Reservoir Neurons)", xlabel="Time (s)", ylabel="V_mem (norm)")
    for n in range(min(6, res.hidden_mem.shape[1])):
        ax.plot(t, res.hidden_mem[:, n], linewidth=1.1, alpha=0.85)
    ax.axhline(0.65, color=AMBER, linestyle="--", linewidth=1.0, label="Base V_thresh")
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=8)

    # 2: Spike Raster
    ax = axes[0, 1]
    _style_ax(ax, f"Dale's Law 64-Neuron Spike Raster (Sparsity={res.energy_telemetry.sparsity_ratio*100:.1f}%)", xlabel="Time (s)", ylabel="Neuron ID")
    t_idx, n_idx = np.where(res.hidden_spikes > 0.5)
    colors = [CYAN if n < int(0.8 * res.hidden_spikes.shape[1]) else PINK for n in n_idx]
    ax.scatter(t[t_idx], n_idx, c=colors, s=3.5, alpha=0.85)

    # 3: Online R-STDP Weight Delta
    ax = axes[1, 0]
    _style_ax(ax, "Online Three-Factor R-STDP Weight Adaptation (dW_ij)", xlabel="Pre-Synaptic ALIF Neuron", ylabel="Dispatch Qubit")
    dw = res.rstdp_weights_final - res.rstdp_weights_initial
    im = ax.imshow(dw, aspect="auto", cmap="coolwarm", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors=FG, labelsize=8)

    # 4: Bio-Energy SOP vs ANN FLOP
    ax = axes[1, 1]
    tel = res.energy_telemetry
    _style_ax(ax, f"Neuromorphic Bio-Energy Efficiency ({tel.energy_reduction_factor:.1f}x Savings)", ylabel="Total Energy (nJ)")
    bars = ax.bar(
        ["Dense ANN\n(4.6 pJ/MAC)", "NeuroQ ALIF SNN\n(0.9 pJ/SOP)"],
        [tel.ann_energy_pj / 1000.0, tel.snn_energy_pj / 1000.0],
        color=[PINK, LIME],
        width=0.5,
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.02, f"{h:.2f} nJ", ha="center", color=FG, fontsize=9, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(out_dir, "04_neuromorphic_spikes_and_energy.png")
    fig.savefig(path, dpi=180, facecolor=BG)
    plt.close(fig)
    return path


def plot_quantum_kernel_cyber(out_dir: str) -> Dict[str, object]:
    X, y = generate_grid_cyber_dataset(n_samples=60, seed=42)
    X_tr, y_tr = X[:42], y[:42]
    X_te, y_te = X[42:], y[42:]

    qkc = QuantumKernelClassifier(n_qubits=4, reps=2, reg_lambda=0.05)
    qkc.fit(X_tr, y_tr)
    metrics = qkc.evaluate(X_te, y_te)

    # Sort train samples by class so block structure appears cleanly in Gram matrix
    order = np.argsort(y_tr)
    K_sorted = qkc.compute_kernel_matrix(X_tr[order], X_tr[order])
    scores_te = qkc.decision_function(X_te)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BG)
    ax = axes[0]
    _style_ax(ax, "4-Qubit ZZ-Feature-Map Quantum Kernel Matrix |<phi_i|phi_j>|^2", xlabel="Sorted Grid Sample j", ylabel="Sorted Grid Sample i")
    im = ax.imshow(K_sorted, cmap="magma", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors=FG, labelsize=8)

    ax = axes[1]
    _style_ax(ax, f"Quantum Kernel Cyber Defense (Test Acc = {metrics['accuracy']*100:.1f}%)", xlabel="Test Sample Index", ylabel="Quantum Decision Score")
    phys_mask = y_te == 0
    cyber_mask = y_te == 1
    idx = np.arange(len(y_te))
    ax.scatter(idx[phys_mask], scores_te[phys_mask], color=CYAN, s=60, label="Physical Fault (Class 0)")
    ax.scatter(idx[cyber_mask], scores_te[cyber_mask], color=PINK, marker="x", s=70, linewidths=2.0, label="FDIA Cyber Spoofing (Class 1)")
    ax.axhline(0.0, color=LIME, linestyle="--", linewidth=1.2, label="Hilbert Hyperplane")
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=8)

    plt.tight_layout()
    path = os.path.join(out_dir, "05_quantum_kernel_cyber_defense.png")
    fig.savefig(path, dpi=180, facecolor=BG)
    plt.close(fig)
    return {"path": path, "metrics": metrics}


def plot_animated_telemetry_gif(res: ClosedLoopEpisodeResult, out_dir: str) -> str:
    """Create sleek 2-panel animated GIF of grid rescue + live spike activity."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), facecolor=BG)
    t = res.time_s
    stride = max(1, len(t) // 45)
    frames = list(range(10, len(t), stride))
    if frames[-1] != len(t) - 1:
        frames.append(len(t) - 1)

    mean_u = np.mean(res.uncontrolled_freq_hz, axis=1)
    mean_nq = np.mean(res.neuroq_freq_hz, axis=1)
    spike_rate = np.mean(res.hidden_spikes, axis=1) * 100.0

    def update(frame_idx: int):
        for ax in axes:
            ax.clear()
        ax0 = axes[0]
        _style_ax(ax0, f"NeuroQ-Grid Live Blackout Arrest (t = {t[frame_idx]:.2f}s)", ylabel="Mean Grid Freq (Hz)")
        ax0.plot(t[:frame_idx], mean_u[:frame_idx], color=PINK, linewidth=2.0, label="Uncontrolled Collapse")
        ax0.plot(t[:frame_idx], mean_nq[:frame_idx], color=CYAN, linewidth=2.2, label="NeuroQ-Grid Stabilized")
        ax0.axhline(60.0, color=LIME, linestyle=":", linewidth=1.0)
        ax0.set_xlim(0.0, float(t[-1]))
        ax0.set_ylim(float(np.min(mean_u)) - 0.15, 60.35)
        ax0.legend(loc="lower left", facecolor=BG, edgecolor="#334155", labelcolor=FG, fontsize=8)

        ax1 = axes[1]
        _style_ax(ax1, "ALIF Neuromorphic Reservoir Population Firing Rate (%)", xlabel="Time (s)", ylabel="Spike Rate (%)")
        ax1.fill_between(t[:frame_idx], 0, spike_rate[:frame_idx], color=VIOLET, alpha=0.45)
        ax1.plot(t[:frame_idx], spike_rate[:frame_idx], color=AMBER, linewidth=1.5)
        ax1.set_xlim(0.0, float(t[-1]))
        ax1.set_ylim(0.0, max(35.0, float(np.max(spike_rate)) * 1.15))
        plt.tight_layout()

    ani = animation.FuncAnimation(fig, update, frames=frames, interval=90)
    path = os.path.join(out_dir, "06_neuroq_live_telemetry.gif")
    ani.save(path, writer="pillow", fps=12)
    plt.close(fig)
    return path


def generate_all_artifacts(res: ClosedLoopEpisodeResult, out_dir: str) -> Dict[str, object]:
    """Generate all 5 PNG plots + 1 animated GIF in out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    p1 = plot_grid_cascade(res, out_dir)
    p2 = plot_qaoa_warmstart(res, out_dir)
    p3 = plot_open_quantum_noise(out_dir)
    p4 = plot_neuromorphic_telemetry(res, out_dir)
    qkc_info = plot_quantum_kernel_cyber(out_dir)
    p6 = plot_animated_telemetry_gif(res, out_dir)
    return {
        "plots": [p1, p2, p3, p4, qkc_info["path"], p6],
        "quantum_kernel_metrics": qkc_info["metrics"],
    }
