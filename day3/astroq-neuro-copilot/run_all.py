"""AstroQ-Neuro Day 3 Full Research Pipeline & Benchmark Runner.

Executes on local NVIDIA RTX 4050 CUDA / CPU (100% Pure Software):
  1. CUDA 10-20 Qubit Statevector Scaling + 40-Qubit MPS Tensor Network Benchmark
  2. 16-Qubit Spacecraft QAOA with Zero-Noise Extrapolation (ZNE) & Tiny SNN Mitigation
  3. Tiny 1D-CNN+SNN vs Heavy MLP Spacecraft Telemetry Detector + 4q Quantum Kernel
  4. 4-Bit INT4 & 16-Bit Q8.8 Weight Quantization + Spartan-7 .mem & RTL Verification
  5. Autonomous Tool-Calling Agent Harness Break-and-Heal Mission
  6. Generates 5 Publication PNGs + Animated 3D Brain GIF + benchmark_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from rich.console import Console
from rich.table import Table
import torch

from astroq_neuro.agent.agent_harness import AstroQAgentHarness
from astroq_neuro.bridges.fpga_hil_bridge import (
    export_fpga_mem_and_verify_rtl,
    export_spacecraft_ising_spin_op,
)
from astroq_neuro.bridges.unified_day123_engine import run_unified_day123_upgrade
from astroq_neuro.neuromorphic.quantization import evaluate_quantized_detector
from astroq_neuro.quantum.cuda_quantum_engine import benchmark_cuda_vs_cpu
from astroq_neuro.quantum.zne_mitigator import (
    build_spacecraft_allocation_qubo,
    run_zne_mitigated_qaoa,
)
from astroq_neuro.space_ml.anomaly_detector import benchmark_tiny_vs_heavy_detector
from astroq_neuro.viz.plotting import generate_day3_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="AstroQ-Neuro Day 3 Benchmark Suite")
    parser.add_argument("--max-qubits", type=int, default=20)
    parser.add_argument("--qaoa-qubits", type=int, default=16)
    parser.add_argument("--qaoa-steps", type=int, default=25)
    args = parser.parse_args()

    console = Console()
    t0 = time.perf_counter()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Host CPU"
    console.rule(f"[bold cyan]ASTROQ-NEURO DAY 3 // ENGINE: {gpu_name}[/bold cyan]")

    # 1. CUDA 10-20 Qubit Statevector + 40-Qubit MPS Scaling
    q_list = [q for q in (10, 12, 14, 16, 18, 20) if q <= args.max_qubits]
    cuda_points = benchmark_cuda_vs_cpu(qubit_counts=q_list, mps_qubits=40)

    t_cuda = Table(title="1. RTX 4050 CUDA vs CPU Statevector Scaling + 40-Qubit MPS", border_style="green")
    t_cuda.add_column("Qubits", style="bold white")
    t_cuda.add_column("Hilbert Dim", style="cyan")
    t_cuda.add_column("CPU (ms)", style="magenta")
    t_cuda.add_column("GPU (ms)", style="green")
    t_cuda.add_column("Speedup", style="bold yellow")
    t_cuda.add_column("GPU BW (GB/s)", style="bold cyan")
    for p in cuda_points:
        t_cuda.add_row(
            str(p.n_qubits),
            f"{p.hilbert_dim:,}",
            f"{p.cpu_ms:.2f}",
            f"{p.gpu_ms:.2f}" if p.gpu_ms is not None else "N/A",
            f"{p.speedup:.2f}x" if p.speedup is not None else "N/A",
            f"{p.gpu_bandwidth_gbps:.1f}" if p.gpu_bandwidth_gbps is not None else "N/A",
        )
    console.print(t_cuda)
    if cuda_points and cuda_points[-1].mps_40q_ms is not None:
        console.print(f"[bold green]40-Qubit MPS Tensor-Network GHZ Simulation:[/bold green] {cuda_points[-1].mps_40q_ms:.2f} ms")

    # 2. 16-Qubit ZNE & Tiny SNN Decoherence Compensation
    zne_res = run_zne_mitigated_qaoa(
        n_qubits=args.qaoa_qubits,
        p_layers=2,
        qaoa_steps=args.qaoa_steps,
        noise_rate=0.04,
        n_trajectories=14,
        seed=42,
    )
    console.print(
        f"\n[bold cyan]2. {zne_res.n_qubits}-Qubit Spacecraft QAOA ZNE:[/bold cyan] "
        f"Noisy={zne_res.unmitigated_approx_ratio*100:.2f}% | "
        f"Richardson={zne_res.richardson_approx_ratio*100:.2f}% | "
        f"Tiny SNN={zne_res.snn_approx_ratio*100:.2f}% | "
        f"Error Reduced={zne_res.mitigation_error_reduction_pct:.1f}%"
    )

    # 3. Tiny 1D-CNN+SNN vs Heavy MLP + 4-Qubit Quantum Fidelity Audit
    det_res, tiny_model, (_, _) = benchmark_tiny_vs_heavy_detector(n_per_class=75, epochs=40, seed=42)
    from astroq_neuro.space_ml.spacecraft_physics import generate_spacecraft_telemetry_dataset

    X_all, y_all = generate_spacecraft_telemetry_dataset(n_per_class=75, window_len=32, seed=42)
    split = int(0.75 * len(y_all))
    X_te, y_te = X_all[split:], y_all[split:]
    console.print(
        f"[bold green]3. Spacecraft Anomaly ML:[/bold green] "
        f"Tiny ({det_res.tiny_params:,} params)={det_res.tiny_accuracy*100:.1f}% vs "
        f"Heavy ({det_res.heavy_params:,} params)={det_res.heavy_accuracy*100:.1f}% "
        f"({det_res.param_reduction_x:.1f}x smaller) | 4q Quantum Kernel={det_res.quantum_kernel_seu_vs_spoof_acc*100:.1f}%"
    )

    # 4. 4-Bit INT4 & Q8.8 Quantization + Spartan-7 .mem & RTL HIL Verification
    q_rep = evaluate_quantized_detector(tiny_model, X_te, y_te)
    head_w = tiny_model.head.weight.detach().cpu().numpy()
    fpga_res = export_fpga_mem_and_verify_rtl(head_w, out_dir=out_dir, n_cycles=64)
    prob = build_spacecraft_allocation_qubo(n_qubits=args.qaoa_qubits, seed=42)
    spin_info = export_spacecraft_ising_spin_op(prob)
    console.print(
        f"[bold yellow]4. Quantization & Spartan-7 RTL:[/bold yellow] "
        f"FP32={q_rep.fp32_accuracy*100:.1f}% ({q_rep.fp32_kib:.2f} KiB) -> "
        f"INT4={q_rep.int4_accuracy*100:.1f}% ({q_rep.int4_kib:.2f} KiB, {q_rep.compression_fp32_to_int4:.1f}x) | "
        f"RTL Spikes={fpga_res.rtl_total_spikes} | Bit-Exact={fpga_res.mac_bit_exact_match} | "
        f"Day1 SpinTerms={spin_info['term_count']}"
    )

    # 5. Autonomous Tool-Calling Agent Harness Break-and-Heal Mission
    harness = AstroQAgentHarness(detector=tiny_model, seed=42)
    agent_rep = harness.run_break_and_heal_mission(fault_kind="cosmic_seu_spike", qaoa_qubits=12)
    console.print(
        f"[bold magenta]5. Agent Harness Break-and-Heal:[/bold magenta] "
        f"Injected={agent_rep.fault_injected} -> Detected={agent_rep.detected_class} -> "
        f"ZNE Ratio={agent_rep.zne_approx_ratio*100:.1f}% -> Recovered Att={agent_rep.attitude_recovered_deg:.3f} deg | "
        f"Invariants={agent_rep.all_invariants_passed}"
    )

    # 6. Unified Day 1 + Day 2 + Day 3 Cross-Day Upgrade
    uni_res = run_unified_day123_upgrade(out_dir=out_dir, qaoa_steps=20, seed=42)
    console.print(
        f"[bold cyan]6. Unified Day 1+2+3 Upgrade:[/bold cyan] "
        f"Day1 H2 Err {uni_res.h2_noisy_err_mha:.2f}->{uni_res.h2_zne_err_mha:.2f} mHa ({uni_res.h2_error_reduction_pct:.1f}% cut) | "
        f"Day2->3 16q Coupled Grid+Space ZNE {uni_res.coupled_16q_noisy_ratio*100:.1f}%->{uni_res.coupled_16q_snn_zne_ratio*100:.1f}% | "
        f"Day2 R-STDP INT4={uni_res.rstdp_int4_compression_x:.1f}x"
    )

    # 7. Publication Artifacts & JSON Summary
    paths = generate_day3_artifacts(out_dir, cuda_points, zne_res, det_res, q_rep, fpga_res, uni_res=uni_res)
    summary = {
        "gpu_name": gpu_name,
        "cuda_scaling": [
            {
                "n_qubits": p.n_qubits,
                "hilbert_dim": p.hilbert_dim,
                "cpu_ms": round(p.cpu_ms, 3),
                "gpu_ms": round(p.gpu_ms, 3) if p.gpu_ms is not None else None,
                "speedup": round(p.speedup, 2) if p.speedup is not None else None,
                "gpu_bandwidth_gbps": round(p.gpu_bandwidth_gbps, 2) if p.gpu_bandwidth_gbps is not None else None,
                "mps_40q_ms": round(p.mps_40q_ms, 3) if p.mps_40q_ms is not None else None,
            }
            for p in cuda_points
        ],
        "zne_mitigation": {
            "n_qubits": zne_res.n_qubits,
            "unmitigated_ratio": round(zne_res.unmitigated_approx_ratio, 4),
            "richardson_ratio": round(zne_res.richardson_approx_ratio, 4),
            "snn_ratio": round(zne_res.snn_approx_ratio, 4),
            "ideal_ratio": round(zne_res.ideal_approx_ratio, 4),
            "error_reduction_pct": round(zne_res.mitigation_error_reduction_pct, 2),
        },
        "spacecraft_ml": {
            "tiny_params": det_res.tiny_params,
            "heavy_params": det_res.heavy_params,
            "param_reduction_x": round(det_res.param_reduction_x, 2),
            "tiny_accuracy": round(det_res.tiny_accuracy, 4),
            "heavy_accuracy": round(det_res.heavy_accuracy, 4),
            "tiny_f1_macro": round(det_res.tiny_f1_macro, 4),
            "quantum_kernel_seu_vs_spoof_acc": round(det_res.quantum_kernel_seu_vs_spoof_acc, 4),
        },
        "quantization_and_fpga": {
            "fp32_kib": round(q_rep.fp32_kib, 3),
            "q8_8_kib": round(q_rep.q8_8_kib, 3),
            "int4_kib": round(q_rep.int4_kib, 3),
            "fp32_accuracy": round(q_rep.fp32_accuracy, 4),
            "q8_8_accuracy": round(q_rep.q8_8_accuracy, 4),
            "int4_accuracy": round(q_rep.int4_accuracy, 4),
            "int4_sqnr_db": round(q_rep.int4_sqnr_db, 2),
            "rtl_total_spikes": fpga_res.rtl_total_spikes,
            "mac_bit_exact_match": fpga_res.mac_bit_exact_match,
            "day1_spin_terms": spin_info["term_count"],
        },
        "agent_harness": {
            "fault_injected": agent_rep.fault_injected,
            "detected_class": agent_rep.detected_class,
            "all_invariants_passed": agent_rep.all_invariants_passed,
            "attitude_recovered_deg": round(agent_rep.attitude_recovered_deg, 4),
        },
        "unified_day123_upgrade": {
            "day1_linked": uni_res.day1_linked,
            "day2_linked": uni_res.day2_linked,
            "h2_noisy_err_mha": round(uni_res.h2_noisy_err_mha, 3),
            "h2_zne_err_mha": round(uni_res.h2_zne_err_mha, 3),
            "h2_error_reduction_pct": round(uni_res.h2_error_reduction_pct, 2),
            "day2_grid_min_freq_hz": round(uni_res.day2_grid_min_freq_hz, 3),
            "coupled_16q_noisy_ratio": round(uni_res.coupled_16q_noisy_ratio, 4),
            "coupled_16q_richardson_ratio": round(uni_res.coupled_16q_richardson_ratio, 4),
            "coupled_16q_snn_zne_ratio": round(uni_res.coupled_16q_snn_zne_ratio, 4),
            "coupled_16q_error_reduction_pct": round(uni_res.coupled_16q_error_reduction_pct, 2),
            "rstdp_int4_compression_x": round(uni_res.rstdp_int4_compression_x, 2),
        },
        "artifacts": {k: os.path.basename(v) for k, v in paths.items()},
    }
    with open(os.path.join(out_dir, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.perf_counter() - t0
    console.print(f"\n[bold green]Day 3 Suite Completed in {elapsed:.2f}s -> results/[/bold green]")


if __name__ == "__main__":
    main()
