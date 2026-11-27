"""NeuroQ-Grid Full Research Benchmark & Telemetry Runner.

Executes all coupled physics, neuromorphic SNN, QAOA Ising, Open-Quantum Kraus noise,
Quantum Kernel cyber-defense, and deep-compute-lab bridge exports locally on CPU/GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from rich.console import Console
from rich.table import Table

from neuroq_grid.bridges.deep_compute_bridge import (
    export_ising_to_deep_compute_spin_op,
    export_snn_weights_q8_8,
)
from neuroq_grid.neuromorphic.neuro_quantum_bridge import NeuroQuantumCoProcessor
from neuroq_grid.viz.plotting import generate_all_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroQ-Grid Neuromorphic-Quantum Benchmark Suite")
    parser.add_argument("--scenario", default="ai_surge_cascade", choices=["ai_surge_cascade", "n2_blackout", "fdia_cyber"])
    parser.add_argument("--qaoa-steps", type=int, default=40)
    args = parser.parse_args()

    console = Console()
    t0 = time.perf_counter()

    console.rule("[bold cyan]NEUROQ-GRID // NEUROMORPHIC-QUANTUM AUTONOMOUS GRID CO-PROCESSOR[/bold cyan]")
    coproc = NeuroQuantumCoProcessor(n_hidden=64, n_qaoa_layers=3, seed=42)

    # Run primary scenario + stress sweep
    res_primary = coproc.run_episode(scenario_kind=args.scenario, qaoa_steps=args.qaoa_steps)
    other_scenarios = [s for s in ("ai_surge_cascade", "n2_blackout", "fdia_cyber") if s != args.scenario]
    all_results = {args.scenario: res_primary}
    for s in other_scenarios:
        all_results[s] = coproc.run_episode(scenario_kind=s, qaoa_steps=args.qaoa_steps)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    viz_info = generate_all_artifacts(res_primary, out_dir=out_dir)

    # Export deep-compute-lab SpinOperator + Spartan-7 Q8.8 FPGA weights
    spin_export = export_ising_to_deep_compute_spin_op(res_primary.ising_problem)
    q88_export = export_snn_weights_q8_8(res_primary.rstdp_weights_final)
    export_payload = {
        "deep_compute_lab_detected": spin_export["deep_compute_lab_detected"],
        "ising_n_qubits": spin_export["n_qubits"],
        "ising_pauli_term_count": spin_export["term_count"],
        "q8_8_weight_shape": q88_export["shape"],
        "q8_8_sample_hex": q88_export["verilog_mem_hex"][:16],
        "scenarios": {},
    }

    table = Table(title="NeuroQ-Grid Multi-Crisis Benchmark Summary", border_style="cyan")
    table.add_column("Scenario", style="bold white")
    table.add_column("Uncontrolled", style="red")
    table.add_column("NeuroQ-Grid", style="green")
    table.add_column("Cold QAOA Ratio", style="magenta")
    table.add_column("Neuro Warm QAOA", style="bold cyan")
    table.add_column("S(A:B) bits", style="yellow")
    table.add_column("SNN Energy Gain", style="bold green")

    for name, r in all_results.items():
        u_stat = f"BLACKOUT ({int(r.uncontrolled_trips[-1])} trips)" if r.uncontrolled_blackout else f"STRESS ({int(r.uncontrolled_trips[-1])} trips)"
        nq_stat = f"BLACKOUT ({int(r.neuroq_trips[-1])} trips)" if r.neuroq_blackout else f"STABILIZED ({int(r.neuroq_trips[-1])} trips)"
        table.add_row(
            name,
            u_stat,
            nq_stat,
            f"{r.qaoa_cold_result.approx_ratio * 100:.2f}%",
            f"{r.qaoa_warm_result.approx_ratio * 100:.2f}%",
            f"{r.qaoa_warm_result.entanglement_entropy:.3f}",
            f"{r.energy_telemetry.energy_reduction_factor:.1f}x",
        )
        export_payload["scenarios"][name] = {
            "uncontrolled_blackout": r.uncontrolled_blackout,
            "neuroq_blackout": r.neuroq_blackout,
            "uncontrolled_min_freq_hz": float(np.min(r.uncontrolled_freq_hz)),
            "neuroq_min_freq_hz": float(np.min(r.neuroq_freq_hz)),
            "cold_qaoa_approx_ratio": r.qaoa_cold_result.approx_ratio,
            "warm_qaoa_approx_ratio": r.qaoa_warm_result.approx_ratio,
            "entanglement_entropy_bits": r.qaoa_warm_result.entanglement_entropy,
            "snn_energy_reduction_x": r.energy_telemetry.energy_reduction_factor,
            "snn_sparsity_ratio": r.energy_telemetry.sparsity_ratio,
        }

    export_payload["quantum_kernel_cyber_defense"] = viz_info["quantum_kernel_metrics"]
    with open(os.path.join(out_dir, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)

    elapsed = time.perf_counter() - t0
    console.print(table)
    console.print(f"\n[bold green]Quantum Kernel FDIA Cyber-Defense Test Accuracy:[/bold green] {viz_info['quantum_kernel_metrics']['accuracy']*100:.1f}%")
    console.print(f"[bold cyan]deep-compute-lab Bridge Linked:[/bold cyan] {spin_export['deep_compute_lab_detected']} | Ising Pauli Terms: {spin_export['term_count']} | Q8.8 RTL Weights: {q88_export['n_params']}")
    console.print(f"[bold yellow]Artifacts saved to:[/bold yellow] {out_dir}")
    console.print(f"[bold white]Completed full suite in {elapsed:.2f}s[/bold white]")


if __name__ == "__main__":
    main()
