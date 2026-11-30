import os
import shutil
import subprocess
import tempfile

from astroq_neuro.bridges.fpga_hil_bridge import (
    export_fpga_mem_and_verify_rtl,
    export_spacecraft_ising_spin_op,
)
from astroq_neuro.neuromorphic.quantization import evaluate_quantized_detector
from astroq_neuro.quantum.zne_mitigator import build_spacecraft_allocation_qubo
from astroq_neuro.space_ml.anomaly_detector import benchmark_tiny_vs_heavy_detector
from astroq_neuro.space_ml.spacecraft_physics import generate_spacecraft_telemetry_dataset


def test_int4_quantization_and_fpga_mem_rtl_verification(tmp_path):
    _, tiny, _ = benchmark_tiny_vs_heavy_detector(n_per_class=40, epochs=28, seed=42)
    X, y = generate_spacecraft_telemetry_dataset(n_per_class=40, window_len=32, seed=42)
    qrep = evaluate_quantized_detector(tiny, X, y)
    assert qrep.compression_fp32_to_int4 >= 7.9
    assert qrep.fits_spartan7_bram is True
    assert qrep.int4_accuracy >= 0.75

    fpga = export_fpga_mem_and_verify_rtl(tiny.head.weight.detach().numpy(), out_dir=str(tmp_path), n_cycles=48)
    assert os.path.isfile(fpga.q8_8_mem_path)
    assert os.path.isfile(fpga.int4_mem_path)
    assert fpga.mac_bit_exact_match is True
    assert fpga.rtl_total_spikes > 0

    prob = build_spacecraft_allocation_qubo(n_qubits=10, seed=42)
    spin_info = export_spacecraft_ising_spin_op(prob)
    assert spin_info["term_count"] > 10
    assert spin_info["day1_detected"] is True


def test_icarus_verilog_rtl_simulation_if_installed():
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        return

    day3_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    day1_rtl = os.path.abspath(os.path.join(day3_dir, "..", "..", "day1", "gpu-quantum-sim", "hardware", "rtl"))
    # Ensure results/*.mem exist for $readmemh
    mem_dir = os.path.join(day3_dir, "results")
    if not os.path.isfile(os.path.join(mem_dir, "weights_q8_8.mem")):
        import numpy as np
        export_fpga_mem_and_verify_rtl(np.ones(64) * 0.25, out_dir=mem_dir, n_cycles=16)

    with tempfile.TemporaryDirectory() as td:
        vvp_out = os.path.join(td, "astroq_tb.vvp")
        cmd_compile = [
            iverilog,
            "-g2001",
            "-o",
            vvp_out,
            os.path.join(day3_dir, "rtl", "quantized_synapse_mac.v"),
            os.path.join(day3_dir, "rtl", "astroq_lif_zne_tb.v"),
            os.path.join(day1_rtl, "lif_neuron_q8_8.v"),
            os.path.join(day1_rtl, "quantum_phase_accumulator.v"),
        ]
        res_c = subprocess.run(cmd_compile, cwd=day3_dir, capture_output=True, text=True, check=True)
        res_r = subprocess.run([vvp, vvp_out], cwd=day3_dir, capture_output=True, text=True, check=True)
        assert "[TB PASS]" in res_r.stdout, res_r.stdout + res_c.stderr
