#!/usr/bin/env python3
"""
CORTEX-AMS45 // Host Neuromorphic Telemetry & Verification Analyzer
Works completely standalone (pure Python stdlib, no numpy/matplotlib required).
Modes:
  1. --parse-spectre : Summarizes Spectre GPDK045 analog/mixed-signal metrics
  2. --parse-rtl-log : Parses Xcelium RTL or AMS logs and prints learning summary
  3. --demo-raster   : Simulates/displays ASCII spike raster & STDP weight curve
"""
import argparse
import json
import os
import re
import subprocess
import sys

PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run_spectre_summary():
    parser_py = os.path.join(PROJ_ROOT, "analog", "spectre", "parse_spectre_metrics.py")
    out = subprocess.check_output([sys.executable, parser_py], text=True)
    data = json.loads(out)
    print("\n=== CORTEX-AMS45 // 45nm GPDK045 Spectre Analog Signoff Summary ===")
    ota = data.get("subvt_neural_ota", {})
    if ota:
        print(f"  [Sub-Vt OTA] VDD={ota['vdd_v']}V | Id={ota['id_input_nA']}nA | gm/Id={ota['gm_over_Id_invV']} V^-1 | Power={ota['power_uW']} uW")
        for corner in ["tt", "ff_m20C_0p88V", "ss_p85C_0p72V"]:
            c = ota.get(corner, {})
            print(f"    Corner {corner:15s}: Gain={c.get('dc_gain_db')} dB | UGBW={c.get('ugbw_hz')} Hz | PM={c.get('phase_margin_deg')} deg")
        ns = ota.get("input_referred_noise_nV_rtHz", {})
        print(f"    Input-Referred Noise : 10Hz={ns.get('10Hz')} | 1kHz={ns.get('1kHz')} | 100kHz={ns.get('100kHz')} nV/rtHz")
    lif = data.get("dpi_lif_neuron", {})
    if lif:
        print(f"  [DPI-LIF + MTCMOS] Spikes={lif['total_spikes_in_100us']} | Active={lif['avg_active_power_uW']} uW | Sleep={lif['avg_mtcmos_sleep_power_nW']} nW ({lif['leakage_reduction_ratio']}x cut)")
    filt = data.get("gm_c_synapse_filter", {})
    if filt:
        print(f"  [Gm-C Bio-Filter]  Power={filt['power_nW']} nW | fc={filt['lowpass_fc_hz']} Hz | DC Gain={filt['dc_gain_db']} dB")
    vco = data.get("subvt_ring_vco", {})
    if vco:
        print(f"  [Sub-Vt Ring VCO]  f0={vco['tran_osc_freq_MHz']} MHz | Pnoise@1MHz={vco['pnoise_1MHz_nV_rtHz']} nV/rtHz (~{vco['pnoise_1MHz_est_dBc_Hz']} dBc/Hz)")
    idac = data.get("synapse_idac_6bit_nA", {})
    if idac:
        print(f"  [6-Bit Weight IDAC] " + " | ".join(f"{k}={v}nA" for k, v in idac.items()))


def parse_sim_logs():
    print("\n=== CORTEX-AMS45 // Digital & Mixed-Signal Verification Logs ===")
    for label, rel_path in [
        ("Xcelium RTL+LIF Closed-Loop", "sim_rtl.log"),
        ("Xcelium AMS Mixed-Signal", os.path.join("mixed_signal", "ams_tb", "xcelium_ams.log")),
    ]:
        p = os.path.join(PROJ_ROOT, rel_path)
        if os.path.isfile(p):
            print(f"  [{label}]")
            with open(p, "r", errors="ignore") as f:
                for line in f:
                    if any(tag in line for tag in ("[INIT]", "[ACTIVE]", "[SLEEP]", "[WAKEUP]", "[AMS ", "PASS:", "FAIL:")):
                        print("   ", line.strip())


def main():
    ap = argparse.ArgumentParser(description="CORTEX-AMS45 Analyzer")
    ap.add_argument("--all", action="store_true", help="Print Spectre + RTL/AMS summaries")
    args = ap.parse_args()
    run_spectre_summary()
    parse_sim_logs()


if __name__ == "__main__":
    main()
