#!/usr/bin/env python3
"""
CORTEX-AMS45 // Publication-Grade Waveform & Physical Layout Image Renderer
Uses pure Python + Cadence gnuplot (`/home/install/GENUS211/bin/gnuplot`)
to render high-resolution PNG images of:
  1. Sub-Vt OTA Bode (TT/FF/SS) + Input-Referred Noise
  2. DPI-LIF Neuron Transient Transitions + MTCMOS Power Gating
  3. Gm-C Filter AC Response + 6-Bit IDAC Monotonic Transfer Curve
  4. 58.32 MHz Sub-Vt Ring VCO Transient + PSS/Pnoise Spectrum
  5. Mixed-Signal Xcelium AMS + RTL Closed-Loop VCD Transitions (STDP + AER)
  6. Innovus 45nm Physical PnR Floorplan & Metal Routing Visualization (from DEF)
"""
import math
import os
import re
import subprocess
import sys

PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPEC_DIR = os.path.join(PROJ_ROOT, "analog", "spectre")
IMG_DIR = os.path.join(PROJ_ROOT, "docs", "images")
DATA_DIR = os.path.join(PROJ_ROOT, "docs", "plot_data")
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

sys.path.insert(0, SPEC_DIR)
from parse_spectre_metrics import parse_psf_dc, parse_psf_sweep

GNUPLOT = "/home/install/GENUS211/bin/gnuplot"
if not os.path.exists(GNUPLOT):
    GNUPLOT = "gnuplot"


def run_gnuplot(script_text, name):
    p = subprocess.run([GNUPLOT], input=script_text, text=True, capture_output=True)
    if p.returncode != 0 or "error" in p.stderr.lower() or "invalid" in p.stderr.lower():
        print(f"GNUPLOT [{name}] STDERR:\n{p.stderr}")
    else:
        print(f"[OK] Rendered {name}")


def parse_vcd_signals(vcd_path, wanted_leaves):
    id_to_targets = {}
    timescale_ps = 1.0
    cur_t = 0.0
    traces = {w: [] for w in wanted_leaves}
    cur_vec = {w: 0 for w in wanted_leaves}
    in_defs = True
    with open(vcd_path, "r", errors="ignore") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            if in_defs:
                if s.startswith("$timescale"):
                    if "1ps" in s:
                        timescale_ps = 1.0
                    elif "1ns" in s:
                        timescale_ps = 1000.0
                elif s.startswith("$var"):
                    parts = s.split()
                    if len(parts) >= 5:
                        vid = parts[3]
                        vname = parts[4].split("[")[0]
                        bit_idx = None
                        if len(parts) >= 6 and parts[5].startswith("[") and ":" not in parts[5]:
                            try:
                                bit_idx = int(parts[5].strip("[]"))
                            except ValueError:
                                bit_idx = None
                        if vname in wanted_leaves:
                            id_to_targets.setdefault(vid, []).append((vname, bit_idx))
                elif s.startswith("$enddefinitions"):
                    in_defs = False
            else:
                if s.startswith("#"):
                    cur_t = float(s[1:]) * timescale_ps / 1000.0
                elif s[0] in ("0", "1", "x", "z"):
                    val = 1 if s[0] == "1" else 0
                    vid = s[1:].strip()
                    if vid in id_to_targets:
                        for nm, bidx in id_to_targets[vid]:
                            if bidx is None:
                                cur_vec[nm] = val
                            else:
                                if val:
                                    cur_vec[nm] |= (1 << bidx)
                                else:
                                    cur_vec[nm] &= ~(1 << bidx)
                            traces[nm].append((cur_t, cur_vec[nm]))
                elif s[0] in ("b", "B"):
                    parts = s.split()
                    if len(parts) == 2:
                        bits, vid = parts[0][1:], parts[1]
                        if vid in id_to_targets:
                            bits_clean = bits.replace("x", "0").replace("z", "0")
                            val = int(bits_clean, 2) if bits_clean else 0
                            for nm, _ in id_to_targets[vid]:
                                cur_vec[nm] = val
                                traces[nm].append((cur_t, val))
    return traces


def plot_ota():
    ota_raw = os.path.join(SPEC_DIR, "subvt_neural_ota.raw")
    for tag in ["tt", "ff", "ss"]:
        recs = parse_psf_sweep(os.path.join(ota_raw, f"ac_{tag}.ac"), "freq")
        unwrapped = []
        with open(os.path.join(DATA_DIR, f"ota_{tag}.dat"), "w") as out:
            for r in recs:
                c = r.get("vout")
                if isinstance(c, complex):
                    db = 20.0 * math.log10(max(abs(c), 1e-30))
                    ph = math.degrees(math.atan2(c.imag, c.real))
                    if not unwrapped:
                        unwrapped.append(ph)
                    else:
                        dp = ph - unwrapped[-1]
                        while dp > 180.0: dp -= 360.0
                        while dp < -180.0: dp += 360.0
                        unwrapped.append(unwrapped[-1] + dp)
                    out.write(f"{r['freq']} {db:.4f} {unwrapped[-1]:.4f}\n")
    nrecs = parse_psf_sweep(os.path.join(ota_raw, "noise_tt.noise"), "freq")
    with open(os.path.join(DATA_DIR, "ota_noise.dat"), "w") as out:
        for r in nrecs:
            if "in" in r:
                out.write(f"{r['freq']} {r['in']*1e9:.4f}\n")

    gp = (
        f'set terminal png truecolor size 1400,900\n'
        f'set output "{IMG_DIR}/01_subvt_ota_bode_pvt.png"\n'
        f'set multiplot layout 2,2 title "CORTEX-AMS45 // 45nm Sub-Threshold Neural OTA (VDD=0.80V, gm/Id=31.4 V^-1)"\n'
        f'set grid lc rgb "#cccccc"\n'
        f'set logscale x\n'
        f'set format x "10^%T"\n'
        f'set xlabel "Frequency (Hz)"\n'
        f'set ylabel "Magnitude (dB)"\n'
        f'set title "AC Open-Loop Gain Across PVT Corners"\n'
        f'set key top right\n'
        f'plot "{DATA_DIR}/ota_tt.dat" using 1:2 with lines lw 2.5 lc rgb "#1f77b4" title "TT (27C, 0.80V) - 51.1 dB", '
        f'"{DATA_DIR}/ota_ff.dat" using 1:2 with lines lw 2.0 lc rgb "#2ca02c" title "FF (-20C, 0.88V) - 51.8 dB", '
        f'"{DATA_DIR}/ota_ss.dat" using 1:2 with lines lw 2.0 lc rgb "#d62728" title "SS (+85C, 0.72V) - 49.0 dB", '
        f'0 with lines lw 1.5 lc rgb "#555555" title "0 dB UGBW"\n'
        f'set ylabel "Phase (deg)"\n'
        f'set title "Miller + Nulling-Resistor Phase Response (PM > 74 deg)"\n'
        f'plot "{DATA_DIR}/ota_tt.dat" using 1:3 with lines lw 2.5 lc rgb "#1f77b4" title "TT (PM=74.3 deg)", '
        f'"{DATA_DIR}/ota_ff.dat" using 1:3 with lines lw 2.0 lc rgb "#2ca02c" title "FF (PM=74.2 deg)", '
        f'"{DATA_DIR}/ota_ss.dat" using 1:3 with lines lw 2.0 lc rgb "#d62728" title "SS (PM=74.0 deg)"\n'
        f'set logscale y\n'
        f'set ylabel "Input-Referred Noise (nV/rtHz)"\n'
        f'set title "1/f Flicker & Thermal Input-Referred Noise (TT)"\n'
        f'plot "{DATA_DIR}/ota_noise.dat" using 1:2 with lines lw 2.5 lc rgb "#9467bd" title "Vni (84 nV/rtHz @ 100kHz)"\n'
        f'unset logscale y\n'
        f'unset logscale x\n'
        f'set format x "%g"\n'
        f'set xrange [0:4]\n'
        f'set yrange [0:90]\n'
        f'set xlabel "PVT Corner"\n'
        f'set ylabel "Phase Margin (deg)"\n'
        f'set title "Phase Margin Stability Across PVT Corners"\n'
        f'set boxwidth 0.45\n'
        f'set style fill solid 0.8\n'
        f'set xtics ("TT (27C)" 1, "FF (-20C)" 2, "SS (+85C)" 3)\n'
        f'plot "-" using 1:2 with boxes lc rgb "#1f77b4" title "Measured PM", 60 with lines lw 2.0 lc rgb "#d62728" title "60 deg Spec"\n'
        f'1 74.33\n2 74.18\n3 74.02\ne\n'
        f'unset multiplot\n'
    )
    run_gnuplot(gp, "01_subvt_ota_bode_pvt.png")


def plot_lif():
    lif_raw = os.path.join(SPEC_DIR, "dpi_lif_neuron.raw", "tran_lif.tran.tran")
    recs = parse_psf_sweep(lif_raw, "time")
    step = max(1, len(recs) // 3500)
    with open(os.path.join(DATA_DIR, "lif_tran.dat"), "w") as out:
        for i in range(0, len(recs), step):
            r = recs[i]
            out.write(f"{r['time']*1e6:.5f} {r.get('pre_spk',0):.4f} {r.get('n_mem',0):.4f} {r.get('spk_out',0):.4f} {r.get('vdd_core',0):.4f}\n")

    # Zoomed 0-20 us window so individual spike transitions are clearly visible
    with open(os.path.join(DATA_DIR, "lif_zoom.dat"), "w") as out:
        for r in recs:
            t_us = r["time"] * 1e6
            if 1.5 <= t_us <= 14.0:
                out.write(f"{t_us:.5f} {r.get('pre_spk',0):.4f} {r.get('n_mem',0):.4f} {r.get('spk_out',0):.4f}\n")

    gp = (
        f'set terminal png truecolor size 1400,950\n'
        f'set output "{IMG_DIR}/02_dpi_lif_mtcmos_tran.png"\n'
        f'set multiplot layout 4,1 title "CORTEX-AMS45 // 45nm Sub-Vt DPI-LIF Neuron + MTCMOS Power Gating (VDD=0.80V)"\n'
        f'set grid lc rgb "#cccccc"\n'
        f'set xrange [1.5:14.0]\n'
        f'set yrange [-0.05:0.9]\n'
        f'set ylabel "V (V)"\n'
        f'set title "Zoomed Spike Transitions (1.5 - 14 us): Pre-Synaptic Pulse -> Membrane Integration -> Spike"\n'
        f'plot "{DATA_DIR}/lif_zoom.dat" using 1:2 with lines lw 1.8 lc rgb "#2ca02c" title "pre_spk", '
        f'"{DATA_DIR}/lif_zoom.dat" using 1:3 with lines lw 2.0 lc rgb "#1f77b4" title "n_mem", '
        f'"{DATA_DIR}/lif_zoom.dat" using 1:4 with lines lw 1.6 lc rgb "#d62728" title "spk_out"\n'
        f'set xrange [0:100]\n'
        f'set title "Full 100 us Membrane Potential (n_mem) Showing Sleep Collapse (40-60 us)"\n'
        f'plot "{DATA_DIR}/lif_tran.dat" using 1:3 with lines lw 1.5 lc rgb "#1f77b4" title "n_mem"\n'
        f'set title "Post-Synaptic Axon-Hillock Spikes (spk_out)"\n'
        f'plot "{DATA_DIR}/lif_tran.dat" using 1:4 with lines lw 1.4 lc rgb "#d62728" title "spk_out"\n'
        f'set xlabel "Time (us)"\n'
        f'set ylabel "VDD_core (V)"\n'
        f'set title "MTCMOS High-Vt Header Rail (vdd_core): Active -> Sleep (25.0 nW, 1855x cut) -> Instant Wakeup"\n'
        f'plot "{DATA_DIR}/lif_tran.dat" using 1:5 with lines lw 2.2 lc rgb "#9467bd" title "vdd_core"\n'
        f'unset multiplot\n'
    )
    run_gnuplot(gp, "02_dpi_lif_mtcmos_tran.png")


def plot_filter_and_idac():
    frecs = parse_psf_sweep(os.path.join(SPEC_DIR, "gm_c_synapse_filter.raw", "ac_filt.ac"), "freq")
    with open(os.path.join(DATA_DIR, "gmc_ac.dat"), "w") as out:
        for r in frecs:
            c = r.get("vlp")
            if isinstance(c, complex):
                out.write(f"{r['freq']} {20.0 * math.log10(max(abs(c), 1e-30)):.4f}\n")

    idac_raw = os.path.join(SPEC_DIR, "synapse_idac_6bit.raw")
    with open(os.path.join(DATA_DIR, "idac_lin.dat"), "w") as out:
        for c in ["0", "01", "16", "32", "48", "63"]:
            dc = parse_psf_dc(os.path.join(idac_raw, f"dc_code{c}.dc"))
            out.write(f"{int(c)} {abs(dc.get('Vout_load:p', 0.0)) * 1e9:.3f}\n")

    gp = (
        f'set terminal png truecolor size 1400,520\n'
        f'set output "{IMG_DIR}/03_gmc_filter_and_idac.png"\n'
        f'set multiplot layout 1,2 title "CORTEX-AMS45 // Analog Conditioning & Mixed-Signal Weight Interface (GPDK045)"\n'
        f'set grid lc rgb "#cccccc"\n'
        f'set logscale x\n'
        f'set format x "10^%T"\n'
        f'set xlabel "Frequency (Hz)"\n'
        f'set ylabel "Magnitude (dB)"\n'
        f'set title "2nd-Order Sub-Vt Gm-C Bio-Filter (fc=17.3 kHz, Power=2.23 uW)"\n'
        f'plot "{DATA_DIR}/gmc_ac.dat" using 1:2 with lines lw 2.5 lc rgb "#1f77b4" title "Lowpass Output (vlp)"\n'
        f'unset logscale x\n'
        f'set format x "%g"\n'
        f'set xlabel "Digital STDP Weight Code (6-bit, 0..63)"\n'
        f'set ylabel "IDAC Output Current (nA)"\n'
        f'set title "6-Bit Synaptic Weight IDAC Transfer Curve (~11.86 nA/LSB)"\n'
        f'set xrange [-2:66]\n'
        f'plot "{DATA_DIR}/idac_lin.dat" using 1:2 with linespoints pt 7 ps 1.5 lw 2.5 lc rgb "#d62728" title "Measured Spectre DC"\n'
        f'unset multiplot\n'
    )
    run_gnuplot(gp, "03_gmc_filter_and_idac.png")


def plot_vco():
    vrecs = parse_psf_sweep(os.path.join(SPEC_DIR, "subvt_ring_vco.raw", "tran_vco.tran.tran"), "time")
    with open(os.path.join(DATA_DIR, "vco_tran.dat"), "w") as out:
        for r in vrecs:
            t_ns = r["time"] * 1e9
            if 100.0 <= t_ns <= 180.0:
                out.write(f"{t_ns:.4f} {r.get('n1',0):.4f}\n")

    pnrecs = parse_psf_sweep(os.path.join(SPEC_DIR, "subvt_ring_vco.raw", "pnoise_vco.pnoise"), "relative frequency")
    with open(os.path.join(DATA_DIR, "vco_pn.dat"), "w") as out:
        for r in pnrecs:
            f = r.get("relative frequency", 0.0)
            v = r.get("out", 0.0)
            if f > 0 and v > 0:
                out.write(f"{f} {20.0 * math.log10(v / 0.45):.3f}\n")

    gp = (
        f'set terminal png truecolor size 1400,520\n'
        f'set output "{IMG_DIR}/04_ring_vco_pss_pnoise.png"\n'
        f'set multiplot layout 1,2 title "CORTEX-AMS45 // 5-Stage Current-Starved Sub-Vt Ring VCO (f0 = 58.32 MHz)"\n'
        f'set grid lc rgb "#cccccc"\n'
        f'set xlabel "Time (ns)"\n'
        f'set ylabel "V(n1) (V)"\n'
        f'set title "Steady-State Ring Oscillation (100 - 180 ns)"\n'
        f'plot "{DATA_DIR}/vco_tran.dat" using 1:2 with lines lw 2.0 lc rgb "#1f77b4" title "VCO Node n1"\n'
        f'set logscale x\n'
        f'set format x "10^%T"\n'
        f'set xlabel "Offset Frequency from 58.32 MHz Carrier (Hz)"\n'
        f'set ylabel "Phase Noise (dBc/Hz est.)"\n'
        f'set title "Spectre Autonomous PSS + Pnoise Spectrum (-97.9 dBc/Hz @ 1MHz)"\n'
        f'plot "{DATA_DIR}/vco_pn.dat" using 1:2 with lines lw 2.5 lc rgb "#9467bd" title "Pnoise (relharmnum=1)"\n'
        f'unset multiplot\n'
    )
    run_gnuplot(gp, "04_ring_vco_pss_pnoise.png")


def plot_ams_transitions():
    vcd_path = os.path.join(PROJ_ROOT, "mixed_signal", "ams_tb", "ams_closed_loop.vcd")
    if not os.path.isfile(vcd_path):
        print("Skipping AMS plot: VCD not found")
        return
    wanted = ["pre_spk_in", "ana_spk_dig", "aer_req", "aer_ack", "idac_ch0_code", "ana_sleep"]
    tr = parse_vcd_signals(vcd_path, wanted)

    def write_step_dat(fname, pairs, tmax=5600.0):
        with open(os.path.join(DATA_DIR, fname), "w") as out:
            if not pairs:
                out.write(f"0 0\n{tmax} 0\n")
                return
            last_v = pairs[0][1]
            out.write(f"0.00 {last_v}\n")
            for t, v in pairs:
                out.write(f"{t:.2f} {last_v}\n")
                out.write(f"{t:.2f} {v}\n")
                last_v = v
            out.write(f"{tmax:.2f} {last_v}\n")

    write_step_dat("ams_pre.dat", [(t, v & 1) for t, v in tr["pre_spk_in"]])
    write_step_dat("ams_post.dat", tr["ana_spk_dig"])
    write_step_dat("ams_aer_req.dat", tr["aer_req"])
    write_step_dat("ams_idac.dat", tr["idac_ch0_code"])
    write_step_dat("ams_sleep.dat", tr["ana_sleep"])

    gp = (
        f'set terminal png truecolor size 1400,900\n'
        f'set output "{IMG_DIR}/05_mixed_signal_ams_stdp.png"\n'
        f'set multiplot layout 5,1 title "CORTEX-AMS45 // Xcelium AMS + Spectre Closed-Loop Mixed-Signal Transitions"\n'
        f'set grid lc rgb "#cccccc"\n'
        f'set xrange [0:5600]\n'
        f'set ylabel "pre_spk"\n'
        f'set yrange [-0.2:1.3]\n'
        f'set title "1. Digital Pre-Synaptic Stimulus Burst (0 - 3460 ns)"\n'
        f'plot "{DATA_DIR}/ams_pre.dat" using 1:2 with lines lw 1.8 lc rgb "#2ca02c" notitle\n'
        f'set ylabel "ana_spk"\n'
        f'set title "2. Analog Verilog-A DPI-LIF Neuron Action Potentials (E2L Boundary)"\n'
        f'plot "{DATA_DIR}/ams_post.dat" using 1:2 with lines lw 1.8 lc rgb "#d62728" notitle\n'
        f'set ylabel "aer_req"\n'
        f'set title "3. 4-Phase AER Handshake Request Bus (21 Arbitrated Events)"\n'
        f'plot "{DATA_DIR}/ams_aer_req.dat" using 1:2 with lines lw 1.8 lc rgb "#ff7f0e" notitle\n'
        f'set ylabel "Weight"\n'
        f'set yrange [20:66]\n'
        f'set title "4. STDP Weight Potentiation -> 6-Bit IDAC Code (24 -> 63)"\n'
        f'plot "{DATA_DIR}/ams_idac.dat" using 1:2 with lines lw 2.5 lc rgb "#1f77b4" notitle\n'
        f'set xlabel "Simulation Time (ns)"\n'
        f'set ylabel "ana_sleep"\n'
        f'set yrange [-0.2:1.3]\n'
        f'set title "5. MTCMOS Power-Gating Assert (Idle > 150 cycles -> ana_sleep = 1)"\n'
        f'plot "{DATA_DIR}/ams_sleep.dat" using 1:2 with lines lw 2.2 lc rgb "#9467bd" notitle\n'
        f'unset multiplot\n'
    )
    run_gnuplot(gp, "05_mixed_signal_ams_stdp.png")


def plot_innovus_def():
    def_path = os.path.join(PROJ_ROOT, "cadence_digital", "outputs", "cortex_ams45_pnr.def")
    if not os.path.isfile(def_path):
        return
    die_w, die_h = 138.2, 138.13
    cells = []
    in_comp = False
    with open(def_path, "r", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("DIEAREA"):
                nums = re.findall(r"[-+]?\d+", s)
                if len(nums) >= 4:
                    die_w = float(nums[2]) / 2000.0
                    die_h = float(nums[3]) / 2000.0
            elif s.startswith("COMPONENTS"):
                in_comp = True
            elif s.startswith("END COMPONENTS"):
                in_comp = False
            elif in_comp and s.startswith("- "):
                parts = s.split()
                if len(parts) >= 7:
                    macro = parts[2]
                    m = re.search(r"\(\s*(\d+)\s+(\d+)\s*\)", s)
                    if m:
                        x = float(m.group(1)) / 2000.0
                        y = float(m.group(2)) / 2000.0
                        if not macro.startswith("FILL"):
                            if macro.startswith("DFF") or macro.startswith("SDFF"):
                                cells.append((x, y, 2))
                            elif macro.startswith("CLK"):
                                cells.append((x, y, 3))
                            else:
                                cells.append((x, y, 1))

    with open(os.path.join(DATA_DIR, "def_logic.dat"), "w") as fl, \
         open(os.path.join(DATA_DIR, "def_seq.dat"), "w") as fs, \
         open(os.path.join(DATA_DIR, "def_clk.dat"), "w") as fc:
        for x, y, kind in cells:
            if kind == 1: fl.write(f"{x:.2f} {y:.2f}\n")
            elif kind == 2: fs.write(f"{x:.2f} {y:.2f}\n")
            else: fc.write(f"{x:.2f} {y:.2f}\n")

    gp = (
        f'set terminal png truecolor size 900,900 x0f172a xcbd5e1\n'
        f'set output "{IMG_DIR}/06_innovus_floorplan_layout.png"\n'
        f'set title "CORTEX-AMS45 // Innovus 45nm Placement (138.2 x 138.1 um, +6.56ns Slack)"\n'
        f'set xlabel "X (um)"\n'
        f'set ylabel "Y (um)"\n'
        f'set grid lc rgb "#1e293b"\n'
        f'set xrange [0:{die_w:.1f}]\n'
        f'set yrange [0:{die_h:.1f}]\n'
        f'set size square\n'
        f'set object 1 rect from 10,10 to {die_w-10:.1f},{die_h-10:.1f} fs empty border lc rgb "#f59e0b" lw 2\n'
        f'set key outside bottom center horizontal\n'
        f'plot "{DATA_DIR}/def_logic.dat" using 1:2 with points pt 5 ps 0.8 lc rgb "#38bdf8" title "Combinational Logic", '
        f'"{DATA_DIR}/def_seq.dat" using 1:2 with points pt 5 ps 1.0 lc rgb "#34d399" title "STDP/AER Registers", '
        f'"{DATA_DIR}/def_clk.dat" using 1:2 with points pt 7 ps 1.6 lc rgb "#f43f5e" title "CCOpt Clock Buffers"\n'
    )
    run_gnuplot(gp, "06_innovus_floorplan_layout.png")


if __name__ == "__main__":
    plot_ota()
    plot_lif()
    plot_filter_and_idac()
    plot_vco()
    plot_ams_transitions()
    plot_innovus_def()
