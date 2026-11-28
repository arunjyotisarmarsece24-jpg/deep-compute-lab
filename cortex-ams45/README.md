# CORTEX-AMS45: 45nm Sub-Threshold Analog-Mixed-Signal Neuromorphic SoC & FPGA HIL Platform

[![Process](https://img.shields.io/badge/PDK-Cadence%20GPDK045%20(45nm%20CMOS)-blue.svg)](#1-system-architecture)
[![Analog & Virtuoso](https://img.shields.io/badge/Virtuoso%20%2F%20Spectre-Sub--Vt%20OTA%20%7C%20DPI--LIF%20%7C%20VCO%20%7C%20IDAC-emerald.svg)](#2-verified-45nm-analog-signoff-metrics-spectre--virtuoso)
[![Mixed-Signal](https://img.shields.io/badge/Xcelium%20AMS-Verilog--RTL%20%2B%20Spectre%20AMSD%20Verified-purple.svg)](#3-mixed-signal-ams-co-simulation-xcelium--spectre)
[![Digital ASIC](https://img.shields.io/badge/Genus%20%2F%20Innovus-100%20MHz%20GDSII%20(%2B6.56%20ns%20Slack)-red.svg)](#4-digital-asic-flow-cadence-genus--innovus-gdsii)
[![FPGA HIL](https://img.shields.io/badge/FPGA%20HIL-Spartan--7%20Arty%20S7%20Closed--Loop%20Ready-orange.svg)](#5-single-fpga-hardware-in-the-loop-hil)

**CORTEX-AMS45** is an end-to-end **45nm Analog-Mixed-Signal (AMS) Neuromorphic System-on-Chip (SoC)** engineered across the full Cadence EDA suite (**Virtuoso IC6.18, Spectre 21.1, Xcelium AMS 22.09, Genus 21.14, Innovus 21.15**) and paired with a **single-FPGA Hardware-in-the-Loop (HIL)** platform.

Unlike purely digital spiking accelerators, CORTEX-AMS45 partitions computation along physical efficiency boundaries:
1. **Sub-Threshold Analog Front-End (`VDD = 0.80 V`)** exploits weak-inversion MOSFET exponential physics ($g_m / I_D = 31.41\text{ V}^{-1}$) for microwatt cortical sensing, log-domain Differential-Pair Integrator (DPI) synaptic dynamics, $g_m\text{-}C$ conditioning, and MTCMOS power gating.
2. **Mixed-Signal Conversion & Plasticity Boundary** bridges digital Spike-Timing-Dependent Plasticity (STDP) weights into analog bias currents via a **6-bit binary-weighted current-steering IDAC** and returns asynchronous analog LIF spikes via **4-phase Address-Event Representation (AER)** arbitration.
3. **Digital Learning & Telemetry ASIC Core** executes causal pair-based STDP (`LTP`/`LTD`), edge-synchronized AER arbitration, MTCMOS idle sleep control, SPI DAC serialization, and `0xA55A` UART host telemetry.

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph ANA["45nm GPDK045 Analog Domain (Virtuoso OA + Spectre, VDD = 0.80 V)"]
        OTA["Sub-Vt Neural OTA<br/>(PMOS 1/f Low-Noise + Miller Rz/Cc)"] --> GMC["2nd-Order Gm-C Filter<br/>(Interdigitated MIM Caps)"]
        IDAC["6-Bit Synaptic Weight IDAC<br/>(0.29 nA - 747.65 nA)"] --> LIF["Sub-Vt DPI-LIF Neuron<br/>+ MTCMOS HVT Sleep Header"]
        VCO["Current-Starved Ring VCO<br/>(58.32 MHz, PSS/Pnoise)"] -. Stochastic Clock .-> LIF
    end

    subgraph DIG["45nm Digital ASIC Core (Genus + Innovus GDSII / FPGA HIL, 100 MHz)"]
        AER["AER Arbiter & 4-Phase Router<br/>(2-Stage Sync + 8-Deep FIFO)"]
        STDP["Pair-Based STDP Engine<br/>(8x 6-Bit Saturating Weights)"]
        CTRL["IDAC & MTCMOS Sleep Ctrl<br/>(SPI Master + ana_sleep)"]
        UART["115200-Baud UART Telemetry<br/>(0xA55A Frame Packetizer)"]
        AER -->|event_valid| STDP
        STDP -->|weights_flat 48b| CTRL
        CTRL -->|spi / count| UART
    end

    LIF -->|spk_out E2L| AER
    CTRL -->|idac_ch0_code 6b L2E| IDAC
    CTRL -->|ana_sleep MTCMOS| LIF
```

### Coverage Across Core Analog/Mixed-Signal IC Disciplines

| Discipline | CORTEX-AMS45 Implementation | Cadence Verification |
| :--- | :--- | :--- |
| **Low-Power Sub-Vt Amplifier** | `analog/spectre/subvt_neural_ota.scs` ($V_{DD}=0.80\text{ V}$, weak inversion) | Spectre DC OP ($g_m/I_D = 31.41\text{ V}^{-1}$) |
| **Op-Amp Stability & Miller Comp.** | Poly nulling resistor $R_z=18\text{ k}\Omega$ + $C_c=800\text{ fF}$ | Spectre AC Bode ($\text{PM} = 74.33^\circ$ TT) |
| **CMOS Analog Filter & Matching** | `analog/spectre/gm_c_synapse_filter.scs` + `mimcap_interdigitated` | Spectre AC ($f_c = 17.30\text{ kHz}$, $2.23\text{ }\mu\text{W}$) |
| **Low-Noise Neural Front-End** | Multi-finger PMOS pair ($24\text{ }\mu\text{m}/0.5\text{ }\mu\text{m}$) | Spectre Noise ($84.0\text{ nV}/\sqrt{\text{Hz}}$ @ 100 kHz) |
| **Ring VCO & Phase Noise** | `analog/spectre/subvt_ring_vco.scs` (5-stage current-starved) | Spectre Tran + Autonomous PSS/Pnoise |
| **Mixed-Signal Verification** | `mixed_signal/ams_tb/cortex_ams_top_tb.vams` + Verilog-A views | Xcelium AMS (`xrun -ams`) + Spectre AMSD |
| **MTCMOS Power Gating** | High-$V_t$ PMOS header (`g45p1hvt`) on `dpi_lif_neuron.scs` | Spectre Tran ($906\times$ active/sleep ratio) |
| **Layout-Aware Design (Virtuoso OA)** | `analog/virtuoso_skill/build_virtuoso_oa.il` (`cortex_ams45_analog`) | Virtuoso IC6.18 common-centroid & MIM arrays |
| **PVT Corner Characterization** | Automated `tt` ($27^\circ\text{C}/0.80\text{V}$), `ff` ($-20^\circ\text{C}/0.88\text{V}$), `ss` ($85^\circ\text{C}/0.72\text{V}$) | Spectre `altergroup` AC/DC corners |
| **RTL-to-GDSII Digital Flow** | `cadence_digital/scripts/run_genus.tcl` + `run_innovus.tcl` | Genus 21.14 + Innovus 21.15 (`gsclib045`) |

---

## 2. Verified 45nm Analog Signoff Metrics (Spectre & Virtuoso)

All five transistor-level netlists in [`analog/spectre/`](analog/spectre/) were simulated in **Cadence Spectre 21.1** (`+aps`) using **GPDK 45nm BSIM4 models** (`/home/install/FOUNDRY/analog/45nm/models/spectre/gpdk045.scs`) and parsed directly from PSF ASCII outputs via [`parse_spectre_metrics.py`](analog/spectre/parse_spectre_metrics.py).

### 2.1 Sub-Threshold Neural OTA (`subvt_neural_ota.scs`) — PVT Corners & Noise

- **Operating Point (TT, $V_{DD} = 0.80\text{ V}$, $27^\circ\text{C}$):**
  - Input pair bias: $I_D = 374.64\text{ nA}$, $g_m = 11.77\text{ }\mu\text{S}$, **$g_m/I_D = 31.41\text{ V}^{-1}$**
  - Sub-threshold bias: $|V_{GS}| = 0.2699\text{ V} < |V_{TH}| = 0.3603\text{ V}$ (**$90.3\text{ mV}$ below threshold**)
  - Total DC power: **$2.599\text{ }\mu\text{W}$**
- **Input-Referred Noise (TT):** $3989.95\text{ nV}/\sqrt{\text{Hz}}$ @ 10 Hz, $457.77\text{ nV}/\sqrt{\text{Hz}}$ @ 1 kHz, **$84.01\text{ nV}/\sqrt{\text{Hz}}$ @ 100 kHz**

| PVT Corner | Supply / Temp | DC Gain (dB) | $-3\text{ dB}$ BW | Unity-Gain BW (MHz) | Phase Margin |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **TT (Nominal)** | $0.80\text{ V}$, $27^\circ\text{C}$ | **51.12 dB** | 5.81 kHz | **2.07 MHz** | **74.33°** |
| **FF (Fast-Fast)** | $0.88\text{ V}$, $-20^\circ\text{C}$ | **51.79 dB** | 6.90 kHz | **2.64 MHz** | **74.18°** |
| **SS (Slow-Slow)** | $0.72\text{ V}$, $+85^\circ\text{C}$ | **48.99 dB** | 5.56 kHz | **1.56 MHz** | **74.02°** |

### 2.2 Sub-Threshold Analog Neuromorphic & Mixed-Signal Blocks

- **DPI-LIF Neuron + MTCMOS Header (`dpi_lif_neuron.scs`):**
  - Active transient spiking power: $46.43\text{ }\mu\text{W}$ (bursting over $100\text{ }\mu\text{s}$), dropping to **$25.04\text{ nW}$** under MTCMOS `g45p1hvt` power gating (**$1854.8\times$ power reduction**).
- **$g_m\text{-}C$ Neural Conditioning Filter (`gm_c_synapse_filter.scs`):**
  - DC Gain = **$20.28\text{ dB}$**, Lowpass cutoff $f_c =$ **$17.30\text{ kHz}$**, DC Power = **$2.23\text{ }\mu\text{W}$** ($2229.13\text{ nW}$).
- **Current-Starved Ring VCO (`subvt_ring_vco.scs`):**
  - Oscillation frequency $f_0 =$ **$58.32\text{ MHz}$** (transient & autonomous PSS converged), Output Pnoise @ 1 MHz relative offset = **$5724.86\text{ nV}/\sqrt{\text{Hz}}$** ($\approx -97.91\text{ dBc/Hz}$ relative to $0.45\text{ V}$ fundamental).
- **6-Bit Current-Steering Weight IDAC (`synapse_idac_6bit.scs`):**
  - Monotonic sub-threshold current steps: Code 0 = `0.29 nA`, Code 1 = `12.15 nA`, Code 16 = `190.04 nA`, Code 32 = `379.82 nA`, Code 48 = `569.65 nA`, Code 63 = `747.65 nA` ($\approx 11.86\text{ nA/LSB}$).

### 2.3 Virtuoso OpenAccess Database (`virtuoso_oa/cortex_ams45_analog`)

Generated programmatically via [`build_virtuoso_oa.il`](analog/virtuoso_skill/build_virtuoso_oa.il) (pure OpenAccess `db*` database calls, attached to `gpdk045` with [`display.drf`](display.drf)):
- `cortex_ams45_analog_top/schematic`: Hierarchical mixed-signal AFE + IDAC + DPI-LIF + VCO top integration
- `subvt_neural_ota/schematic`, `symbol`, `layout` (2×4/2×6 common-centroid PMOS diff-pair + N-well guard ring)
- `dpi_lif_neuron/schematic`, `symbol`, `layout` (DPI synapse + MTCMOS `pmos1v_hvt` header + Axon-Hillock soma)
- `gm_c_synapse_filter/schematic`, `symbol` + `mimcap_interdigitated/layout` (2×2 checkerboard MIM array + Metal4/5 straps)
- `subvt_ring_vco/schematic`, `symbol`, `layout` (5-stage current-starved inverter ring)
- `synapse_idac_6bit/schematic`, `symbol` (binary-weighted 1×–32× current-steering DAC)

---

## 3. Mixed-Signal AMS Co-Simulation (Xcelium + Spectre)

[`cortex_ams_top_tb.vams`](mixed_signal/ams_tb/cortex_ams_top_tb.vams) runs true closed-loop mixed-signal simulation in **Cadence Xcelium 22.09 (`xrun -ams`)** coupled to the **Spectre AMSD** analog engine, connecting Verilog RTL (`cortex_ams45_digital_top`) with behavioral Verilog-A models ([`synapse_idac_6bit.va`](mixed_signal/veriloga/synapse_idac_6bit.va), [`dpi_lif_neuron.va`](mixed_signal/veriloga/dpi_lif_neuron.va)):

```text
[AMS INIT]   t=100000   ch0_idac_code=24
[AMS ACTIVE] t=3460000  spikes=21 ltp=21 ltd=40 ch0_idac_code=63
[AMS SLEEP]  t=5460000  ana_sleep=1 spikes=21 ch0_idac_code=63
PASS: XCELIUM AMS CLOSED-LOOP MIXED-SIGNAL VERIFICATION PASSED!
```

---

## 4. Digital ASIC Flow (Cadence Genus + Innovus GDSII)

Synthesized and placed-and-routed at **100 MHz (`10.0 ns` period)** targeting 45nm `gsclib045` (`typical.lib` / `gsclib045_svt_v4.4`):

| Stage / Metric | Measured Result | Source Report |
| :--- | :--- | :--- |
| **Genus Synthesis Slack (100 MHz)** | **+7.137 ns** (0 violating paths) | [`genus_qor.rpt`](cadence_digital/reports/genus_qor.rpt) |
| **Synthesized Leaf Cells** | **1,765** (391 sequential, 1,374 comb.) | [`genus_qor.rpt`](cadence_digital/reports/genus_qor.rpt) |
| **Innovus Post-Route Setup Slack** | **+6.560 ns** (MET) | [`innovus_postroute_timing.rpt`](cadence_digital/reports/innovus_postroute_timing.rpt) |
| **Core / Die Area** | **13,946.4 µm²** / **19,089.6 µm²** | [`innovus_summary.rpt`](cadence_digital/reports/innovus_summary.rpt) |
| **Post-Route Total Power** | **0.8187 mW** (0.311 µW leakage) | [`innovus_postroute_power.rpt`](cadence_digital/reports/innovus_postroute_power.rpt) |
| **Total Routed Wire Length** | **29,594.3 µm** (Metal1–Metal5) | [`innovus_summary.rpt`](cadence_digital/reports/innovus_summary.rpt) |
| **Physical LVS (`verifyConnectivity`)** | **0 Violations, 0 Warnings** | [`innovus_lvs.rpt`](cadence_digital/reports/innovus_lvs.rpt) |
| **Physical Geometry (`verifyGeometry`)** | **1 Wiring Viol.** (0 Shorts, 0 Overlaps, 0 Antenna) | [`innovus_drc.rpt`](cadence_digital/reports/innovus_drc.rpt) |
| **GDSII / DEF Streamout** | `cortex_ams45_digital.gds` (1.9 MB) | [`cadence_digital/gds/`](cadence_digital/gds/) |

---

## 5. Single-FPGA Hardware-in-the-Loop (HIL)

To demonstrate the full closed-loop neuromorphic architecture on a **single FPGA** (e.g., Digilent Arty S7-50 XC7S50), [`cortex_ams45_fpga_top.v`](fpga/cortex_ams45_fpga_top.v) pairs `cortex_ams45_digital_top` with a switch-selectable fixed-point DPI-LIF shadow emulator ([`digital_lif_emulator.v`](rtl/digital_lif_emulator.v)) while exposing physical Pmod headers (`spi_cs_n/sclk/mosi`, `pmod_idac[5:0]`, `ana_sleep`, `ext_ana_spk`) and 115200-baud UART telemetry.

- **Xcelium Closed-Loop RTL + LIF Emulator Verification ([`tb_fpga_closed_loop.v`](fpga/tb_fpga_closed_loop.v)):**
  - `ch0_weight = 24 -> 60` (`spikes=26`, `ltp=26`, `ltd=21`), MTCMOS `ana_sleep` idle assertion & instant wake-up verified (`PASS`).
- **Vivado Batch Bitstream Flow:** `vivado -mode batch -source fpga/run_vivado_fpga.tcl`

---

## 6. Repository Structure & Reproduction

```text
CORTEX_AMS45/
├── analog/
│   ├── spectre/           # 5 GPDK045 Spectre testbenches + PSF ASCII metrics extractor
│   └── virtuoso_skill/    # SKILL script generating Virtuoso OA schematics & matched layouts
├── mixed_signal/
│   ├── veriloga/          # Behavioral Verilog-A models (DPI-LIF neuron & 6-bit IDAC)
│   └── ams_tb/            # Xcelium AMS + Spectre co-simulation testbench
├── rtl/                   # Synthesizable Verilog-2001 neuromorphic core & LIF shadow emulator
├── cadence_digital/       # SDC, Genus & Innovus TCL scripts, signoff reports, GDSII/DEF
├── fpga/                  # Arty S7-50 wrapper, XDC, Vivado TCL, closed-loop testbench
├── sw/                    # Pure-Python analyzers, plot renderer, FPGA UART monitor & Colab T4 notebook
│   └── CORTEX_AMS45_Colab_T4_Neuromorphic.ipynb
├── virtuoso_oa/           # Generated Virtuoso OpenAccess library (7 cells, 15 OA cellviews)
├── INTERVIEW_DEEP_DIVE.md # MIT Postdoc & NVIDIA interview technical defense guide
└── run_all_verification.sh
```

### Quick Start

```bash
cd /home/dse/CORTEX_AMS45
source setup_env.sh

# Run full 6-stage verification (Spectre -> Virtuoso OA -> Xcelium RTL -> Xcelium AMS -> Genus -> Innovus)
./run_all_verification.sh

# Generate publication waveform & layout PNGs from Spectre PSF + Xcelium VCD + Innovus DEF
python3 sw/generate_visual_plots.py

# Interactive Cadence GUI launchers
./open_virtuoso_gui.sh      # Virtuoso schematics & matched layouts
./open_viva_waveforms.sh    # ViVA Spectre waveform viewer
./open_simvision_gui.sh     # SimVision VCD mixed-signal transitions
./open_innovus_gui.sh       # Innovus 45nm silicon floorplan & routing

# Print verified metrics summary or monitor live FPGA USB-UART telemetry
python3 sw/cortex_host_analyzer.py --all
python3 sw/fpga_uart_monitor.py
```

---

## 7. Verified Waveform & Silicon Layout Gallery

| Sub-Threshold OTA (PVT Corners & Noise) | DPI-LIF Neuron + MTCMOS Power Gating |
| :---: | :---: |
| ![Sub-Vt OTA Bode & Noise](docs/images/01_subvt_ota_bode_pvt.png) | ![DPI-LIF MTCMOS Transient](docs/images/02_dpi_lif_mtcmos_tran.png) |

| $g_m\text{-}C$ Filter & 6-Bit IDAC Linearity | 58.32 MHz Ring VCO (Tran + PSS/Pnoise) |
| :---: | :---: |
| ![Gm-C Filter & IDAC](docs/images/03_gmc_filter_and_idac.png) | ![Ring VCO PSS Pnoise](docs/images/04_ring_vco_pss_pnoise.png) |

| Xcelium AMS Mixed-Signal STDP & AER Transitions | Innovus 45nm Physical Placement (`138.2 x 138.1 um`) |
| :---: | :---: |
| ![Xcelium AMS STDP](docs/images/05_mixed_signal_ams_stdp.png) | ![Innovus Floorplan](docs/images/06_innovus_floorplan_layout.png) |

