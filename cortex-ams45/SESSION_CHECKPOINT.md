# CORTEX-AMS45 // Session Checkpoint & Resume Guide

**Date:** November 28, 2026  
**Conversation ID:** `ae10b9d2-4469-432f-89fd-68cea91f7a9f`  
**Host Server:** `dtiresearch.iitbhu.ac.in`  
**User:** `dse`  
**Local Project Directory:** `/home/dse/CORTEX_AMS45`  
**GitHub Repository:** `https://github.com/arunjyotisarmarsece24-jpg/deep-compute-lab`  
**GitHub Subfolder:** `cortex-ams45/`  
**Active Branch:** `main`  

---

## 1. Quick-Load Cadence Environment

```bash
cd /home/dse/CORTEX_AMS45
source setup_env.sh
```

## 2. One-Click Interactive Cadence GUI Viewers

```bash
# 1. Virtuoso Schematics, Symbols & Matched Layouts (cortex_ams45_analog):
./open_virtuoso_gui.sh
#    -> Inside Virtuoso CIW, run to plot Spectre waveforms in ViVA:
#       load("analog/virtuoso_skill/plot_results_in_viva.il")

# 2. Cadence ViVA Waveform Viewer (Spectre .raw datasets):
./open_viva_waveforms.sh

# 3. Cadence Genus Synthesized 45nm Gate-Level Netlist GUI:
./open_genus_gui.sh

# 4. Cadence Innovus 45nm Physical Place & Route Layout GUI:
./open_innovus_gui.sh

# 5. Cadence SimVision Mixed-Signal AMS & RTL Transitions (VCD):
./open_simvision_gui.sh
```

## 3. Automated Verification & Plot Regeneration

```bash
# Run all 7 stages (Spectre -> Virtuoso OA -> Xcelium RTL/UART -> Xcelium AMS -> Genus -> Innovus -> PNG Plots):
./run_all_verification.sh

# Print summary metrics from Spectre, Xcelium RTL, and Xcelium AMS:
python3 sw/cortex_host_analyzer.py --all
```

## 4. Arty S7 FPGA HIL & Google Colab T4

```bash
# On local PC with Vivado + Arty S7 connected:
vivado -mode batch -source fpga/run_vivado_fpga.tcl
python sw/fpga_uart_monitor.py --port COM4
```
- **Google Colab T4 Notebook:** `cortex-ams45/sw/CORTEX_AMS45_Colab_T4_Neuromorphic.ipynb`

## 5. Verified Signoff Snapshot

- **Sub-Vt Neural OTA (`0.80 V`, `gpdk045`):** $g_m/I_D = 31.41\text{ V}^{-1}$, `2.599 uW`, `51.12 dB` (`TT`) / `51.79 dB` (`FF`) / `48.99 dB` (`SS`), PM `74.33°` (`> 74°` across all corners), noise `84.01 nV/rtHz` @ 100 kHz.
- **DPI-LIF + MTCMOS (`g45p1hvt`):** `46.4348 uW` active $\to$ `25.036 nW` sleep (**1854.8×** cut), `1,888` spikes in `100 us`.
- **$g_m\text{-}C$ Bio-Filter / Ring VCO / 6-Bit IDAC:** `fc = 17.30 kHz` (`20.28 dB`, `2.23 uW`), VCO `58.32 MHz` (`~ -97.91 dBc/Hz` @ 1 MHz), IDAC `0.29–747.65 nA`.
- **Virtuoso OpenAccess:** `cortex_ams45_analog` (7 cells, 15 cellviews, `0` errors).
- **Xcelium AMS & Arty S7 UART:** `PASS` (`ch0_idac_code: 24 -> 63`, `0xa55a` `115200`-baud checksum verified).
- **Genus & Innovus (100 MHz `gsclib045`):** `1,765` cells, `+6.560 ns` post-route slack, Core `13,946.418 µm²`, Chip `19,089.566 µm²`, `0.8187 mW`, `0` LVS violations, `1` Metal1 wiring DRC, GDSII exported (`1.9 MB`).
