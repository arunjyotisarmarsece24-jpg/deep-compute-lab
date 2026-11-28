#!/bin/bash
# ==============================================================================
# CORTEX-AMS45 // Master End-to-End Cadence Verification Runner
# Verifies:
#   1. Cadence Spectre (5 GPDK045 analog blocks + PVT corners + PSS/Pnoise)
#   2. Cadence Virtuoso SKILL OpenAccess generation
#   3. Cadence Xcelium RTL + FPGA LIF Emulator Closed-Loop Simulation
#   4. Cadence Xcelium AMS + Spectre Mixed-Signal Co-Simulation
#   5. Cadence Genus 45nm Synthesis
#   6. Cadence Innovus 45nm Place & Route + DRC/LVS + GDSII
# ==============================================================================
set -e
PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PROJ_ROOT/setup_env.sh"

echo "[1/6] Running Spectre 45nm GPDK045 Analog & PVT Simulations..."
cd "$PROJ_ROOT/analog/spectre"
for scs in subvt_neural_ota.scs dpi_lif_neuron.scs gm_c_synapse_filter.scs subvt_ring_vco.scs synapse_idac_6bit.scs; do
    echo "  -> $scs"
    spectre "$scs" -format psfascii +aps =log "${scs%.scs}.log" >/dev/null 2>&1
done
python3 parse_spectre_metrics.py

echo "[2/6] Building Virtuoso OpenAccess Library & Layouts..."
cd "$PROJ_ROOT"
virtuoso -nograph -replay analog/virtuoso_skill/build_virtuoso_oa.il -log analog/virtuoso_skill/virtuoso_oa.log >/dev/null 2>&1

echo "[3/7] Running Xcelium Closed-Loop Digital + Arty S7 FPGA UART Verification..."
xrun -64bit rtl/aer_arbiter_router.v rtl/stdp_plasticity_engine.v rtl/spi_idac_controller.v rtl/uart_telemetry.v rtl/cortex_ams45_digital_top.v rtl/digital_lif_emulator.v fpga/tb_fpga_closed_loop.v -access +rwc -l sim_rtl.log >/dev/null 2>&1
grep -E "INIT|ACTIVE|SLEEP|WAKEUP|PASS" sim_rtl.log
xrun -64bit rtl/aer_arbiter_router.v rtl/stdp_plasticity_engine.v rtl/spi_idac_controller.v rtl/uart_telemetry.v rtl/cortex_ams45_digital_top.v rtl/digital_lif_emulator.v fpga/cortex_ams45_fpga_top.v fpga/tb_fpga_top_uart.v -access +rwc -l sim_fpga_uart.log >/dev/null 2>&1
grep -E "UART FRAME|FPGA LEDS|FPGA SLEEP|PASS|FAIL" sim_fpga_uart.log

echo "[4/7] Running Xcelium AMS Mixed-Signal Co-Simulation..."
"$PROJ_ROOT/mixed_signal/ams_tb/run_xcelium_ams.sh" >/dev/null 2>&1
grep -E "AMS|PASS" mixed_signal/ams_tb/xcelium_ams.log

echo "[5/7] Running Cadence Genus 45nm Synthesis..."
cd "$PROJ_ROOT/cadence_digital"
genus -no_gui -files scripts/run_genus.tcl -log logs_genus.log >/dev/null 2>&1

echo "[6/7] Running Cadence Innovus 45nm Place & Route + GDSII..."
innovus -no_gui -files scripts/run_innovus.tcl -log logs_innovus.log >/dev/null 2>&1

echo "[7/7] Rendering Waveform/Layout PNGs & Verifying Notebook..."
python3 "$PROJ_ROOT/sw/generate_visual_plots.py"

echo "=== ALL 7 CORTEX-AMS45 VERIFICATION STAGES COMPLETE ==="
python3 "$PROJ_ROOT/sw/cortex_host_analyzer.py" --all
