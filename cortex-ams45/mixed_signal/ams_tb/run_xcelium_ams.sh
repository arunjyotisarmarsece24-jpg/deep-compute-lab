#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$PROJ_ROOT/setup_env.sh"

cd "$SCRIPT_DIR"
xrun -64bit -ams -amsvlog_ext .va,.vams \
    "$PROJ_ROOT/rtl/aer_arbiter_router.v" \
    "$PROJ_ROOT/rtl/stdp_plasticity_engine.v" \
    "$PROJ_ROOT/rtl/spi_idac_controller.v" \
    "$PROJ_ROOT/rtl/uart_telemetry.v" \
    "$PROJ_ROOT/rtl/cortex_ams45_digital_top.v" \
    "$PROJ_ROOT/mixed_signal/veriloga/synapse_idac_6bit.va" \
    "$PROJ_ROOT/mixed_signal/veriloga/dpi_lif_neuron.va" \
    "$SCRIPT_DIR/cortex_ams_top_tb.vams" \
    "$SCRIPT_DIR/amscf.scs" \
    -cdslib /home/install/IC618/share/cdssetup/dfII/cds.lib \
    -access +rwc \
    -l xcelium_ams.log
