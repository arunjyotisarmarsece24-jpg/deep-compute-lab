#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_env.sh"
cd "$SCRIPT_DIR"
echo "Launching Cadence SimVision on Mixed-Signal AMS & RTL VCD Transitions..."
simvision "$SCRIPT_DIR/mixed_signal/ams_tb/ams_closed_loop.vcd" "$SCRIPT_DIR/fpga/rtl_closed_loop.vcd" &
