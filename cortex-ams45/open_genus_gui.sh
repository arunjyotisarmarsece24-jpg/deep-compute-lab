#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_env.sh"
cd "$SCRIPT_DIR/cadence_digital"
echo "Launching Cadence Genus Schematic GUI (45nm Synthesized Neuromorphic Netlist)..."
genus -gui -files "$SCRIPT_DIR/cadence_digital/scripts/view_schematic.tcl"
