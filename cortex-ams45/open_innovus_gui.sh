#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_env.sh"
cd "$SCRIPT_DIR/cadence_digital"
echo "Launching Cadence Innovus Physical Layout GUI..."
innovus -win -files "$SCRIPT_DIR/cadence_digital/scripts/view_layout.tcl"
