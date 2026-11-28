#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_env.sh"
cd "$SCRIPT_DIR/analog/spectre"
echo "Launching Cadence ViVA Waveform Viewer (Spectre PSF Outputs)..."
/home/install/IC618/bin/viva &
