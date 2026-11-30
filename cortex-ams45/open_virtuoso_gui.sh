#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_env.sh"
cd "$SCRIPT_DIR"
echo "Launching Cadence Virtuoso IC6.18 (Auto-opening cortex_ams45_analog schematics & layouts)..."
virtuoso -restore "$SCRIPT_DIR/analog/virtuoso_skill/open_views.il" &
