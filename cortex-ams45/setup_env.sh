#!/bin/bash
# ==============================================================================
# CORTEX-AMS45 // Cadence EDA Environment & Library Setup
# ==============================================================================
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f /home/dse/cadence_env.sh ]; then
    source /home/dse/cadence_env.sh
fi

export CDS_AUTO_64BIT=ALL
export CDS_Netlisting_Mode=Analog
export CDS_AHDLCMI_ENABLE=YES
export CDS_LIC_FILE="${CDS_LIC_FILE:-5280@14.139.1.126}"
export LM_LICENSE_FILE="${LM_LICENSE_FILE:-5280@14.139.1.126}"
export CDS_LIB_PATH="$PROJECT_ROOT/cds.lib"

echo "[CORTEX-AMS45] Environment configured:"
echo "  PROJECT_ROOT = $PROJECT_ROOT"
echo "  CDS_LIC_FILE = $CDS_LIC_FILE"
echo "  CDS_LIB_PATH = $CDS_LIB_PATH"
