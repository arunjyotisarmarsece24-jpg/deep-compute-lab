# ==============================================================================
# CORTEX-AMS45 // Cadence Genus 21.14 RTL-to-Gate Synthesis Script
# Target: 45nm GPDK045 Standard Cell Library (typical.lib)
# ==============================================================================
set_db max_cpus_per_server 8
set_db information_level 5

set SCRIPT_DIR  [file dirname [file normalize [info script]]]
set DIG_DIR     [file normalize "$SCRIPT_DIR/.."]
set PROJ_ROOT   [file normalize "$DIG_DIR/.."]
set RTL_DIR     "$PROJ_ROOT/rtl"
set REPORTS_DIR "$DIG_DIR/reports"
set OUTPUTS_DIR "$DIG_DIR/outputs"

file mkdir $REPORTS_DIR
file mkdir $OUTPUTS_DIR

set TECH_LIB "/home/install/FOUNDRY/digital/45nm/dig/lib/typical.lib"
if {![file exists $TECH_LIB]} {
    set TECH_LIB "/home/install/FOUNDRY/lan/flow/t1u1/reference_libs/GPDK045/gsclib045_svt_v4.4/gsclib045/timing/slow_vdd1v0_basicCells.lib"
}
puts "\[INFO\] Reading Liberty Library: $TECH_LIB"
read_libs $TECH_LIB

set_db init_hdl_search_path [list $RTL_DIR]
read_hdl -language v2001 [list \
    "$RTL_DIR/aer_arbiter_router.v" \
    "$RTL_DIR/stdp_plasticity_engine.v" \
    "$RTL_DIR/spi_idac_controller.v" \
    "$RTL_DIR/uart_telemetry.v" \
    "$RTL_DIR/cortex_ams45_digital_top.v" \
]

elaborate cortex_ams45_digital_top
check_design -unresolved

read_sdc "$DIG_DIR/constraints/cortex_ams45.sdc"

syn_generic
syn_map
syn_opt

report_timing -max_paths 10 > "$REPORTS_DIR/genus_timing.rpt"
report_area                 > "$REPORTS_DIR/genus_area.rpt"
report_power                > "$REPORTS_DIR/genus_power.rpt"
report_qor                  > "$REPORTS_DIR/genus_qor.rpt"

write_hdl -mapped > "$OUTPUTS_DIR/cortex_ams45_synth.v"
write_sdc         > "$OUTPUTS_DIR/cortex_ams45_synth.sdc"

puts "\[DONE\] Genus synthesis complete: $OUTPUTS_DIR/cortex_ams45_synth.v"
exit
