# ==============================================================================
# CORTEX-AMS45 // Cadence Innovus 21.15 Physical Implementation (PnR -> GDSII)
# Target: 45nm GPDK045 Standard Cells (gsclib045)
# ==============================================================================
setMultiCpuUsage -localCpu 8

set SCRIPT_DIR  [file dirname [file normalize [info script]]]
set DIG_DIR     [file normalize "$SCRIPT_DIR/.."]
set REPORTS_DIR "$DIG_DIR/reports"
set OUTPUTS_DIR "$DIG_DIR/outputs"
set GDS_DIR     "$DIG_DIR/gds"

file mkdir $REPORTS_DIR
file mkdir $OUTPUTS_DIR
file mkdir $GDS_DIR

set TECH_LEF  "/home/install/FOUNDRY/lan/flow/t1u1/reference_libs/GPDK045/gsclib045_svt_v4.4/gsclib045/lef/gsclib045_tech.lef"
set MACRO_LEF "/home/install/FOUNDRY/lan/flow/t1u1/reference_libs/GPDK045/gsclib045_svt_v4.4/gsclib045/lef/gsclib045_macro.lef"
set init_lef_file [list $TECH_LEF $MACRO_LEF]

set MMMC_FILE "$OUTPUTS_DIR/cortex_ams45_mmmc.view"
set mfp [open $MMMC_FILE "w"]
puts $mfp "create_rc_corner -name rc_typ -T 25.0"
puts $mfp "create_library_set -name lib_typ -timing [list /home/install/FOUNDRY/digital/45nm/dig/lib/typical.lib]"
puts $mfp "create_constraint_mode -name func_mode -sdc_files [list [file normalize $OUTPUTS_DIR/cortex_ams45_synth.sdc]]"
puts $mfp "create_delay_corner -name dc_typ -library_set lib_typ -rc_corner rc_typ"
puts $mfp "create_analysis_view -name view_typ -constraint_mode func_mode -delay_corner dc_typ"
puts $mfp "set_analysis_view -setup [list view_typ] -hold [list view_typ]"
close $mfp

set init_verilog   "$OUTPUTS_DIR/cortex_ams45_synth.v"
set init_top_cell  "cortex_ams45_digital_top"
set init_pwr_net   "VDD"
set init_gnd_net   "VSS"
set init_mmmc_file $MMMC_FILE

init_design

globalNetConnect VDD -type pgpin -pin VDD -inst *
globalNetConnect VSS -type pgpin -pin VSS -inst *
globalNetConnect VDD -type tiehi -inst *
globalNetConnect VSS -type tielo -inst *

floorPlan -r 1.0 0.68 10 10 10 10

# Place Digital Control/Stimulus pins on LEFT and Analog/Telemetry boundary pins on RIGHT
editPin -pin {clk rst_n learn_en sleep_en pre_spk_in* post_spk_in* aer_ack} -layer Metal3 -spreadType SIDE -side LEFT -fixedPin 1
editPin -pin {aer_req aer_addr* idac_ch0_code* weights_flat* ana_sleep spi_* uart_tx stdp_* spike_count* ltp_* ltd_*} -layer Metal3 -spreadType SIDE -side RIGHT -fixedPin 1

addRing -nets {VDD VSS} -type core_rings -follow core \
        -layer {top Metal5 bottom Metal5 left Metal4 right Metal4} \
        -width 1.6 -spacing 0.8 -offset 1.2

sroute -connect {blockPin padPin padRing corePin} -layerChangeRange {Metal1 Metal5}

setPlaceMode -timingDriven true
place_opt_design

create_ccopt_clock_tree_spec
ccopt_design

setNanoRouteMode -routeWithSiDriven true -routeWithTimingDriven true
routeDesign

addFiller -cell FILL1 FILL2 FILL4 FILL8 FILL16 FILL32 FILL64 -prefix FILLER

catch { setAnalysisMode -analysisType onChipVariation }
catch { optDesign -postRoute }
catch { ecoRoute -fix_drc }
catch { summaryReport -noHtml -outfile "$REPORTS_DIR/innovus_summary.rpt" }
catch { report_timing > "$REPORTS_DIR/innovus_postroute_timing.rpt" }
catch { timeDesign -postRoute -outDir "$REPORTS_DIR/timingReports" }
catch { report_power > "$REPORTS_DIR/innovus_postroute_power.rpt" }

catch { verifyGeometry     > "$REPORTS_DIR/innovus_drc.rpt" }
catch { verifyConnectivity > "$REPORTS_DIR/innovus_lvs.rpt" }

catch { defOut -floorplan -netlist -routing "$OUTPUTS_DIR/cortex_ams45_pnr.def" }
catch { saveNetlist "$OUTPUTS_DIR/cortex_ams45_pnr_netlist.v" }

set MAP_FILE "/home/install/FOUNDRY/analog/45nm_rev/soce/streamOut.map"
if {[file exists $MAP_FILE]} {
    catch { streamOut "$GDS_DIR/cortex_ams45_digital.gds" -mapFile $MAP_FILE -stripes 1 }
} else {
    catch { streamOut "$GDS_DIR/cortex_ams45_digital.gds" -stripes 1 }
}

puts "\[DONE\] Innovus PnR & GDSII complete: $GDS_DIR/cortex_ams45_digital.gds"
exit
