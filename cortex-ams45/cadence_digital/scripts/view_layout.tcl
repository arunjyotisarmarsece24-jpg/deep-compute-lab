set SCRIPT_DIR [file dirname [file normalize [info script]]]
set DIG_DIR    [file normalize "$SCRIPT_DIR/.."]
set TECH_LEF   "/home/install/FOUNDRY/lan/flow/t1u1/reference_libs/GPDK045/gsclib045_svt_v4.4/gsclib045/lef/gsclib045_tech.lef"
set MACRO_LEF  "/home/install/FOUNDRY/lan/flow/t1u1/reference_libs/GPDK045/gsclib045_svt_v4.4/gsclib045/lef/gsclib045_macro.lef"
set init_lef_file [list $TECH_LEF $MACRO_LEF]
set init_verilog "$DIG_DIR/outputs/cortex_ams45_pnr_netlist.v"
set init_top_cell "cortex_ams45_digital_top"
set init_pwr_net "VDD"
set init_gnd_net "VSS"
set init_mmmc_file "$DIG_DIR/outputs/cortex_ams45_mmmc.view"
init_design
defIn "$DIG_DIR/outputs/cortex_ams45_pnr.def"
win
fit
