# ==============================================================================
# CORTEX-AMS45 // Xilinx Vivado Non-Project Batch Bitstream & Implementation
# Target: Digilent Arty S7-50 (xc7s50csga324-1)
# ==============================================================================
set PROJ_ROOT [file normalize "[file dirname [info script]]/.."]
set OUT_DIR   "$PROJ_ROOT/fpga/vivado_out"
file mkdir $OUT_DIR

set_part xc7s50csga324-1

read_verilog [list \
    "$PROJ_ROOT/rtl/aer_arbiter_router.v" \
    "$PROJ_ROOT/rtl/stdp_plasticity_engine.v" \
    "$PROJ_ROOT/rtl/spi_idac_controller.v" \
    "$PROJ_ROOT/rtl/uart_telemetry.v" \
    "$PROJ_ROOT/rtl/cortex_ams45_digital_top.v" \
    "$PROJ_ROOT/rtl/digital_lif_emulator.v" \
    "$PROJ_ROOT/fpga/cortex_ams45_fpga_top.v" \
]
read_xdc "$PROJ_ROOT/fpga/arty_s7_50.xdc"

synth_design -top cortex_ams45_fpga_top -part xc7s50csga324-1
opt_design
place_design
route_design

report_utilization   -file "$OUT_DIR/fpga_utilization.rpt"
report_timing_summary -file "$OUT_DIR/fpga_timing.rpt"
report_power         -file "$OUT_DIR/fpga_power.rpt"
write_bitstream -force "$OUT_DIR/cortex_ams45_arty_s7.bit"
exit
