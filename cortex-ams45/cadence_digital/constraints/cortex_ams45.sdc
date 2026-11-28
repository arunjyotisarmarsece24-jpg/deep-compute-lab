# ============================================================================
# CORTEX-AMS45 // 100 MHz SDC Timing Constraints (45nm Digital ASIC Core)
# ============================================================================
create_clock -name "clk" -period 10.0 -waveform {0.0 5.0} [get_ports clk]
set_clock_uncertainty 0.25 [get_clocks clk]
set_clock_transition  0.15 [get_clocks clk]

set_input_delay  -clock clk 2.0 [remove_from_collection [all_inputs] [get_ports clk]]
set_output_delay -clock clk 2.0 [all_outputs]

set_false_path -from [get_ports rst_n]
set_load 0.02 [all_outputs]
