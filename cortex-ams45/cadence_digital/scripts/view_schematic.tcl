set SCRIPT_DIR [file dirname [file normalize [info script]]]
set DIG_DIR    [file normalize "$SCRIPT_DIR/.."]

set_db gui_sv_threshold 1000000
read_libs /home/install/FOUNDRY/digital/45nm/dig/lib/typical.lib
read_netlist "$DIG_DIR/outputs/cortex_ams45_synth.v"
read_sdc "$DIG_DIR/outputs/cortex_ams45_synth.sdc"
gui_show
gui_update

puts "======================================================================"
puts "  CORTEX-AMS45 Gate-Level Netlist Loaded in Genus GUI!"
puts "  1. In the left Design Browser, expand Designs -> cortex_ams45_digital_top."
puts "  2. Right-click cortex_ams45_digital_top -> Schematic View -> In Main."
puts "  3. Press F to fit the gate-level schematic."
puts "======================================================================"
