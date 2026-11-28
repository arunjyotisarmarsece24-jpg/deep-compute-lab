## ============================================================================
## CORTEX-AMS45 // Digilent Arty S7-50 (XC7S50-CSGA324-1) Constraints
## (Adapt package_pin lines if targeting another Xilinx 7-series / UltraScale board)
## ============================================================================

## 100 MHz System Clock (Bank 34 SSTL135 requires INTERNAL_VREF = 0.675)
set_property -dict { PACKAGE_PIN R2  IOSTANDARD SSTL135 } [get_ports { CLK100MHZ }];
create_clock -add -name sys_clk_pin -period 10.00 -waveform {0 5} [get_ports { CLK100MHZ }];
set_property INTERNAL_VREF 0.675 [get_iobanks 34];

## Configuration Voltage & CFGBVS (Required for Spartan-7 Bitstream DRC)
set_property CFGBVS VCCO [current_design];
set_property CONFIG_VOLTAGE 3.3 [current_design];

## Asynchronous IO False Paths
set_false_path -from [get_ports { ck_rst_n sw[*] btn[*] ext_ana_spk }];
set_false_path -to   [get_ports { led[*] spi_* ana_sleep uart_rxd_out pmod_idac[*] }];

## Active-low Reset (CK_RST)
set_property -dict { PACKAGE_PIN C18 IOSTANDARD LVCMOS33 } [get_ports { ck_rst_n }];

## Slide Switches (sw[0]=learn_en, sw[1]=sleep_en, sw[2]=ext_ana, sw[3]=stim_on)
set_property -dict { PACKAGE_PIN H14 IOSTANDARD LVCMOS33 } [get_ports { sw[0] }];
set_property -dict { PACKAGE_PIN H18 IOSTANDARD LVCMOS33 } [get_ports { sw[1] }];
set_property -dict { PACKAGE_PIN G18 IOSTANDARD LVCMOS33 } [get_ports { sw[2] }];
set_property -dict { PACKAGE_PIN M5  IOSTANDARD SSTL135  } [get_ports { sw[3] }];

## Push Buttons
set_property -dict { PACKAGE_PIN G15 IOSTANDARD LVCMOS33 } [get_ports { btn[0] }];
set_property -dict { PACKAGE_PIN K16 IOSTANDARD LVCMOS33 } [get_ports { btn[1] }];
set_property -dict { PACKAGE_PIN J16 IOSTANDARD LVCMOS33 } [get_ports { btn[2] }];
set_property -dict { PACKAGE_PIN H13 IOSTANDARD LVCMOS33 } [get_ports { btn[3] }];

## Status LEDs
set_property -dict { PACKAGE_PIN E18 IOSTANDARD LVCMOS33 } [get_ports { led[0] }];
set_property -dict { PACKAGE_PIN F13 IOSTANDARD LVCMOS33 } [get_ports { led[1] }];
set_property -dict { PACKAGE_PIN E13 IOSTANDARD LVCMOS33 } [get_ports { led[2] }];
set_property -dict { PACKAGE_PIN H15 IOSTANDARD LVCMOS33 } [get_ports { led[3] }];

## USB-UART Bridge (FTDI -> FPGA TX)
set_property -dict { PACKAGE_PIN R12 IOSTANDARD LVCMOS33 } [get_ports { uart_rxd_out }];

## Pmod Header JA (External Analog Interface: SPI DAC + MTCMOS Sleep + Ext Comparator)
set_property -dict { PACKAGE_PIN L17 IOSTANDARD LVCMOS33 } [get_ports { spi_cs_n }];
set_property -dict { PACKAGE_PIN L18 IOSTANDARD LVCMOS33 } [get_ports { spi_mosi }];
set_property -dict { PACKAGE_PIN M14 IOSTANDARD LVCMOS33 } [get_ports { spi_sclk }];
set_property -dict { PACKAGE_PIN N14 IOSTANDARD LVCMOS33 } [get_ports { ana_sleep }];
set_property -dict { PACKAGE_PIN M16 IOSTANDARD LVCMOS33 } [get_ports { ext_ana_spk }];

## Pmod Header JB (6-bit Parallel IDAC Output)
set_property -dict { PACKAGE_PIN P17 IOSTANDARD LVCMOS33 } [get_ports { pmod_idac[0] }];
set_property -dict { PACKAGE_PIN P18 IOSTANDARD LVCMOS33 } [get_ports { pmod_idac[1] }];
set_property -dict { PACKAGE_PIN R18 IOSTANDARD LVCMOS33 } [get_ports { pmod_idac[2] }];
set_property -dict { PACKAGE_PIN T18 IOSTANDARD LVCMOS33 } [get_ports { pmod_idac[3] }];
set_property -dict { PACKAGE_PIN P14 IOSTANDARD LVCMOS33 } [get_ports { pmod_idac[4] }];
set_property -dict { PACKAGE_PIN P15 IOSTANDARD LVCMOS33 } [get_ports { pmod_idac[5] }];
