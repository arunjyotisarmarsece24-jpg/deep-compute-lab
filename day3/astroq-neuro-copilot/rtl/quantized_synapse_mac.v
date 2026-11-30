// ==============================================================================
// Project: deep-compute-lab :: Day 3 AstroQ-Neuro FPGA Co-Processor
// Module:  quantized_synapse_mac.v
// Target:  Digilent Arty S7 (Xilinx Spartan-7 XC7S50CSGA324-1)
// Author:  Arunjyoti Sarma (deep-compute-lab)
// Standard: IEEE 1364-2001 (Synthesizable Verilog HDL)
// ------------------------------------------------------------------------------
// Description:
//   Dual-mode 16-bit Q8.8 and 4-bit INT4 packed synaptic weight MAC unit
//   driving Day 1's lif_neuron_q8_8 and quantum_phase_accumulator cores.
// ==============================================================================

`timescale 1ns / 1ps

module quantized_synapse_mac #(
    parameter integer DEPTH = 256
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               enable,
    input  wire               mode_int4,      // 1 = INT4 packed mode, 0 = Q8.8 mode
    input  wire               pre_spike,
    input  wire [7:0]         weight_addr,
    input  wire signed [15:0] int4_scale_q8_8,
    output reg  signed [15:0] i_syn_q8_8
);

    reg [15:0] bram_q8_8 [0:DEPTH-1];
    reg [7:0]  bram_int4 [0:(DEPTH/2)-1];

    wire signed [15:0] w_q8_8_raw  = bram_q8_8[weight_addr];
    wire [7:0]         packed_byte = bram_int4[weight_addr[7:1]];
    wire signed [3:0]  nibble_sel  = weight_addr[0] ? packed_byte[7:4] : packed_byte[3:0];
    wire signed [15:0] w_int4_ext  = {{12{nibble_sel[3]}}, nibble_sel};
    wire signed [31:0] scaled_i4   = w_int4_ext * int4_scale_q8_8;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            i_syn_q8_8 <= 16'sh0000;
        end else if (enable) begin
            if (!pre_spike) begin
                i_syn_q8_8 <= 16'sh0000;
            end else if (mode_int4) begin
                i_syn_q8_8 <= scaled_i4[15:0];
            end else begin
                i_syn_q8_8 <= w_q8_8_raw;
            end
        end
    end

endmodule
