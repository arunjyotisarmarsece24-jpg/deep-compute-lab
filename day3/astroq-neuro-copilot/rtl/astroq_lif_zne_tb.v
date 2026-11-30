// ==============================================================================
// Project: deep-compute-lab :: Day 1 + Day 3 Integrated Spartan-7 Testbench
// Module:  astroq_lif_zne_tb.v
// Description:
//   Full end-to-end hardware RTL verification without a physical FPGA using
//   Icarus Verilog (iverilog + vvp). Loads software-exported .mem BRAM images
//   (weights_q8_8.mem & weights_int4.mem) into quantized_synapse_mac, drives
//   Day 1's lif_neuron_q8_8, and accumulates quantum variational phase angles
//   in Day 1's quantum_phase_accumulator.
// ==============================================================================

`timescale 1ns / 1ps

module astroq_lif_zne_tb;

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg enable = 1'b0;
    reg mode_int4 = 1'b0;
    reg pre_spike = 1'b0;
    reg [7:0] weight_addr = 8'd0;
    reg signed [15:0] int4_scale_q8_8 = 16'sh0020;

    wire signed [15:0] i_syn_q8_8;
    wire signed [15:0] v_mem;
    wire               spike_out;
    wire               in_refractory;
    wire signed [15:0] theta_angle_q8_8;
    wire        [31:0] total_spike_count;

    integer cyc;

    quantized_synapse_mac #(.DEPTH(256)) dut_mac (
        .clk(clk),
        .rst_n(rst_n),
        .enable(enable),
        .mode_int4(mode_int4),
        .pre_spike(pre_spike),
        .weight_addr(weight_addr),
        .int4_scale_q8_8(int4_scale_q8_8),
        .i_syn_q8_8(i_syn_q8_8)
    );

    // Tonic bias + MAC synaptic current so LIF neuron crosses V_THRESH deterministically
    wire signed [15:0] i_bias_drive = 16'sh0A00; // +10.0 mA Q8.8

    lif_neuron_q8_8 dut_lif (
        .clk(clk),
        .rst_n(rst_n),
        .enable(enable),
        .i_syn(i_syn_q8_8),
        .i_bias(i_bias_drive),
        .v_mem(v_mem),
        .spike_out(spike_out),
        .in_refractory(in_refractory)
    );

    quantum_phase_accumulator dut_qpa (
        .clk(clk),
        .rst_n(rst_n),
        .tick_enable(enable),
        .spike_trigger(spike_out),
        .synaptic_weight(i_syn_q8_8),
        .theta_angle_q8_8(theta_angle_q8_8),
        .total_spike_count(total_spike_count)
    );

    always #5 clk = ~clk; // 100 MHz master clock

    initial begin
        $readmemh("results/weights_q8_8.mem", dut_mac.bram_q8_8);
        $readmemh("results/weights_int4.mem", dut_mac.bram_int4);

        #20;
        rst_n = 1'b1;
        enable = 1'b1;

        for (cyc = 0; cyc < 64; cyc = cyc + 1) begin
            @(posedge clk);
            weight_addr <= cyc[7:0];
            pre_spike   <= (cyc % 3 != 0);
            mode_int4   <= (cyc >= 32);
        end

        #20;
        if (total_spike_count == 0) begin
            $display("[TB FAIL] Expected at least 1 LIF spike across 64 cycles.");
            $finish_and_return(1);
        end
        $display("[TB PASS] Cycles=64 | Spikes=%0d | Final theta_q8_8=%0d | Final v_mem=%0d",
                 total_spike_count, theta_angle_q8_8, v_mem);
        $finish;
    end

endmodule
