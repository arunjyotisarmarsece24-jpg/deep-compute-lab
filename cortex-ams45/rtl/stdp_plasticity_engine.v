// ============================================================================
// CORTEX-AMS45 // Module: stdp_plasticity_engine.v
// Description: Pair-Based Exponential STDP Hardware Learning Engine
//   - Tracks pre-synaptic trace x_pre[i] and post-synaptic trace x_post
//   - LTP (Potentiation): On post-synaptic spike, dw = + (x_pre[i] >> 2)
//   - LTD (Depression):   On pre-synaptic spike,  dw = - (x_post >> 3)
//   - Outputs 8x 6-bit saturating synaptic weights driving 6-bit Analog IDACs
// ============================================================================
`timescale 1ns/1ps

module stdp_plasticity_engine #(
    parameter NUM_SYN = 8
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  learn_en,
    // Pre-synaptic spike vector (1 pulse per channel)
    input  wire [NUM_SYN-1:0]    pre_spk,
    // Post-synaptic spike event (from analog or digital LIF soma)
    input  wire                  post_spk,
    // Tick pulse controlling exponential trace decay time constant tau_stdp
    input  wire                  decay_tick,
    // Flattened 8x6-bit synaptic weight bus (48 bits) -> IDAC / Digital LIF
    output reg  [NUM_SYN*6-1:0]  weights_flat,
    output reg  [15:0]           ltp_count,
    output reg  [15:0]           ltd_count
);

    reg [5:0] weights   [0:NUM_SYN-1];
    reg [5:0] pre_trace [0:NUM_SYN-1];
    reg [5:0] post_trace;
    reg [NUM_SYN-1:0] pre_spk_d;
    wire [NUM_SYN-1:0] pre_spk_edge = pre_spk & ~pre_spk_d;

    integer k;
    reg [6:0] w_sum;
    reg [5:0] w_diff;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            post_trace <= 6'd0;
            pre_spk_d  <= {NUM_SYN{1'b0}};
            ltp_count  <= 16'd0;
            ltd_count  <= 16'd0;
            for (k = 0; k < NUM_SYN; k = k + 1) begin
                // Initialize mid-scale synaptic weight = 24 (out of 63)
                weights[k]   <= 6'd24;
                pre_trace[k] <= 6'd0;
            end
        end else begin
            pre_spk_d <= pre_spk;
            // 1. Exponential decay on trace tick: x <- x - (x >> 3) (approx exp(-dt/tau))
            if (decay_tick) begin
                post_trace <= post_trace - ((post_trace > 6'd0) ? ((post_trace >> 3) + 6'd1) : 6'd0);
                for (k = 0; k < NUM_SYN; k = k + 1) begin
                    if (pre_trace[k] > 6'd0)
                        pre_trace[k] <= pre_trace[k] - ((pre_trace[k] >> 3) + 6'd1);
                end
            end

            // 2. Pre-synaptic spike rising edge -> boost pre_trace & apply LTD if post_trace active
            for (k = 0; k < NUM_SYN; k = k + 1) begin
                if (pre_spk_edge[k]) begin
                    pre_trace[k] <= 6'd48;
                    if (learn_en && (post_trace > 6'd3)) begin
                        w_diff = post_trace >> 4; // causal LTP/LTD asymmetry (A- < A+)
                        if (weights[k] > w_diff + 6'd1)
                            weights[k] <= weights[k] - w_diff;
                        else
                            weights[k] <= 6'd1;
                        ltd_count <= ltd_count + 16'd1;
                    end
                end
            end

            // 3. Post-synaptic spike arrives -> boost post_trace & apply LTP to recently active synapses
            if (post_spk) begin
                post_trace <= 6'd48;
                if (learn_en) begin
                    for (k = 0; k < NUM_SYN; k = k + 1) begin
                        if (pre_trace[k] > 6'd3) begin
                            w_sum = {1'b0, weights[k]} + {3'b000, pre_trace[k][5:2]};
                            if (w_sum > 7'd63)
                                weights[k] <= 6'd63;
                            else
                                weights[k] <= w_sum[5:0];
                            ltp_count <= ltp_count + 16'd1;
                        end
                    end
                end
            end
        end
    end

    // Pack weights array into flattened port for clean ASIC synthesis & AMS boundary
    always @(*) begin
        for (k = 0; k < NUM_SYN; k = k + 1) begin
            weights_flat[k*6 +: 6] = weights[k];
        end
    end

endmodule
