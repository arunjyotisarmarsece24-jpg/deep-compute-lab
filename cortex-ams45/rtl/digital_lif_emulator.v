// ============================================================================
// CORTEX-AMS45 // Module: digital_lif_emulator.v
// Description: Fixed-Point DPI-LIF Analog Shadow Emulator for Single-FPGA HIL
//   - Emulates 8 sub-threshold analog DPI-LIF neurons in discrete time
//     (dt = 10 us via tick pulse) using exact exponential leaky decay:
//       I_syn[i] <- I_syn[i] - (I_syn[i] >> 3) + (pre_spk[i] ? weight[i] : 0)
//       V_mem[i] <- V_mem[i] - (V_mem[i] >> 4) + I_syn[i]
//   - Fires digital action potential + refractory dead time when V_mem >= V_th
//   - Respects MTCMOS `ana_sleep` power gating (freezes/gates firing when asleep)
// ============================================================================
`timescale 1ns/1ps

module digital_lif_emulator #(
    parameter NUM_NEURONS = 8,
    parameter V_TH        = 12'd240,
    parameter REFRACT_CYC = 4'd4
)(
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   emu_tick,
    input  wire                   ana_sleep,
    input  wire [NUM_NEURONS-1:0] pre_spk,
    input  wire [NUM_NEURONS*6-1:0] weights_flat,
    output reg  [NUM_NEURONS-1:0] post_spk
);

    reg [11:0] i_syn  [0:NUM_NEURONS-1];
    reg [11:0] v_mem  [0:NUM_NEURONS-1];
    reg [3:0]  refrac [0:NUM_NEURONS-1];

    integer idx;
    reg [11:0] syn_next;
    reg [11:0] v_next;
    reg [5:0]  w_i;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            post_spk <= {NUM_NEURONS{1'b0}};
            for (idx = 0; idx < NUM_NEURONS; idx = idx + 1) begin
                i_syn[idx]  <= 12'd0;
                v_mem[idx]  <= 12'd0;
                refrac[idx] <= 4'd0;
            end
        end else begin
            post_spk <= {NUM_NEURONS{1'b0}};
            if (ana_sleep) begin
                // Power-gated standby: membrane leaks to 0
                for (idx = 0; idx < NUM_NEURONS; idx = idx + 1) begin
                    i_syn[idx] <= 12'd0;
                    v_mem[idx] <= 12'd0;
                end
            end else begin
                for (idx = 0; idx < NUM_NEURONS; idx = idx + 1) begin
                    w_i = weights_flat[idx*6 +: 6];

                    // Instantaneous pre-synaptic current injection (DPI input impulse)
                    if (pre_spk[idx]) begin
                        syn_next = i_syn[idx] + {4'd0, w_i, 2'b00};
                    end else begin
                        syn_next = i_syn[idx];
                    end

                    if (emu_tick) begin
                        // Exponential synaptic & membrane leak
                        syn_next = syn_next - (syn_next >> 3);
                        i_syn[idx] <= syn_next;

                        if (refrac[idx] > 4'd0) begin
                            refrac[idx] <= refrac[idx] - 4'd1;
                            v_mem[idx]  <= 12'd0;
                        end else begin
                            v_next = v_mem[idx] - (v_mem[idx] >> 4) + (syn_next >> 2);
                            if (v_next >= V_TH) begin
                                post_spk[idx] <= 1'b1;
                                v_mem[idx]    <= 12'd0;
                                refrac[idx]   <= REFRACT_CYC;
                            end else begin
                                v_mem[idx] <= v_next;
                            end
                        end
                    end else begin
                        i_syn[idx] <= syn_next;
                    end
                end
            end
        end
    end

endmodule
