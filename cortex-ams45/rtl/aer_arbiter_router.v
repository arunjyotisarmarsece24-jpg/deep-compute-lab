// ============================================================================
// CORTEX-AMS45 // Module: aer_arbiter_router.v
// Description: 8-channel Address-Event Representation (AER) Spike Arbiter
//              with Round-Robin Fairness, Edge-Capture, and 4-Phase Handshake
// Target: Cadence Genus / Innovus (45nm) & Xilinx FPGA
// ============================================================================
`timescale 1ns/1ps

module aer_arbiter_router #(
    parameter NUM_NEURONS = 8,
    parameter ADDR_W      = 3,
    parameter FIFO_DEPTH  = 8
)(
    input  wire                   clk,
    input  wire                   rst_n,
    // Raw asynchronous/sampled spike pulses from analog or digital LIF neurons
    input  wire [NUM_NEURONS-1:0] spk_in,
    // 4-phase AER output bus
    output reg                    aer_req,
    input  wire                   aer_ack,
    output reg  [ADDR_W-1:0]      aer_addr,
    // Internal downstream strobe for STDP engine
    output reg                    event_valid,
    output reg  [ADDR_W-1:0]      event_neuron_id,
    output reg  [15:0]            total_spike_count
);

    reg [NUM_NEURONS-1:0] spk_sync1, spk_sync2, spk_prev;
    reg [NUM_NEURONS-1:0] pending_reqs;
    reg [ADDR_W-1:0]      rr_ptr;

    // 8-entry circular AER FIFO
    reg [ADDR_W-1:0] fifo_mem [0:FIFO_DEPTH-1];
    reg [2:0]        fifo_wr_ptr, fifo_rd_ptr;
    reg [3:0]        fifo_count;

    // 2-stage synchronizer + rising-edge detector for analog-to-digital spikes
    wire [NUM_NEURONS-1:0] spk_rising = spk_sync2 & ~spk_prev;

    integer i;
    reg found_hit;
    reg [ADDR_W-1:0] grant_id;
    reg [ADDR_W-1:0] idx;

    always @(*) begin
        found_hit = 1'b0;
        grant_id  = {ADDR_W{1'b0}};
        for (i = 0; i < NUM_NEURONS; i = i + 1) begin
            idx = rr_ptr + i[ADDR_W-1:0];
            if (!found_hit && pending_reqs[idx]) begin
                found_hit = 1'b1;
                grant_id  = idx;
            end
        end
    end

    // Handshake state machine
    localparam HS_IDLE = 2'd0,
               HS_REQ  = 2'd1,
               HS_WAIT = 2'd2;
    reg [1:0] hs_state;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            spk_sync1         <= {NUM_NEURONS{1'b0}};
            spk_sync2         <= {NUM_NEURONS{1'b0}};
            spk_prev          <= {NUM_NEURONS{1'b0}};
            pending_reqs      <= {NUM_NEURONS{1'b0}};
            rr_ptr            <= {ADDR_W{1'b0}};
            fifo_wr_ptr       <= 3'd0;
            fifo_rd_ptr       <= 3'd0;
            fifo_count        <= 4'd0;
            aer_req           <= 1'b0;
            aer_addr          <= {ADDR_W{1'b0}};
            event_valid       <= 1'b0;
            event_neuron_id   <= {ADDR_W{1'b0}};
            total_spike_count <= 16'd0;
            hs_state          <= HS_IDLE;
        end else begin
            spk_sync1   <= spk_in;
            spk_sync2   <= spk_sync1;
            spk_prev    <= spk_sync2;
            event_valid <= 1'b0;

            // Latch incoming spike edges into pending mask
            pending_reqs <= pending_reqs | spk_rising;

            // Arbitrate one pending neuron per cycle into FIFO + STDP strobe
            if (found_hit && (fifo_count < FIFO_DEPTH)) begin
                pending_reqs[grant_id] <= (pending_reqs[grant_id] & ~1'b1) | spk_rising[grant_id];
                rr_ptr                 <= grant_id + {{(ADDR_W-1){1'b0}}, 1'b1};
                fifo_mem[fifo_wr_ptr]  <= grant_id;
                fifo_wr_ptr            <= fifo_wr_ptr + 3'd1;
                event_valid            <= 1'b1;
                event_neuron_id        <= grant_id;
                total_spike_count      <= total_spike_count + 16'd1;
            end

            // Track FIFO occupancy (simultaneous push/pop safe)
            case ({(found_hit && fifo_count < FIFO_DEPTH), (hs_state == HS_IDLE && fifo_count > 0)})
                2'b10:   fifo_count <= fifo_count + 4'd1;
                2'b01:   fifo_count <= fifo_count - 4'd1;
                default: fifo_count <= fifo_count;
            endcase

            // 4-Phase AER Bus Handshake FSM
            case (hs_state)
                HS_IDLE: begin
                    aer_req <= 1'b0;
                    if (fifo_count > 0) begin
                        aer_addr    <= fifo_mem[fifo_rd_ptr];
                        fifo_rd_ptr <= fifo_rd_ptr + 3'd1;
                        aer_req     <= 1'b1;
                        hs_state    <= HS_REQ;
                    end
                end
                HS_REQ: begin
                    if (aer_ack) begin
                        aer_req  <= 1'b0;
                        hs_state <= HS_WAIT;
                    end
                end
                HS_WAIT: begin
                    if (!aer_ack) begin
                        hs_state <= HS_IDLE;
                    end
                end
                default: hs_state <= HS_IDLE;
            endcase
        end
    end

endmodule
