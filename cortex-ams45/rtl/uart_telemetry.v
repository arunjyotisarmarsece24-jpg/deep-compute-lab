// ============================================================================
// CORTEX-AMS45 // Module: uart_telemetry.v
// Description: 115200-Baud UART TX + Neuromorphic 0xA55A Telemetry Framer
//   - Streams 12-byte telemetry frames containing spike counts, STDP LTP/LTD
//     updates, analog channel-0 weight, and MTCMOS sleep status.
//   - Parameterized CLK_FREQ_HZ (100 MHz ASIC/Spartan-7 default).
// ============================================================================
`timescale 1ns/1ps

module uart_telemetry #(
    parameter CLK_FREQ_HZ = 100_000_000,
    parameter BAUD_RATE   = 115_200,
    parameter FRAME_DIV   = 500_000   // 200 Hz frame cadence @ 100 MHz
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire [15:0] spike_count,
    input  wire [15:0] ltp_count,
    input  wire [15:0] ltd_count,
    input  wire [5:0]  ch0_weight,
    input  wire        ana_sleep,
    input  wire [7:0]  neuron_activity_mask,
    output reg         uart_tx
);

    localparam integer BIT_TICKS = CLK_FREQ_HZ / BAUD_RATE;

    // 12-byte Telemetry Frame Buffer
    reg [7:0] frame_buf [0:11];
    reg [3:0] byte_idx;
    reg [3:0] bit_idx;
    reg [15:0] baud_cnt;
    reg [23:0] frame_timer;
    reg [9:0]  tx_shift;
    reg        tx_busy;
    reg [7:0]  checksum;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            uart_tx     <= 1'b1;
            byte_idx    <= 4'd0;
            bit_idx     <= 4'd0;
            baud_cnt    <= 16'd0;
            frame_timer <= 24'd0;
            tx_shift    <= 10'h3FF;
            tx_busy     <= 1'b0;
            checksum    <= 8'd0;
        end else begin
            if (!tx_busy) begin
                uart_tx <= 1'b1;
                if (frame_timer >= FRAME_DIV - 1) begin
                    frame_timer   <= 24'd0;
                    frame_buf[0]  <= 8'hA5;
                    frame_buf[1]  <= 8'h5A;
                    frame_buf[2]  <= spike_count[15:8];
                    frame_buf[3]  <= spike_count[7:0];
                    frame_buf[4]  <= ltp_count[15:8];
                    frame_buf[5]  <= ltp_count[7:0];
                    frame_buf[6]  <= ltd_count[15:8];
                    frame_buf[7]  <= ltd_count[7:0];
                    frame_buf[8]  <= {ana_sleep, 1'b0, ch0_weight};
                    frame_buf[9]  <= neuron_activity_mask;
                    frame_buf[10] <= 8'hC4; // CORTEX-AMS45 tag
                    frame_buf[11] <= spike_count[7:0] ^ ltp_count[7:0] ^ ltd_count[7:0] ^ {2'b0, ch0_weight} ^ neuron_activity_mask;
                    byte_idx      <= 4'd0;
                    tx_shift      <= {1'b1, 8'hA5, 1'b0};
                    bit_idx       <= 4'd0;
                    baud_cnt      <= 16'd0;
                    tx_busy       <= 1'b1;
                end else begin
                    frame_timer <= frame_timer + 24'd1;
                end
            end else begin
                uart_tx <= tx_shift[0];
                if (baud_cnt >= BIT_TICKS - 1) begin
                    baud_cnt <= 16'd0;
                    if (bit_idx == 4'd9) begin
                        if (byte_idx == 4'd11) begin
                            tx_busy <= 1'b0;
                            uart_tx <= 1'b1;
                        end else begin
                            byte_idx <= byte_idx + 4'd1;
                            tx_shift <= {1'b1, frame_buf[byte_idx + 4'd1], 1'b0};
                            bit_idx  <= 4'd0;
                        end
                    end else begin
                        bit_idx  <= bit_idx + 4'd1;
                        tx_shift <= {1'b1, tx_shift[9:1]};
                    end
                end else begin
                    baud_cnt <= baud_cnt + 16'd1;
                end
            end
        end
    end

endmodule
