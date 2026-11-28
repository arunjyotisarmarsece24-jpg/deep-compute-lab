// ============================================================================
// CORTEX-AMS45 // Module: spi_idac_controller.v
// Description: Synaptic IDAC Serializer + MTCMOS Analog Power-Gating Controller
//   - Drives 6-bit parallel IDAC bus for channel 0 (primary analog neuron)
//   - Streams all 8x 6-bit weights over SPI (sclk, mosi, cs_n) for off-chip DAC
//   - Controls MTCMOS sleep signal `ana_sleep`: gates analog LIF block after
//     configurable idle cycles and wakes immediately on pre-synaptic activity.
// ============================================================================
`timescale 1ns/1ps

module spi_idac_controller #(
    parameter IDLE_SLEEP_CYCLES = 16'd4096
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        sleep_en,
    input  wire        activity_pulse,
    input  wire [47:0] weights_flat,
    // Direct parallel weight bus to on-chip 6-bit IDAC
    output wire [5:0]  idac_ch0_code,
    // MTCMOS Power-Gating Control (1 = standby sleep, 0 = active)
    output reg         ana_sleep,
    // SPI Master Interface for external DAC / FPGA expansion
    output reg         spi_cs_n,
    output reg         spi_sclk,
    output reg         spi_mosi
);

    assign idac_ch0_code = weights_flat[5:0];

    reg [15:0] idle_cnt;
    reg [2:0]  ch_idx;
    reg [5:0]  shift_reg;
    reg [3:0]  bit_cnt;
    reg [1:0]  spi_div;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            idle_cnt  <= 16'd0;
            ana_sleep <= 1'b0;
            ch_idx    <= 3'd0;
            shift_reg <= 6'd0;
            bit_cnt   <= 4'd0;
            spi_div   <= 2'd0;
            spi_cs_n  <= 1'b1;
            spi_sclk  <= 1'b0;
            spi_mosi  <= 1'b0;
        end else begin
            // MTCMOS activity-driven power gating
            if (activity_pulse || !sleep_en) begin
                idle_cnt  <= 16'd0;
                ana_sleep <= 1'b0;
            end else if (idle_cnt < IDLE_SLEEP_CYCLES) begin
                idle_cnt  <= idle_cnt + 16'd1;
            end else begin
                ana_sleep <= 1'b1;
            end

            // Continuous round-robin SPI weight serializer (clk/4)
            spi_div <= spi_div + 2'd1;
            if (spi_div == 2'd0) begin
                if (spi_cs_n) begin
                    spi_cs_n  <= 1'b0;
                    spi_sclk  <= 1'b0;
                    shift_reg <= weights_flat[ch_idx*6 +: 6];
                    spi_mosi  <= weights_flat[ch_idx*6 + 5];
                    bit_cnt   <= 4'd0;
                end else if (!spi_sclk) begin
                    spi_sclk <= 1'b1;
                end else begin
                    spi_sclk <= 1'b0;
                    if (bit_cnt == 4'd5) begin
                        spi_cs_n <= 1'b1;
                        ch_idx   <= ch_idx + 3'd1;
                    end else begin
                        bit_cnt   <= bit_cnt + 4'd1;
                        shift_reg <= {shift_reg[4:0], 1'b0};
                        spi_mosi  <= shift_reg[4];
                    end
                end
            end
        end
    end

endmodule
