// ============================================================================
// CORTEX-AMS45 // Top-Level Digital Neuromorphic SoC Core
// Description:
//   Integrates 8-channel AER Arbiter/Router, Pair-Based STDP Plasticity
//   Engine, 6-bit Synaptic IDAC & MTCMOS Sleep Controller, and UART Telemetry.
//   Designed as the Digital ASIC Core for Cadence Genus + Innovus (45nm)
//   and as the Mixed-Signal Digital Partner in Xcelium AMS (`xrun -ams`).
// ============================================================================
`timescale 1ns/1ps

module cortex_ams45_digital_top #(
    parameter CLK_FREQ_HZ       = 100_000_000,
    parameter IDLE_SLEEP_CYCLES = 16'd4096,
    parameter FRAME_DIV         = 500_000
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        learn_en,
    input  wire        sleep_en,
    // Pre-synaptic spike inputs (digital sensors or upstream AER events)
    input  wire [7:0]  pre_spk_in,
    // Post-synaptic spikes from Analog / Emulated LIF Soma array
    input  wire [7:0]  post_spk_in,
    // 4-Phase AER Output Bus
    output wire        aer_req,
    input  wire        aer_ack,
    output wire [2:0]  aer_addr,
    // Mixed-Signal Analog Boundary Interface
    output wire [5:0]  idac_ch0_code,
    output wire [47:0] weights_flat,
    output wire        ana_sleep,
    // External DAC SPI + Host Telemetry
    output wire        spi_cs_n,
    output wire        spi_sclk,
    output wire        spi_mosi,
    output wire        uart_tx,
    // Observability Status Flags
    output wire        stdp_event_pulse,
    output wire [15:0] spike_count_out,
    output wire [15:0] ltp_count_out,
    output wire [15:0] ltd_count_out
);

    wire       event_valid;
    wire [2:0] event_neuron_id;

    // 1. Decay tick generator (~ every 64 cycles = 640 ns @ 100 MHz for STDP window)
    reg [5:0] decay_cnt;
    reg       decay_tick;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            decay_cnt  <= 6'd0;
            decay_tick <= 1'b0;
        end else begin
            if (decay_cnt == 6'd63) begin
                decay_cnt  <= 6'd0;
                decay_tick <= 1'b1;
            end else begin
                decay_cnt  <= decay_cnt + 6'd1;
                decay_tick <= 1'b0;
            end
        end
    end

    // 2. AER Spike Arbiter & 4-Phase Handshake Router
    aer_arbiter_router #(
        .NUM_NEURONS(8),
        .ADDR_W(3),
        .FIFO_DEPTH(8)
    ) u_aer (
        .clk               (clk),
        .rst_n             (rst_n),
        .spk_in            (post_spk_in),
        .aer_req           (aer_req),
        .aer_ack           (aer_ack),
        .aer_addr          (aer_addr),
        .event_valid       (event_valid),
        .event_neuron_id   (event_neuron_id),
        .total_spike_count (spike_count_out)
    );

    // 3. Pair-Based STDP Plasticity Engine
    // Uses channel 0 post-synaptic spike (or any routed event_valid) for weight adaptation
    assign stdp_event_pulse = event_valid;

    stdp_plasticity_engine #(
        .NUM_SYN(8)
    ) u_stdp (
        .clk          (clk),
        .rst_n        (rst_n),
        .learn_en     (learn_en),
        .pre_spk      (pre_spk_in),
        .post_spk     (event_valid),
        .decay_tick   (decay_tick),
        .weights_flat (weights_flat),
        .ltp_count    (ltp_count_out),
        .ltd_count    (ltd_count_out)
    );

    // 4. 6-bit IDAC Interface + MTCMOS Power-Gating Controller
    wire activity_pulse = (|pre_spk_in) | (|post_spk_in) | event_valid;

    spi_idac_controller #(
        .IDLE_SLEEP_CYCLES(IDLE_SLEEP_CYCLES)
    ) u_idac_ctrl (
        .clk            (clk),
        .rst_n          (rst_n),
        .sleep_en       (sleep_en),
        .activity_pulse (activity_pulse),
        .weights_flat   (weights_flat),
        .idac_ch0_code  (idac_ch0_code),
        .ana_sleep      (ana_sleep),
        .spi_cs_n       (spi_cs_n),
        .spi_sclk       (spi_sclk),
        .spi_mosi       (spi_mosi)
    );

    // 5. UART 115200-Baud Telemetry Framer
    uart_telemetry #(
        .CLK_FREQ_HZ(CLK_FREQ_HZ),
        .BAUD_RATE(115200),
        .FRAME_DIV(FRAME_DIV)
    ) u_uart (
        .clk                  (clk),
        .rst_n                (rst_n),
        .spike_count          (spike_count_out),
        .ltp_count            (ltp_count_out),
        .ltd_count            (ltd_count_out),
        .ch0_weight           (idac_ch0_code),
        .ana_sleep            (ana_sleep),
        .neuron_activity_mask (post_spk_in | {5'd0, event_neuron_id}),
        .uart_tx              (uart_tx)
    );

endmodule
