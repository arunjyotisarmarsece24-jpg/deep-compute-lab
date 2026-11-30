// ============================================================================
// CORTEX-AMS45 // FPGA Hardware-in-the-Loop (HIL) Top Wrapper
// Target: Digilent Arty S7 (XC7S50) or any 100 MHz Xilinx FPGA
// Features:
//   - Modes via sw[0]=learn_en, sw[1]=sleep_en, sw[2]=hil_ext_analog_sel
//   - Generates biologically realistic Poisson/burst pre-synaptic stimuli on-chip
//     when btn[0] is pressed (or accepts external PMOD spike inputs)
//   - Runs full closed-loop STDP + AER + SPI IDAC + 115200-baud UART Telemetry
// ============================================================================
`timescale 1ns/1ps

module cortex_ams45_fpga_top #(
    parameter CLK_FREQ_HZ = 100_000_000
)(
    input  wire       CLK100MHZ,
    input  wire       ck_rst_n,     // Active-low reset
    input  wire [3:0] sw,           // sw[0]: learn_en, sw[1]: sleep_en, sw[2]: ext_analog_mode, sw[3]: stimulus_on
    input  wire [3:0] btn,          // btn[0]: manual spike burst inject
    input  wire       ext_ana_spk,  // Optional off-chip analog comparator spike (PMOD)
    output wire       spi_cs_n,     // PMOD SPI DAC CS_N
    output wire       spi_sclk,     // PMOD SPI DAC SCLK
    output wire       spi_mosi,     // PMOD SPI DAC MOSI
    output wire       ana_sleep,    // PMOD MTCMOS sleep control
    output wire       uart_rxd_out, // USB-UART TX to host PC
    output wire [3:0] led,          // led[0]=heartbeat, led[1]=AER req, led[2]=STDP pulse, led[3]=ana_sleep
    output wire [5:0] pmod_idac     // Parallel 6-bit IDAC header
);

    wire rst_n = ck_rst_n;

    // 1. On-chip Biological Stimulus Generator (10 kHz burst + LFSR stochastic spikes)
    reg [13:0] tick_cnt;
    reg        emu_tick;
    reg [15:0] lfsr;
    reg [7:0]  pre_spk_gen;
    reg [25:0] heartbeat_cnt;

    always @(posedge CLK100MHZ or negedge rst_n) begin
        if (!rst_n) begin
            tick_cnt      <= 14'd0;
            emu_tick      <= 1'b0;
            lfsr          <= 16'hACE1;
            pre_spk_gen   <= 8'd0;
            heartbeat_cnt <= 26'd0;
        end else begin
            heartbeat_cnt <= heartbeat_cnt + 26'd1;
            if (tick_cnt == 14'd999) begin // 100 kHz emulator tick (10 us)
                tick_cnt <= 14'd0;
                emu_tick <= 1'b1;
                lfsr     <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
                if (sw[3] || btn[0]) begin
                    // Channel 0 gets correlated burst; channels 1..7 get stochastic Poisson spikes
                    pre_spk_gen[0] <= (lfsr[2:0] == 3'b001) | btn[0];
                    pre_spk_gen[7:1] <= lfsr[7:1] & {7{lfsr[8]}};
                end else begin
                    pre_spk_gen <= 8'd0;
                end
            end else begin
                tick_cnt    <= tick_cnt + 14'd1;
                emu_tick    <= 1'b0;
                pre_spk_gen <= 8'd0;
            end
        end
    end

    // 2. Behavioral Analog DPI-LIF Array Emulator (active when sw[2]==0)
    wire [47:0] weights_flat;
    wire [7:0]  emu_post_spk;

    digital_lif_emulator #(
        .NUM_NEURONS(8),
        .V_TH(12'd240),
        .REFRACT_CYC(4'd4)
    ) u_lif_emu (
        .clk          (CLK100MHZ),
        .rst_n        (rst_n),
        .emu_tick     (emu_tick),
        .ana_sleep    (ana_sleep),
        .pre_spk      (pre_spk_gen),
        .weights_flat (weights_flat),
        .post_spk     (emu_post_spk)
    );

    wire [7:0] post_spk_mux = sw[2] ? {7'd0, ext_ana_spk} : emu_post_spk;

    // 3. Auto-acknowledge AER bus on standalone FPGA (or route to PMOD)
    wire       aer_req;
    wire [2:0] aer_addr;
    reg        aer_ack_r;
    always @(posedge CLK100MHZ or negedge rst_n) begin
        if (!rst_n) aer_ack_r <= 1'b0;
        else        aer_ack_r <= aer_req;
    end

    wire        stdp_event_pulse;
    wire [15:0] spike_count_out, ltp_count_out, ltd_count_out;

    // 4. Core CORTEX-AMS45 Digital SoC
    cortex_ams45_digital_top #(
        .CLK_FREQ_HZ(CLK_FREQ_HZ),
        .IDLE_SLEEP_CYCLES(16'd20000),
        .FRAME_DIV(500_000)
    ) u_soc (
        .clk              (CLK100MHZ),
        .rst_n            (rst_n),
        .learn_en         (sw[0]),
        .sleep_en         (sw[1]),
        .pre_spk_in       (pre_spk_gen),
        .post_spk_in      (post_spk_mux),
        .aer_req          (aer_req),
        .aer_ack          (aer_ack_r),
        .aer_addr         (aer_addr),
        .idac_ch0_code    (pmod_idac),
        .weights_flat     (weights_flat),
        .ana_sleep        (ana_sleep),
        .spi_cs_n         (spi_cs_n),
        .spi_sclk         (spi_sclk),
        .spi_mosi         (spi_mosi),
        .uart_tx          (uart_rxd_out),
        .stdp_event_pulse (stdp_event_pulse),
        .spike_count_out  (spike_count_out),
        .ltp_count_out    (ltp_count_out),
        .ltd_count_out    (ltd_count_out)
    );

    // Visible ~42 ms LED pulse stretchers for 10 ns AER/STDP strobes @ 100 MHz
    reg [21:0] aer_led_cnt, stdp_led_cnt;
    always @(posedge CLK100MHZ or negedge rst_n) begin
        if (!rst_n) begin
            aer_led_cnt  <= 22'd0;
            stdp_led_cnt <= 22'd0;
        end else begin
            if (aer_req)                    aer_led_cnt  <= 22'h3F_FFFF;
            else if (aer_led_cnt != 22'd0)  aer_led_cnt  <= aer_led_cnt - 22'd1;

            if (stdp_event_pulse)           stdp_led_cnt <= 22'h3F_FFFF;
            else if (stdp_led_cnt != 22'd0) stdp_led_cnt <= stdp_led_cnt - 22'd1;
        end
    end

    assign led[0] = heartbeat_cnt[25];
    assign led[1] = (aer_led_cnt != 22'd0);
    assign led[2] = (stdp_led_cnt != 22'd0);
    assign led[3] = ana_sleep;

endmodule
