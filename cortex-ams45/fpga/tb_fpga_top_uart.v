// ============================================================================
// CORTEX-AMS45 // Full Arty S7 FPGA Top + 115200-Baud UART Frame Verification
// Instantiates the exact `cortex_ams45_fpga_top` synthesis target, injects
// stimulus via `sw[3]` / `btn[0]`, verifies LED pulse stretchers (`led[1..2]`),
// MTCMOS sleep (`led[3]`), and decodes a live 12-byte 0xA55A UART packet.
// ============================================================================
`timescale 1ns/1ps

module tb_fpga_top_uart;

    reg        clk = 0;
    reg        ck_rst_n = 0;
    reg  [3:0] sw = 4'b1011; // learn_en=1, sleep_en=1, ext=0, stim_on=1
    reg  [3:0] btn = 4'b0001;
    reg        ext_ana_spk = 0;

    wire       spi_cs_n, spi_sclk, spi_mosi, ana_sleep, uart_rxd_out;
    wire [3:0] led;
    wire [5:0] pmod_idac;

    always #5 clk = ~clk; // 100 MHz

    cortex_ams45_fpga_top #(
        .CLK_FREQ_HZ(100_000_000)
    ) dut (
        .CLK100MHZ    (clk),
        .ck_rst_n     (ck_rst_n),
        .sw           (sw),
        .btn          (btn),
        .ext_ana_spk  (ext_ana_spk),
        .spi_cs_n     (spi_cs_n),
        .spi_sclk     (spi_sclk),
        .spi_mosi     (spi_mosi),
        .ana_sleep    (ana_sleep),
        .uart_rxd_out (uart_rxd_out),
        .led          (led),
        .pmod_idac    (pmod_idac)
    );

    // 115200-baud UART RX decoder (bit period = 1e9 / 115200 = 8680.55 ns)
    localparam real BIT_NS = 1_000_000_000.0 / 115200.0;
    reg [7:0] rx_bytes [0:11];
    integer   bidx, bit_i;
    reg [7:0] cur_byte;
    reg       saw_aer_led = 0, saw_stdp_led = 0, saw_sleep_led = 0;

    always @(posedge clk) begin
        if (led[1]) saw_aer_led  <= 1'b1;
        if (led[2]) saw_stdp_led <= 1'b1;
        if (led[3]) saw_sleep_led <= 1'b1;
    end

    reg [15:0] dec_spk, dec_ltp, dec_ltd;
    reg [5:0]  dec_w0;
    reg        dec_sleep;
    reg [7:0]  dec_chk;

    initial begin
        $display("=== CORTEX-AMS45 Full Arty S7 FPGA Top + UART 0xA55A Verification ===");
        ck_rst_n = 0;
        #200;
        ck_rst_n = 1;

        // Wait for 1st UART frame (FRAME_DIV=500,000 cycles = 5 ms @ 100 MHz)
        // Drive active bursts during first 5.2 ms, then test sleep after frame
        for (bidx = 0; bidx < 12; bidx = bidx + 1) begin
            @(negedge uart_rxd_out); // Start bit falling edge
            #(BIT_NS * 1.5);
            for (bit_i = 0; bit_i < 8; bit_i = bit_i + 1) begin
                cur_byte[bit_i] = uart_rxd_out;
                #BIT_NS;
            end
            rx_bytes[bidx] = cur_byte;
        end

        dec_spk   = {rx_bytes[2], rx_bytes[3]};
        dec_ltp   = {rx_bytes[4], rx_bytes[5]};
        dec_ltd   = {rx_bytes[6], rx_bytes[7]};
        dec_sleep = rx_bytes[8][7];
        dec_w0    = rx_bytes[8][5:0];
        dec_chk   = rx_bytes[3] ^ rx_bytes[5] ^ rx_bytes[7] ^ {2'b0, dec_w0} ^ rx_bytes[9];

        $display("[UART FRAME] hdr=0x%02X%02X tag=0x%02X spk=%0d ltp=%0d ltd=%0d w0=%0d sleep=%b chk=0x%02X (exp 0x%02X)",
                 rx_bytes[0], rx_bytes[1], rx_bytes[10], dec_spk, dec_ltp, dec_ltd, dec_w0, dec_sleep, rx_bytes[11], dec_chk);
        $display("[FPGA LEDS]  aer_led=%b stdp_led=%b", saw_aer_led, saw_stdp_led);

        if (rx_bytes[0] !== 8'hA5 || rx_bytes[1] !== 8'h5A || rx_bytes[10] !== 8'hC4 || rx_bytes[11] !== dec_chk) begin
            $display("FAIL: UART 0xA55A frame or checksum mismatch!");
            $finish;
        end
        if (dec_spk == 0 || !saw_aer_led || !saw_stdp_led) begin
            $display("FAIL: FPGA stimulus did not trigger AER/STDP LEDs and spikes!");
            $finish;
        end

        // Turn off stimulus and allow residual DPI-LIF membrane current to decay + 200 us idle timer
        sw[3]  = 1'b0;
        btn[0] = 1'b0;
        #600_000;
        $display("[FPGA SLEEP] ana_sleep=%b led[3]=%b", ana_sleep, led[3]);
        if (ana_sleep !== 1'b1 || led[3] !== 1'b1) begin
            $display("FAIL: MTCMOS sleep LED did not assert when idle!");
            $finish;
        end

        $display("PASS: ARTY S7 FPGA TOP + 115200-BAUD UART + LED + SLEEP VERIFIED!");
        $finish;
    end

endmodule
