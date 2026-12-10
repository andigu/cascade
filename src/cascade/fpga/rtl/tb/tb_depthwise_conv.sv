// tb_depthwise_conv.sv - full per-channel numerical check of the generated
// X/Z kernels and per-channel requant table.
`timescale 1ns/1ps
module tb_depthwise_conv;
  import decoder_pkg::*, surface_pkg::*;
  import decoder_params_pkg::*;
  localparam int BLK = 3;
  localparam int NPIX = 200;
  localparam int VALID_LANES = 8;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, vo;
  logic [VALID_LANES-1:0] vin_lanes;
  site_type_e st;
  logic [H*DWIN_W-1:0] windows;
  logic [H*M_W-1:0]    mult;
  logic [H*SH_W-1:0]   shift;
  logic [H*ACT_W-1:0]  dout;

  assign vin_lanes = {VALID_LANES{vin}};

  depthwise_conv #(.BLOCK_IDX(BLK), .VALID_LANES(VALID_LANES)) dut (.clk(clk), .rst_n(rst_n), .valid_in(vin_lanes), .site_type(st),
    .windows(windows), .dout(dout), .valid_out(vo));

  logic [H*ACT_W-1:0] expected_q [$];
  int errors = 0, recv = 0;

  function automatic logic [ACT_W-1:0] channel_golden(
      input logic [DWIN_W-1:0] window,
      input logic [DWGT_W-1:0] weights,
      input int n);
    longint acc, shifted;
    logic signed [ACC_W_DW-1:0] acc_narrow;
    int tap;
    acc = 0;
    for (tap = 0; tap < K_TAPS; tap++)
      acc += longint'($signed(window[tap*ACT_W +: ACT_W])) *
             longint'($signed(weights[tap*W_W +: W_W]));
    acc_narrow = acc[ACC_W_DW-1:0];
    // A power-of-two requant: a rounding shift by n.
    shifted = (longint'($signed(acc_narrow)) + ((n > 0) ? (longint'(1) <<< (n-1)) : 0)) >>> n;
    if (shifted > 127) return 8'sd127;
    if (shifted < -128) return -8'sd128;
    return shifted[ACT_W-1:0];
  endfunction

  function automatic logic [H*ACT_W-1:0] pixel_golden(
      input logic [H*DWIN_W-1:0] all_windows,
      input site_type_e kind);
    logic [H*ACT_W-1:0] value;
    logic [DWGT_W-1:0] weights;
    int c;
    for (c = 0; c < H; c++) begin
      weights = decoder_dw_kernel(BLK, c, int'(kind));
      value[c*ACT_W +: ACT_W] = channel_golden(
          all_windows[c*DWIN_W +: DWIN_W], weights, decoder_dw_shift(BLK, c));
    end
    return value;
  endfunction

  always @(posedge clk) if (rst_n) begin
    if (vo) begin
      logic [H*ACT_W-1:0] expected;
      expected = expected_q.pop_front();
      recv++;
      if (dout !== expected) begin
        errors++;
        if (errors <= 5) $display("  mismatch #%0d got=%h expected=%h", recv, dout, expected);
      end
    end
    if (vin) expected_q.push_back(pixel_golden(windows, st));
  end

  initial begin
    int i, c;
    rst_n = 0; vin = 0; windows = 0; st = SITE_X;
    repeat (3) @(negedge clk); rst_n = 1;
    for (i = 0; i < NPIX; i++) begin
      for (c = 0; c < H*K_TAPS; c++)
        windows[c*ACT_W +: ACT_W] = $random;
      st = i[0] ? SITE_Z : SITE_X;       // alternate type
      vin = 1; @(negedge clk);
    end
    vin = 0; repeat (30) @(negedge clk);
    if (errors == 0 && recv == NPIX)
      $display("TB tb_depthwise_conv: PASS (%0d numerical pixels)", recv);
    else
      $display("TB tb_depthwise_conv: FAIL (errors=%0d recv=%0d)", errors, recv);
    $finish;
  end
endmodule
