// tb_gru_gate_lane.sv — proves that gru_gate_lane computes one GRU state
// update bit-exactly, (FUSE ? 4 : 6) FP_LAT + 2 LUT cycles after its inputs:
//
//   r = sig(a_r + c_r), z = sig(a_z + c_z), n = tanh(a_n + r c_n),
//   h' = n + z (h - n)
//
// with every multiply-add unfused (round the product, then the add) and the
// tables of the generated package at the rounded grid index (tb_fp32_lut).
// FUSE 0 rounds r c_n and z (h - n) before their adds against -0, which is
// exact, so both forms give the same word. Three instances: FUSE 0 and 1
// with OUT_REGS 1 (gru_cell), and FUSE 1 with OUT_REGS 2 (bb_tail). A new
// random input enters every cycle; e1_valid must follow valid_in by FP_LAT.
`timescale 1ns/1ps
module tb_gru_gate_lane;
  import decoder_params_pkg::*;
  import fp32_pkg::*;
  localparam int T = 3000;
  localparam int NI = 3;
  localparam logic [31:0] FP_ONE = 32'h3f80_0000;
  localparam logic [31:0] FP_NEG_ZERO = 32'h8000_0000;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin;
  logic [31:0] ar, az, an, cr, cz, cn, ho;
  logic [31:0] hn0, hn1, hn2;
  logic ev0, ev1, ev2;
  int cycle = 0;

  gru_gate_lane #(.FUSE(1'b0)) u0 (.clk(clk), .rst_n(rst_n), .valid_in(vin), .a_r(ar), .a_z(az),
    .a_n(an), .c_r(cr), .c_z(cz), .c_n(cn), .h_old(ho), .h_new(hn0), .e1_valid(ev0));
  gru_gate_lane #(.FUSE(1'b1)) u1 (.clk(clk), .rst_n(rst_n), .valid_in(vin), .a_r(ar), .a_z(az),
    .a_n(an), .c_r(cr), .c_z(cz), .c_n(cn), .h_old(ho), .h_new(hn1), .e1_valid(ev1));
  gru_gate_lane #(.FUSE(1'b1), .LUT_OUT_REGS(2)) u2 (.clk(clk), .rst_n(rst_n), .valid_in(vin),
    .a_r(ar), .a_z(az), .a_n(an), .c_r(cr), .c_z(cz), .c_n(cn), .h_old(ho), .h_new(hn2),
    .e1_valid(ev2));

  function automatic int lut_lat(input int i);
    return FP_LAT + 2 + (i == 2 ? 2 : 1);
  endfunction
  function automatic int lat(input int i);
    return (i == 0 ? 6 : 4) * FP_LAT + 2 * lut_lat(i);
  endfunction

  function automatic logic [31:0] gmacc(input logic [31:0] xa, xb, xc);
    logic [31:0] p;
    p = fp32_ftz($shortrealtobits($bitstoshortreal(xa) * $bitstoshortreal(xb)));
    return fp32_ftz($shortrealtobits($bitstoshortreal(p) + $bitstoshortreal(xc)));
  endfunction

  // rint (half to even) of x * 2^f, clipped to -512..511, plus 512 (fp32_lut)
  function automatic int gindex(input logic [31:0] xv, input int f);
    real t, fl, d;
    int k;
    if (xv[30:23] == 8'd0) return 512;
    t = $bitstoshortreal(xv) * (2.0 ** f);
    if (t > 1.0e6) return 1023;
    if (t < -1.0e6) return 0;
    fl = $floor(t);
    d = t - fl;
    k = int'(fl);
    if (d > 0.5 || (d == 0.5 && (k % 2 != 0))) k = k + 1;
    if (k < -512) k = -512;
    if (k > 511) k = 511;
    return k + 512;
  endfunction

  function automatic logic [31:0] golden(input logic [31:0] xar, xaz, xan, xcr, xcz, xcn, xho);
    logic [31:0] r, z, n, d;
    r = sig_lut(gindex(gmacc(FP_ONE, xar, xcr), SIG_FRAC));
    z = sig_lut(gindex(gmacc(FP_ONE, xaz, xcz), SIG_FRAC));
    n = tanh_lut(gindex(gmacc(r, xcn, xan), TANH_FRAC));
    d = gmacc(FP_ONE, xho, {~n[31], n[30:0]});
    return gmacc(z, d, n);
  endfunction

  // pre-activations and states of moderate size
  function automatic logic [31:0] randfp(input int lo, input int span);
    logic s; logic [7:0] e; logic [22:0] m;
    s = $random; e = 8'(lo + ({$random} % span)); m = $random;
    return {s, e, m};
  endfunction

  logic [31:0] want_q [$];
  int want_c [$];
  logic vh [T + 64];
  int errors = 0, checked = 0;

  always @(posedge clk) if (rst_n) begin
    logic [31:0] hn [NI];
    logic ev [NI];
    hn[0] = hn0; hn[1] = hn1; hn[2] = hn2;
    ev[0] = ev0; ev[1] = ev1; ev[2] = ev2;
    vh[cycle] = vin;
    if (cycle >= 16 && cycle < T) begin
      for (int i = 0; i < NI; i++)
        if (cycle >= lat(i) + 16) begin
          logic [31:0] want;
          want = want_q[cycle - lat(i) - 16];
          if (hn[i] !== want) begin
            errors++;
            if (errors <= 5) $display("  MISMATCH u%0d cycle %0d got %h exp %h", i, cycle, hn[i], want);
          end else checked++;
        end
      for (int i = 0; i < NI; i++)
        if (cycle >= FP_LAT + 16 && ev[i] !== vh[cycle - FP_LAT]) begin
          errors++;
          if (errors <= 5) $display("  VALID u%0d cycle %0d e1_valid %b exp %b", i, cycle, ev[i], vh[cycle - FP_LAT]);
        end
    end
    cycle <= cycle + 1;
  end

  initial begin
    rst_n = 0; vin = 0;
    {ar, az, an, cr, cz, cn, ho} = '0;
    repeat (3) @(negedge clk); rst_n = 1;
    while (cycle < T + 10) begin
      ar = randfp(122, 8); az = randfp(122, 8); an = randfp(122, 8);
      cr = randfp(122, 8); cz = randfp(122, 8); cn = randfp(122, 8);
      ho = randfp(118, 9); vin = $random;
      // the input entering at this cycle's edge is the one under test at cycle + lat
      if (cycle >= 16) want_q.push_back(golden(ar, az, an, cr, cz, cn, ho));
      @(negedge clk);
    end
    if (errors == 0 && checked > 0) $display("TB tb_gru_gate_lane: PASS (%0d checks, %0d instances)", checked, NI);
    else $display("TB tb_gru_gate_lane: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
