// gru_gate_lane.sv — the elementwise pipeline of one GRU lane: from the
// gate pre-activations of one hidden unit to its new state.
//
//   e1: s_r = a_r + c_r, s_z = a_z + c_z
//   e2: r = sigmoid(s_r), z = sigmoid(s_z)                     (fp32_lut)
//   e3: rc = r * c_n; e4: s_n = a_n + rc; e5: n = tanh(s_n)
//   e6: d = h - n; e7: zd = z * d; e8: h' = n + zd
//
// a_* come from W_ih x + b_ih, c_* from W_hh h + b_hh, h_old is the unit's
// old state; all arrive on the same cycle. FUSE = 1 computes s_n = r * c_n +
// a_n and h' = z * d + n on one DSPFP32 each (no u_rc, u_zd). Both forms give
// the same h': the DSPFP32 rounds the product before the add, and u_rc and
// u_zd add an exact -0 to the product. LUT_FAST and LUT_OUT_REGS
// set the tables (fp32_lut FAST, OUT_REGS).
//
// valid_in drives the first two multiply-adds; e1_valid is u_sr's result
// valid (the caller delays it to the lane valid). The other DSPFP32s run
// free (valid_in 1). gru_cell runs its lanes here (FUSE = ELEM_FUSE);
// bb_tail its G gate lanes (FUSE 1, LUT_OUT_REGS 2).
// Latency: (FUSE ? 4 : 6) MACC + 2 LUT, MACC = fp32_pkg::FP_LAT,
// LUT = fp32_lut latency.

module gru_gate_lane import fp32_pkg::*; #(
  parameter bit FUSE = 1'b0,
  parameter bit LUT_FAST = 1'b0,
  parameter int LUT_OUT_REGS = 1
)(
  input  logic        clk,
  input  logic        rst_n,
  input  logic        valid_in,
  input  logic [31:0] a_r, a_z, a_n,
  input  logic [31:0] c_r, c_z, c_n,
  input  logic [31:0] h_old,
  output logic [31:0] h_new,
  output logic        e1_valid
);
  localparam int MACC_LATENCY = FP_LAT;
  localparam int LUT_LATENCY = LUT_FAST ? 4 : FP_LAT + 2 + LUT_OUT_REGS;   // fp32_lut
  localparam logic [31:0] FP_ONE = 32'h3f80_0000;
  localparam logic [31:0] FP_NEG_ZERO = 32'h8000_0000;

  // e1, e2
  logic [31:0] s_r, s_z, r, z;
  logic unused_v;
  fp32_macc_hw u_sr (.clk(clk), .rst_n(rst_n), .valid_in(valid_in),
    .a(FP_ONE), .b(a_r), .c(c_r), .y(s_r), .valid_out(e1_valid));
  fp32_macc_hw u_sz (.clk(clk), .rst_n(rst_n), .valid_in(valid_in),
    .a(FP_ONE), .b(a_z), .c(c_z), .y(s_z), .valid_out(unused_v));
  fp32_lut #(.TANH(1'b0), .FAST(LUT_FAST), .OUT_REGS(LUT_OUT_REGS)) u_sig_r
    (.clk(clk), .rst_n(rst_n), .x(s_r), .y(r));
  fp32_lut #(.TANH(1'b0), .FAST(LUT_FAST), .OUT_REGS(LUT_OUT_REGS)) u_sig_z
    (.clk(clk), .rst_n(rst_n), .x(s_z), .y(z));

  // side data for the n gate and the update
  logic [31:0] a_n_2, c_n_2, h_old_2;
  delay_line #(.WIDTH(96), .DELAY(MACC_LATENCY + LUT_LATENCY)) u_side2
    (.clk(clk), .din({a_n, c_n, h_old}), .dout({a_n_2, c_n_2, h_old_2}));

  // e3, e4, e5
  logic [31:0] s_n, n;
  logic [31:0] a_n_3, z_3, h_old_3;
  delay_line #(.WIDTH(96), .DELAY(FUSE ? 0 : MACC_LATENCY)) u_side3
    (.clk(clk), .din({a_n_2, z, h_old_2}), .dout({a_n_3, z_3, h_old_3}));
  if (FUSE) begin : g_fuse_n
    fp32_macc_hw u_sn (.clk(clk), .rst_n(rst_n), .valid_in(1'b1),
      .a(r), .b(c_n_2), .c(a_n_2), .y(s_n), .valid_out());
  end else begin : g_n
    logic [31:0] rc;
    fp32_macc_hw u_rc (.clk(clk), .rst_n(rst_n), .valid_in(1'b1),
      .a(r), .b(c_n_2), .c(FP_NEG_ZERO), .y(rc), .valid_out());
    fp32_macc_hw u_sn (.clk(clk), .rst_n(rst_n), .valid_in(1'b1),
      .a(FP_ONE), .b(a_n_3), .c(rc), .y(s_n), .valid_out());
  end
  fp32_lut #(.TANH(1'b1), .FAST(LUT_FAST), .OUT_REGS(LUT_OUT_REGS)) u_tanh
    (.clk(clk), .rst_n(rst_n), .x(s_n), .y(n));

  logic [31:0] z_5, h_old_5;
  delay_line #(.WIDTH(64), .DELAY(MACC_LATENCY + LUT_LATENCY)) u_side5
    (.clk(clk), .din({z_3, h_old_3}), .dout({z_5, h_old_5}));

  // e6, e7, e8
  logic [31:0] d, z_6, n_6;
  fp32_macc_hw u_d (.clk(clk), .rst_n(rst_n), .valid_in(1'b1),
    .a(FP_ONE), .b(h_old_5), .c({~n[31], n[30:0]}), .y(d), .valid_out());
  delay_line #(.WIDTH(64), .DELAY(MACC_LATENCY)) u_side6
    (.clk(clk), .din({z_5, n}), .dout({z_6, n_6}));
  if (FUSE) begin : g_fuse_h
    fp32_macc_hw u_h (.clk(clk), .rst_n(rst_n), .valid_in(1'b1),
      .a(z_6), .b(d), .c(n_6), .y(h_new), .valid_out());
  end else begin : g_h
    logic [31:0] zd, n_7;
    fp32_macc_hw u_zd (.clk(clk), .rst_n(rst_n), .valid_in(1'b1),
      .a(z_6), .b(d), .c(FP_NEG_ZERO), .y(zd), .valid_out());
    delay_line #(.WIDTH(32), .DELAY(MACC_LATENCY)) u_side7
      (.clk(clk), .din(n_6), .dout(n_7));
    fp32_macc_hw u_h (.clk(clk), .rst_n(rst_n), .valid_in(1'b1),
      .a(FP_ONE), .b(n_7), .c(zd), .y(h_new), .valid_out());
  end

endmodule : gru_gate_lane
