// fp32_lut.sv — table sigmoid or tanh of an FP32 value, latency
// FP_LAT + 2 + OUT_REGS (fp32_macc_hw, the grid-index register, the index
// register, then OUT_REGS table registers).
//
//   y = TABLE[clip(rint(x * 2^FRAC), -512, 511) + 512]    (rint: half to even)
//
// The index comes from one DSPFP32 add of a magic constant: x + 1.5*2^(23-FRAC)
// rounds x to the grid 2^-FRAC, half to even, and leaves the grid index in
// the low mantissa bits. This holds while |x| < 2^(22-FRAC); larger inputs
// saturate on their sign. The tables come from cascade/fpga/gen/lut.py through the
// generated package.
//
// FAST = 1 finds the index in fabric, without the DSPFP32, in 3 cycles, so
// the latency is 4 (g_fast). The index is the same: with t = x * 2^FRAC,
// stage 1 takes the integer part of |t|, its next bit, and the OR of the
// bits below; stage 2 rounds half to even, applies the sign, and clamps.
// |t| >= 1024 (and infinity or NaN) clamps on its sign, as the saturation
// above does. A zero or subnormal x gives index 512 (t = 0), as the
// flush to zero of the DSPFP32 does.
//
// OUT_REGS = 2 adds a second register after the table.

module fp32_lut import decoder_params_pkg::*, fp32_pkg::*; #(
  parameter bit TANH = 1'b0,            // 0: sigmoid (SIG_FRAC), 1: tanh (TANH_FRAC)
  parameter bit FAST = 1'b0,            // fabric index, latency 4 (header)
  parameter int OUT_REGS = 1            // registers after the table: 1 or 2 (FAST = 0)
)(
  input  logic        clk,
  input  logic        rst_n,
  input  logic [31:0] x,
  output logic [31:0] y
);
  localparam int FRAC = TANH ? TANH_FRAC : SIG_FRAC;
  localparam int MACC_LATENCY = FP_LAT;  // the DSPFP32 add (FAST = 0)
  localparam logic [31:0] FP_ONE = 32'h3F80_0000;
  // 1.5 * 2^(23-FRAC): exponent 127 + 23 - FRAC, mantissa 0.5
  localparam logic [31:0] MAGIC = {1'b0, 8'(127 + 23 - FRAC), 23'h40_0000};
  localparam logic [7:0] SAT_EXP = 8'(127 + 22 - FRAC);

  logic [31:0] rom [1024];
  initial for (int i = 0; i < 1024; i++) rom[i] = TANH ? tanh_lut(i) : sig_lut(i);

  // stage 1: y = 1.0 * x + MAGIC on one DSPFP32
  logic [31:0] shifted;
  logic unused_v;
  fp32_macc_hw u_round (
    .clk(clk), .rst_n(rst_n), .valid_in(1'b1),
    .a(FP_ONE), .b(x), .c(MAGIC), .y(shifted), .valid_out(unused_v));

  logic [1:0] side;                         // {sign, saturate}, aligned with shifted
  logic x_sat;
  assign x_sat = x[30:23] >= SAT_EXP;
  delay_line #(.WIDTH(2), .DELAY(MACC_LATENCY)) u_side
    (.clk(clk), .din({x[31], x_sat}), .dout(side[1:0]));

  // stage 2: grid index k. Unsaturated, shifted has MAGIC's exponent, so
  // k = shifted - MAGIC is the mantissa difference, within +-2^22.
  logic signed [23:0] k;
  assign k = $signed({1'b0, shifted[22:0]}) - 24'sh40_0000;

  logic below, above, sat_q, neg_q;
  logic [9:0] k_low;
  always_ff @(posedge clk) begin
    below <= k < -512;
    above <= k > 511;
    k_low <= k[9:0];
    sat_q <= side[0];
    neg_q <= side[1];
  end

  // stage 3: clamped table index
  logic [9:0] index;
  always_ff @(posedge clk)
    if (sat_q)      index <= neg_q ? 10'd0 : 10'd1023;
    else if (below) index <= 10'd0;
    else if (above) index <= 10'd1023;
    else            index <= k_low ^ 10'h200;   // k + 512 for -512 <= k <= 511

  // FAST: the index in fabric. With FAST, the stages above have no load and
  // synthesis removes them.
  logic [9:0] index_fast, index_read;
  if (FAST) begin : g_fast
    // |x| < 2^(-1-FRAC) (exponent below E_LO) rounds to 0; |x| >= 2^(10-FRAC)
    // (exponent E_HI or more) clamps. Between them, t = m * 2^(u - 24) with
    // the 24-bit significand m and u = exponent - E_LO in 0 .. 10.
    localparam int E_LO = 126 - FRAC;
    localparam int E_HI = 137 - FRAC;
    logic [7:0] e;
    logic [33:0] w;                         // m << u: |t| * 2^24
    assign e = x[30:23];
    assign w = {10'b0, 1'b1, x[22:0]} << 4'(e - 8'(E_LO));
    // stage 1: the integer part of |t|, the round bit, the sticky bit
    logic [9:0] ip;
    logic rb, st, neg, big;
    always_ff @(posedge clk) begin
      neg <= x[31];
      big <= e >= 8'(E_HI);
      if (e < 8'(E_LO) || e >= 8'(E_HI)) begin
        ip <= '0;
        rb <= 1'b0;
        st <= 1'b0;
      end else begin
        ip <= w[33:24];
        rb <= w[23];
        st <= |w[22:0];
      end
    end
    // stage 2: q = rint(|t|) (half to even), then the clamped index
    logic [10:0] q;
    assign q = {1'b0, ip} + 11'(rb && (st || ip[0]));
    always_ff @(posedge clk)
      if (big)      index_fast <= neg ? 10'd0 : 10'd1023;
      else if (neg) index_fast <= (q > 11'd512) ? 10'd0 : 10'(11'd512 - q);
      else          index_fast <= (q > 11'd511) ? 10'd1023 : 10'(11'd512 + q);
    // stage 3: a fabric copy of the index.
    logic [9:0] index_fast_q;
    always_ff @(posedge clk) index_fast_q <= index_fast;
    assign index_read = index_fast_q;
  end else begin : g_dsp_index
    assign index_read = '0;
  end

  initial if (OUT_REGS < 1 || OUT_REGS > 2 || (FAST && OUT_REGS != 1))
    $error("fp32_lut: OUT_REGS must be 1 or 2, and 1 with FAST");

  // stage 4: table read
  logic [31:0] y_r;
  if (OUT_REGS == 2) begin : g_out2
    always_ff @(posedge clk) begin
      y_r <= rom[index];
      y <= y_r;
    end
  end else begin : g_out1
    always_ff @(posedge clk) y <= rom[FAST ? index_read : index];
  end

endmodule : fp32_lut
