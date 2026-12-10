// post_norm.sv — post-norm residual stage of one layer (docs/integer_spec.md,
// "Residual stage"). Per channel c, with x the INT8 skip code and acc the
// contract accumulator:
//
//   p    = ((x * Ms[c]) << js[c]) + ((acc * Mm[c]) << jm[c]) + C[c]
//   code = clamp(p >>> k[c], -128, 127)
//
// Ms, Mm, js, jm, C and k are per-channel constants of decoder_params_pkg
// (decoder_residual_*); C holds the BatchNorm shift and the rounding half.
// One DSP58 per channel; every stage is registered, II = 1. Two forms:
//
// FORM 0 (pre-adder; surface and color, where Ms = Mm, latency
// POST_NORM_LAT = 5):
//
//   t    = (x << js) + (acc << jm)            // DSP58 pre-adder, D + A
//   p    = t * Mm + C                         // multiplier and post-adder
//   code = clamp(p >>> k, -128, 127)          // fabric
//
// FORM 1 (split; BB, latency 6), for a jm too large for acc << jm on the
// DSP58 A port:
//
//   p'   = acc * Mm + ((((x * Ms) << js) + C) >> jm)
//   code = clamp(p' >>> (k - jm), -128, 127)
//
// which is exact: acc * Mm is an integer, so floor((acc Mm 2^jm + D) / 2^k)
// = floor((acc Mm + floor(D / 2^jm)) / 2^(k - jm)). jm <= k always.
//
//   stage 1: x * Ms in fabric (a constant multiply of an INT8)
//   stage 2: the DSP58 A register, and ((x * Ms << js) + C) >> jm in fabric
//   stage 3: the DSP58 product (M register) and C register
//   stage 4: the DSP58 post-adder (P register)
//   stage 5: the shifted sum in a fabric register next to the DSP58
//   stage 6: saturate
//
// The DSP58 A port operand (t in form 0, acc in form 1) is A_W = 27 bits; the
// generators check that every trained value fits. Form 0 puts DONT_TOUCH +
// KEEP on the valid shift register vsr.
(* keep_hierarchy = "yes" *)
module post_norm import decoder_pkg::*, decoder_params_pkg::*; #(
  parameter int BLOCK_IDX = 0,
  parameter int FORM = 0
)(
  input  logic                      clk,
  input  logic                      rst_n,
  input  logic                      valid_in,
  input  logic [H*MONARCH_ACC_W-1:0] acc,     // contract accumulators
  input  logic [PIX_W-1:0]          skip,     // INT8 skip codes, aligned with acc
  output logic [PIX_W-1:0]          dout,     // INT8 residual stream out
  output logic                      valid_out
);
  localparam int A_W = 27;
  localparam int MW = RESIDUAL_M_W;
  localparam int PW = RESIDUAL_P_W;
  localparam int LAT = (FORM == 1) ? 6 : POST_NORM_LAT;

  initial
    if (FORM == 0 && POST_NORM_LAT != 5) $error("post_norm: POST_NORM_LAT does not match the pipeline");

  (* DONT_TOUCH = FORM == 0 ? "TRUE" : "FALSE", KEEP = FORM == 0 ? "TRUE" : "FALSE" *) logic [LAT-1:0] vsr;
  always_ff @(posedge clk)
    if (!rst_n) vsr <= '0;
    else vsr <= {vsr, valid_in};
  assign valid_out = vsr[LAT-1];

  if (FORM == 0) begin : g_preadd
    // The constants are bound to localparams first; Icarus rejects a genvar in
    // a function call in an expression.
    for (genvar c = 0; c < H; c++) begin : g_ch
      localparam int J = decoder_residual_skip_shift(BLOCK_IDX, c);
      localparam int A = decoder_residual_main_shift(BLOCK_IDX, c);
      localparam logic signed [MW-1:0] M = MW'(decoder_residual_main_mult(BLOCK_IDX, c));
      localparam logic signed [PW-1:0] C = PW'(decoder_residual_offset(BLOCK_IDX, c));
      localparam int K = decoder_residual_shift(BLOCK_IDX, c);
      localparam logic signed [MW-1:0] MS = MW'(decoder_residual_skip_mult(BLOCK_IDX, c));
      localparam int QW = PW - K;
      initial if (MS != M) $error("post_norm: the pre-adder form needs skip_mult = main_mult (block %0d, channel %0d)", BLOCK_IDX, c);
      localparam int XW = (QW > 9) ? QW : 9;

      // DSP58 registers: A and D, AD, M, P.
      logic signed [A_W-1:0] a_q, d_q, ad_q;
      logic signed [PW-1:0] m_q, p_q;
      always_ff @(posedge clk) begin
        a_q  <= A_W'($signed(acc[c*MONARCH_ACC_W +: MONARCH_ACC_W])) <<< A;
        d_q  <= A_W'($signed(skip[c*ACT_W +: ACT_W])) <<< J;
        ad_q <= a_q + d_q;
        m_q  <= ad_q * M;
        p_q  <= m_q + C;
      end

      // Shift by the constant K, then clamp to INT8. The shifted value is
      // sign-extended to at least 9 bits so the clamp compares are well-formed.
      logic signed [QW-1:0] shifted;
      logic signed [XW-1:0] shifted_x;
      logic [ACT_W-1:0] q;
      assign shifted = p_q[PW-1:K];
      assign shifted_x = XW'(shifted);
      always_ff @(posedge clk)
        if (shifted_x > 127) q <= 8'sd127;
        else if (shifted_x < -128) q <= -8'sd128;
        else q <= shifted_x[ACT_W-1:0];
      assign dout[c*ACT_W +: ACT_W] = q;
    end
  end else begin : g_split
    for (genvar c = 0; c < H; c++) begin : g_ch
      localparam logic signed [MW-1:0] MS = MW'(decoder_residual_skip_mult(BLOCK_IDX, c));
      localparam logic signed [MW-1:0] MM = MW'(decoder_residual_main_mult(BLOCK_IDX, c));
      localparam int JS = decoder_residual_skip_shift(BLOCK_IDX, c);
      localparam int JM = decoder_residual_main_shift(BLOCK_IDX, c);
      localparam logic signed [PW-1:0] OFF = PW'(decoder_residual_offset(BLOCK_IDX, c));
      localparam int K = decoder_residual_shift(BLOCK_IDX, c);

      logic signed [A_W-1:0] a1, a2;
      (* use_dsp = "no" *) logic signed [ACT_W+MW-1:0] s1;
      logic signed [PW-1:0] s2, c3;
      logic signed [PW-1:0] m3;
      logic signed [PW-1:0] p4;
      logic signed [ACT_W-1:0] q6;

      always_ff @(posedge clk) begin
        a1 <= A_W'($signed(acc[c*MONARCH_ACC_W +: MONARCH_ACC_W]));
        s1 <= $signed(skip[c*ACT_W +: ACT_W]) * MS;
        a2 <= a1;
        s2 <= ((PW'(s1) <<< JS) + OFF) >>> JM;
        m3 <= PW'(a2) * PW'(MM);
        c3 <= s2;
        p4 <= m3 + c3;
      end

      logic signed [PW-(K-JM)-1:0] shifted5;
      always_ff @(posedge clk) begin
        shifted5 <= p4[PW-1:K-JM];
        if (shifted5 > 127) q6 <= 8'sd127;
        else if (shifted5 < -128) q6 <= -8'sd128;
        else q6 <= shifted5[ACT_W-1:0];
      end

      assign dout[c*ACT_W +: ACT_W] = q6;
    end
  end

endmodule : post_norm
