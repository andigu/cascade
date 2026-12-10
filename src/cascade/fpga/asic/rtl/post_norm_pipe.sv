// post_norm_pipe.sv: rtl/common/post_norm.sv with a two-clock constant
// multiply, which port.sh (CASCADE_PIPE=1) installs as common/post_norm.sv.
// The post-norm residual stage of one layer (docs/integer_spec.md,
// "Residual stage"). Per channel c, with x the INT8 skip code and acc the
// contract accumulator:
//
//   p    = ((x * Ms[c]) << js[c]) + ((acc * Mm[c]) << jm[c]) + C[c]
//   code = clamp(p >>> k[c], -128, 127)
//
// Ms, Mm, js, jm, C and k are per-channel constants of decoder_params_pkg
// (decoder_residual_*); C holds the BatchNorm shift and the rounding half.
// Every stage is registered, II = 1. The surface decoder has Ms = Mm, so
// the stage takes the pre-adder form of post_norm.sv FORM 0:
//
//   t    = (x << js) + (acc << jm)            // DSP58 pre-adder, D + A
//   p    = t * Mm + C                         // multiplier and post-adder
//   code = clamp(p >>> k, -128, 127)          // fabric
//
// In this port, POST_NORM_LAT is 6 (port.sh sets it in decoder_pkg):
// the multiply by the constant Mm takes two clocks. The first clock reduces
// the signed-digit (NAF) terms of t * Mm with a carry-save tree to a sum and a
// carry word; the second clock adds the two words. Every word is PW bits, and
// the arithmetic is exact modulo 2^PW.
//
// The pre-adder operand t is A_W = 27 bits; the generator checks that every
// trained value fits. The valid shift register vsr carries DONT_TOUCH + KEEP.
(* keep_hierarchy = "yes" *)
module post_norm import decoder_pkg::*, decoder_params_pkg::*; #(
  parameter int BLOCK_IDX = 0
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
  localparam int LAT = POST_NORM_LAT;

  initial
    if (POST_NORM_LAT != 6) $error("post_norm: POST_NORM_LAT does not match the pipeline");

  // Non-adjacent form of a constant: M = sum(pos bits) - sum(neg bits).
  function automatic logic [2*(MW+1)-1:0] naf(input longint m);
    logic [MW:0] pos, neg;
    pos = '0; neg = '0;
    for (int i = 0; i <= MW; i++) begin
      if (m % 2 != 0) begin
        if (((m % 4) + 4) % 4 == 1) begin pos[i] = 1'b1; m = m - 1; end
        else begin neg[i] = 1'b1; m = m + 1; end
      end
      m = m >>> 1;
    end
    return {neg, pos};
  endfunction
  function automatic int ones(input logic [MW:0] v, input int below);
    int n = 0;
    for (int i = 0; i < below && i <= MW; i++) n += v[i];
    return n;
  endfunction
  // Number of words after lvl levels of 3:2 carry-save reduction.
  function automatic int words_after(input int n, input int lvl);
    for (int l = 0; l < lvl; l++) n = 2*(n/3) + n%3;
    return n;
  endfunction
  function automatic int levels(input int n);
    int l = 0;
    while (n > 2) begin n = 2*(n/3) + n%3; l++; end
    return l;
  endfunction


  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [LAT-1:0] vsr;
  always_ff @(posedge clk)
    if (!rst_n) vsr <= '0;
    else vsr <= {vsr, valid_in};
  assign valid_out = vsr[LAT-1];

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

    // Registers: A and D, AD, the carry-save pair, M, P.
    localparam logic [2*(MW+1)-1:0] NAF = naf(longint'(M));
    localparam logic [MW:0] NPOS = NAF[MW:0];
    localparam logic [MW:0] NNEG = NAF[2*(MW+1)-1:MW+1];
    localparam int NP = ones(NPOS, MW+1);
    localparam int NN = ones(NNEG, MW+1);
    // Terms: one per digit, and the constant NN that completes each negated
    // term (-x = ~x + 1).
    localparam int NT = NP + NN + ((NN > 0) ? 1 : 0);
    localparam int NL = levels(NT);
    localparam int NTW = (NT > 0) ? NT : 1;

    logic signed [A_W-1:0] a_q, d_q, ad_q;
    logic signed [PW-1:0] m_q, p_q;
    logic [PW-1:0] cs_s_q, cs_c_q;
    logic [PW-1:0] ad_x;
    assign ad_x = PW'(ad_q);                 // sign-extended to PW bits
    logic [PW-1:0] t [NL+1][NTW];

    for (genvar i = 0; i <= MW; i++) begin : g_term
      if (NPOS[i]) begin : g_pos
        assign t[0][ones(NPOS, i)] = ad_x << i;
      end
      if (NNEG[i]) begin : g_neg
        assign t[0][NP + ones(NNEG, i)] = ~(ad_x << i);
      end
    end
    if (NN > 0) begin : g_corr
      assign t[0][NP + NN] = PW'(NN);
    end
    for (genvar l = 0; l < NL; l++) begin : g_lvl
      localparam int N = words_after(NT, l);
      localparam int G = N / 3;
      for (genvar g = 0; g < G; g++) begin : g_csa
        logic [PW-1:0] x, y, z;
        assign x = t[l][3*g]; assign y = t[l][3*g+1]; assign z = t[l][3*g+2];
        assign t[l+1][2*g]   = x ^ y ^ z;
        assign t[l+1][2*g+1] = ((x & y) | (x & z) | (y & z)) << 1;
      end
      for (genvar r = 0; r < N % 3; r++) begin : g_pass
        assign t[l+1][2*G+r] = t[l][3*G+r];
      end
    end
    localparam int NF = words_after(NT, NL);  // 0, 1 or 2 words

    always_ff @(posedge clk) begin
      a_q  <= A_W'($signed(acc[c*MONARCH_ACC_W +: MONARCH_ACC_W])) <<< A;
      d_q  <= A_W'($signed(skip[c*ACT_W +: ACT_W])) <<< J;
      ad_q <= a_q + d_q;
      cs_s_q <= (NF >= 1) ? t[NL][0] : '0;
      cs_c_q <= (NF >= 2) ? t[NL][NF >= 2 ? 1 : 0] : '0;
      m_q  <= cs_s_q + cs_c_q;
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

endmodule : post_norm
