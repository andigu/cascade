// folded_layer.sv — an INT8 layer folded over F cycles on DSP58 cascades.
//
//   y[o] = requant(sum_k W[set][o][k] * x_o[k] + BIAS[set][o], RQ[set][o])
//
// OUT = F * P outputs. On valid_in the layer starts F phases, one per cycle.
// Phase f computes outputs f*P .. f*P+P-1 on P cascades of ceil(K/3) DSP58
// three-term dot products, then one requant DSP58 each. y collects the
// phases and updates once, with valid_out, after the last phase.
//
// Dense (DEPTHWISE=0): every output reads the same K inputs, x = x[k].
// Depthwise (DEPTHWISE=1): output o reads its own K inputs, x = x[o][k].
//
// x and set must hold for F cycles after valid_in, and valid_in must not
// repeat within F cycles. valid_out follows valid_in by folded_layer_lat(K, F)
// cycles (decoder_pkg). The requant rounds half up and saturates to INT8
// (to [0, 127] with RELU), as the integer datapath does (docs/integer_spec.md).

module folded_layer import decoder_pkg::*, decoder_params_pkg::*; #(
  parameter int K = 32,                 // inputs per output
  parameter int OUT = 64,               // outputs
  parameter int F = 8,                  // phases (cycles per vector)
  parameter int NSETS = 1,              // weight sets, chosen by `set`
  parameter bit DEPTHWISE = 1'b0,
  parameter bit RELU = 1'b1,
  parameter int SHIFT = WIDE_SHIFT,
  parameter int MULT_W = WIDE_RQ_W,
  parameter int ACCW = WIDE_ACC_W,
  parameter int TAG_W = 1,              // side data that travels with the vector
  parameter bit VALID_COPIES = 1'b0,    // per-cascade copies of the output enables
  // 1 (with VALID_COPIES): the phase counters of operand n load on
  // valid_in_c[n]. 0: they load on valid_in, and valid_in_c is unused.
  parameter bit VALID_IN_C = 1'b1,
  // 1: a register between each requant output and the collect and y bytes
  // (needs VALID_COPIES). valid_out then follows one cycle later.
  parameter bit Q_REG = 1'b0,
  parameter logic [NSETS*OUT*K*8-1:0] W = '0,     // [set][o][k] INT8
  parameter logic [NSETS*OUT*32-1:0]  BIAS = '0,  // [set][o] INT32
  parameter logic [NSETS*OUT*32-1:0]  RQ = '0     // [set][o] UINT32
)(
  input  logic                          clk,
  input  logic                          rst_n,
  input  logic                          valid_in,
  // Copies of valid_in, one per operand vector (VALID_COPIES): copy n drives
  // the phase counters f_c of operand n.
  input  logic [(DEPTHWISE ? OUT / F : 1)-1:0] valid_in_c,
  input  logic [$clog2(NSETS+1)-1:0]    set,
  input  logic [TAG_W-1:0]              tag_in,
  input  logic [(DEPTHWISE ? OUT : 1)*K*8-1:0] x,
  output logic [OUT*8-1:0]              y,
  output logic [TAG_W-1:0]              tag_out,
  output logic                          valid_out
);
  localparam int P = OUT / F;
  localparam int NG = (K + 2) / 3;                 // DSP58 per cascade
  localparam int GW = 3 * 8;
  localparam int NSEL = NSETS * F;
  localparam int SW = $clog2(NSEL + 1);
  localparam int FW = $clog2(F + 1);
  localparam int NX = DEPTHWISE ? P : 1;           // distinct operand vectors

  initial begin
    if (F < 2 || OUT % F != 0) $error("folded_layer: F must be at least 2 and divide OUT");
    if (Q_REG && !VALID_COPIES) $error("folded_layer: Q_REG needs VALID_COPIES");
    if (MULT_W > 26 || ACCW > 24) $error("folded_layer: requant exceeds one DSP58");
  end

  // Output o of weight select s (set s / F, phase s % F) and cascade p.
  function automatic int out_index(input int s, input int p);
    return (s / F)*OUT + (s % F)*P + p;
  endfunction

  // Constant tables, one entry per weight select, built at elaboration.
  function automatic logic [NSEL*GW-1:0] weight_rom(input int p, input int g);
    logic [NSEL*GW-1:0] rom = '0;
    for (int s = 0; s < NSEL; s++)
      for (int t = 0; t < 3; t++)
        if (3*g + t < K)
          rom[(s*3 + t)*8 +: 8] = W[(out_index(s, p)*K + 3*g + t)*8 +: 8];
    return rom;
  endfunction

  function automatic logic [NSEL*ACCW-1:0] bias_rom(input int p);
    logic [NSEL*ACCW-1:0] rom;
    for (int s = 0; s < NSEL; s++)
      rom[s*ACCW +: ACCW] = ACCW'($signed(BIAS[out_index(s, p)*32 +: 32]));
    return rom;
  endfunction

  function automatic logic [NSEL*MULT_W-1:0] rq_rom(input int p);
    logic [NSEL*MULT_W-1:0] rom;
    for (int s = 0; s < NSEL; s++)
      rom[s*MULT_W +: MULT_W] = MULT_W'(RQ[out_index(s, p)*32 +: 32]);
    return rom;
  endfunction

  // ---- phase sequencer: f counts the phases and rests at F ------------------------
  logic [FW-1:0] f;
  logic active;
  logic [SW-1:0] sel_base;
  logic [TAG_W-1:0] tag_q;
  assign active = f != FW'(F);

  always_ff @(posedge clk) begin
    if (!rst_n) f <= FW'(F);
    else if (valid_in) f <= '0;
    else if (active) f <= f + 1'b1;
    if (valid_in) begin
      sel_base <= SW'(set) * SW'(F);
      tag_q <= tag_in;
    end
  end

  // ---- per-phase operands, registered ---------------------------------------------
  logic [NX*NG*GW-1:0] xs_q;
  logic [SW-1:0] sel_q;
  logic last_q, v_q;
  logic [TAG_W-1:0] tag_phase_q;

  always_ff @(posedge clk) begin
    for (int n = 0; n < NX; n++)
      for (int k = 0; k < NG*3; k++)
        xs_q[(n*NG*3 + k)*8 +: 8] <= (k >= K) ? 8'd0
          : DEPTHWISE ? x[((int'(f)*P + n)*K + k)*8 +: 8] : x[k*8 +: 8];
    sel_q <= sel_base + SW'(f);
    last_q <= f == FW'(F - 1);
    tag_phase_q <= tag_q;
    if (!rst_n) v_q <= 1'b0; else v_q <= active;
  end

  // Operand selects travel with the cascade. sel_pipe[j] is sel_q delayed j+1.
  // With VALID_COPIES, each cascade has its own chain g_sel_copy.sel_pipe_p.
  logic [SW-1:0] sel_pipe [NG+2];
  always_ff @(posedge clk) begin
    sel_pipe[0] <= sel_q;
    for (int j = 1; j < NG+2; j++) sel_pipe[j] <= sel_pipe[j-1];
  end

  // ---- operand skew: one per distinct operand vector ------------------------------
  logic [NG*GW-1:0] dsp_a_q [NX];
  for (genvar n = 0; n < NX; n++) begin : g_operand
    logic [NG*GW-1:0] skewed, xs_n;
    if (VALID_COPIES) begin : g_phase_copy
      // Each tap group of each operand has its own phase counter f_c, equal
      // to f, and its operand register xo_q stays a flip-flop. The counters
      // of operand n load on valid_in_c[n] (VALID_IN_C) or valid_in.
      (* DONT_TOUCH = "TRUE" *) logic [FW-1:0] f_c [NG];
      (* shreg_extract = "no" *) logic [NG*GW-1:0] xo_q;
      always_ff @(posedge clk)
        for (int g = 0; g < NG; g++) begin
          if (!rst_n) f_c[g] <= FW'(F);
          else if (VALID_IN_C ? valid_in_c[n] : valid_in) f_c[g] <= '0;
          else if (f_c[g] != FW'(F)) f_c[g] <= f_c[g] + 1'b1;
          for (int t = 0; t < 3; t++)
            xo_q[(g*3 + t)*8 +: 8] <= (3*g + t >= K) ? 8'd0
              : DEPTHWISE ? x[((int'(f_c[g])*P + n)*K + 3*g + t)*8 +: 8] : x[(3*g + t)*8 +: 8];
        end
      assign xs_n = xo_q;
    end else begin : g_phase_shared
      assign xs_n = xs_q[n*NG*GW +: NG*GW];
    end
    systolic_skew #(.N_GROUPS(NG), .GROUP_W(GW)) u_skew (
      .clk(clk), .ce(1'b1), .din(xs_n), .dout(skewed));
    always_ff @(posedge clk) dsp_a_q[n] <= skewed;
  end

`ifndef SYNTHESIS
  always @(posedge clk)
    if (VALID_COPIES && rst_n && valid_in_c !== {NX{valid_in}})
      $error("folded_layer: valid_in_c does not match valid_in");
`endif

  // ---- P cascades ------------------------------------------------------------------
  logic v_rq;
  logic [P*8-1:0] q;
  logic q_v;
  logic [P-1:0] vo_p;                   // requant valid of each cascade

  for (genvar p = 0; p < P; p++) begin : g_dot
    localparam int N = DEPTHWISE ? p : 0;
    localparam logic [NSEL*ACCW-1:0] BIAS_ROM = bias_rom(p);
    localparam logic [NSEL*MULT_W-1:0] RQ_ROM = rq_rom(p);

    logic signed [57:0] pc [NG+1];
    assign pc[0] = '0;

    logic [SW-1:0] sp [NG+2];             // this cascade's select chain
    if (VALID_COPIES) begin : g_sel_copy
      (* DONT_TOUCH = "TRUE" *) logic [SW-1:0] sel_pipe_p [NG+2];
      always_ff @(posedge clk) begin
        sel_pipe_p[0] <= sel_q;
        for (int j = 1; j < NG+2; j++) sel_pipe_p[j] <= sel_pipe_p[j-1];
      end
      assign sp = sel_pipe_p;
    end else begin : g_sel_shared
      assign sp = sel_pipe;
    end

    for (genvar g = 0; g < NG; g++) begin : casc
      localparam logic [NSEL*GW-1:0] W_ROM = weight_rom(p, g);
      dsp58_dot3 #(.USE_PCIN(g != 0), .USE_PCOUT(g != NG-1)) u_dsp (
        .clk(clk), .ce(1'b1), .a(dsp_a_q[N][g*GW +: GW]),
        .b(W_ROM[sp[g]*GW +: GW]), .pcin(pc[g]), .pcout(pc[g+1]));
    end

    // Bias and requant constant of this output, for the phase leaving the
    // cascade. The table reads and the cascade output each get a register
    // before the bias add.
    logic signed [ACCW-1:0] bias_pre, bias_d, acc_raw, acc_rq;
    logic [MULT_W-1:0] rq_pre, rq_d, mult_rq;
    always_ff @(posedge clk) begin
      bias_pre <= BIAS_ROM[sp[NG+1]*ACCW +: ACCW];
      rq_pre <= RQ_ROM[sp[NG+1]*MULT_W +: MULT_W];
      acc_raw <= pc[NG][ACCW-1:0];
      bias_d <= bias_pre;
      rq_d <= rq_pre;
      acc_rq <= acc_raw + bias_d;
      mult_rq <= rq_d;
    end

    logic vo;
    requant #(.ACCW(ACCW), .OUT_W(8), .RELU(RELU), .SHIFT(SHIFT), .MULT_W(MULT_W)) u_rq (
      .clk(clk), .rst_n(rst_n), .valid_in(v_rq),
      .acc(acc_rq), .mult(mult_rq),
      .q(q[p*8 +: 8]), .valid_out(vo));
    assign vo_p[p] = vo;
    if (p == 0) begin : g_v
      assign q_v = vo;
    end
  end

  // valid through the cascade to acc_rq; last phase and tag through the requant
  localparam int SIDE_LAT = NG + 5;      // to acc_rq
  logic [SIDE_LAT-1:0] v_sr;
  always_ff @(posedge clk)
    if (!rst_n) v_sr <= '0; else v_sr <= {v_sr, v_q};
  assign v_rq = v_sr[SIDE_LAT-1];

  logic [TAG_W:0] side_q;
  delay_line #(.WIDTH(TAG_W+1), .DELAY(SIDE_LAT + REQUANT_LAT + 1)) u_side
    (.clk(clk), .din({last_q, tag_phase_q}), .dout(side_q));

  // ---- collect the phases ----------------------------------------------------------
  // With Q_REG, q_c, q_v_c and side_c are q, q_v and side_q one cycle
  // later.
  logic [P*8-1:0] q_c;
  logic q_v_c;
  logic [TAG_W:0] side_c;
  if (Q_REG) begin : g_q_reg
    (* shreg_extract = "no" *) logic [P*8-1:0] q_d;
    logic q_v_d;
    logic [TAG_W:0] side_d;
    always_ff @(posedge clk) begin
      q_d <= q;
      side_d <= side_q;
      if (!rst_n) q_v_d <= 1'b0; else q_v_d <= q_v;
    end
    assign q_c = q_d;
    assign q_v_c = q_v_d;
    assign side_c = side_d;
  end else begin : g_q_direct
    assign q_c = q;
    assign q_v_c = q_v;
    assign side_c = side_q;
  end

  logic [OUT*8-1:0] collect;
  logic [OUT*8-1:0] shifted;
  assign shifted = {q_c, collect[OUT*8-1 : P*8]};

  always_ff @(posedge clk) begin
    if (q_v_c && side_c[TAG_W]) tag_out <= side_c[TAG_W-1:0];
    if (!rst_n) valid_out <= 1'b0;
    else valid_out <= q_v_c && side_c[TAG_W];
  end

  if (!VALID_COPIES) begin : g_one_enable
    always_ff @(posedge clk) begin
      if (q_v) collect <= shifted;
      if (q_v && side_q[TAG_W]) y <= shifted;
    end
  end else begin : g_enable_copies
    // Every output byte o = j*P + p has its own registered enables en_c[o]
    // (collect) and en_y[o] (y). Per cascade p, v_pre[p] and last_pre[p]
    // lead vo_p[p] and the last-phase flag by one cycle (requant with
    // PIPE_MULT holds the valid 4 cycles), so en_c[o] equals vo_p[p] and
    // en_y[o] equals vo_p[p] && last.
    // With Q_REG every enable comes one cycle later (RQ_E).
    localparam int RQ_V = 4;              // requant valid_in to valid_out
    localparam int RQ_E = RQ_V + Q_REG;
    (* DONT_TOUCH = "TRUE" *) logic [RQ_E-2:0] v_pre_sr [P];
    logic [P-1:0] last_pre;
    (* DONT_TOUCH = "TRUE" *) logic [OUT-1:0] en_c, en_y;
    for (genvar p = 0; p < P; p++) begin : g_last
      delay_line #(.WIDTH(1), .DELAY(SIDE_LAT + RQ_E - 1)) u_last
        (.clk(clk), .din(last_q), .dout(last_pre[p]));
    end
    always_ff @(posedge clk)
      for (int p = 0; p < P; p++)
        if (!rst_n) v_pre_sr[p] <= '0;
        else v_pre_sr[p] <= (RQ_E - 1)'({v_pre_sr[p], v_rq});
    always_ff @(posedge clk)
      for (int j = 0; j < F; j++)
        for (int p = 0; p < P; p++)
          if (!rst_n) begin
            en_c[j*P + p] <= 1'b0;
            en_y[j*P + p] <= 1'b0;
          end else begin
            en_c[j*P + p] <= v_pre_sr[p][RQ_E-2];
            en_y[j*P + p] <= v_pre_sr[p][RQ_E-2] && last_pre[p];
          end
    always_ff @(posedge clk)
      for (int o = 0; o < OUT; o++) begin
        if (en_c[o]) collect[o*8 +: 8] <= shifted[o*8 +: 8];
        if (en_y[o]) y[o*8 +: 8] <= shifted[o*8 +: 8];
      end
`ifndef SYNTHESIS
    // g_q_reg exists only with Q_REG, so each branch names only what exists.
    if (Q_REG) begin : g_chk_q
      always @(posedge clk)
        if (rst_n && en_c[0] !== g_q_reg.q_v_d)
          $error("folded_layer: en_c does not match the requant valid");
    end else begin : g_chk_v
      always @(posedge clk)
        if (rst_n && en_c[0] !== vo_p[0])
          $error("folded_layer: en_c does not match the requant valid");
    end
`endif
  end

`ifndef SYNTHESIS
  // The testbenches size their drains with folded_layer_lat.
  logic valid_expected;
  delay_line #(.WIDTH(1), .DELAY(folded_layer_lat(K, F) + Q_REG)) u_lat_check
    (.clk(clk), .din(valid_in), .dout(valid_expected));
  always @(posedge clk)
    if (rst_n && valid_expected !== valid_out)
      $error("folded_layer: valid_out does not follow valid_in by folded_layer_lat");
`endif

endmodule : folded_layer
