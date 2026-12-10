// bb_tail.sv — FP32 tail of the 12 basis logicals: Linear+leaky ReLU, one GRU
// step, and the readout, as the BB tail of the NumPy oracle
// (cascade.model.quant.reference).
//
//   x0 = fp32(sum)                                  (exact)
//   m  = leaky(W_p' x0 + b_p)                       (M rows of C; fp32_leaky)
//   a  = W_ih m + b_ih                              (3H rows of M)
//   c  = W_hh h + b_hh                              (3H rows of H)
//   r  = SIG(a_r + c_r),  z = SIG(a_z + c_z)
//   n  = TANH(a_n + r * c_n)
//   h' = n + z * (h - n)
//   logit = w_o . h' + b_o
//
// W_p' is the pre-GRU weight with the dequant scale folded in:
// W_p'[r][c] = ftz(fl(scale * W_p[r][c])). cascade/fpga/gen/bb.py computes it.
//
// Every dot product is an fp32_dot_chain: the bias, then one DSPFP32
// multiply-add per term in column order. A logical enters every CPL cycles
// at most (bb_pool spaces them); the 12 logicals share the engines. Each
// stage issues its rows over CPL cycles:
//
//   P: E_P = ceil(M / CPL) engines; engine e takes row kp * E_P + e on cycle kp.
//   I: 3 G engines, G = ceil(H / CPL); engine (g, l) takes row g H + ki G + l.
//   R: 3 G engines on h, in the same unit order, timed so that c and a of
//      one unit group leave on the same cycle.
//
// A chain is systolic: cell i of an engine takes its weight chain_skew(i)
// cycles after cell 0 (decoder_pkg). Each cell has its own weight register; a
// delayed copy of the row counter addresses it. fp32_chain_vec loads the
// vector operand (x0, m, h) into the B registers of each cell on its cycle.
//
// Units ki G .. ki G + G - 1 then run through G lanes of the gate pipeline
// (GATE_LAT cycles). The state h of each logical sits in a register file.
// The readout chain takes h' straight from the gates: unit j leaves lane
// j mod G on cycle T_W + j / G, and cell j of the readout loads it on cycle
// T_W + j, through a delay of j - j / G cycles.
// The recurrence of logical k closes before its next input as long as
// inputs of one logical are at least L_H + CPL + A_REG + GATE_LAT + 2 cycles
// apart.
// They are PERIOD cycles apart (the frame spacing), and an elaboration check
// holds the bound.
//
// Every latency is fixed, so each stage starts at a fixed offset from the
// input: the offsets below.

module bb_tail import decoder_pkg::*, decoder_params_pkg::*, bb_pkg::*, fp32_pkg::*; #(
  parameter int SUM_W = 16,
  parameter int CPL = 12,
  parameter int PERIOD = 144
)(
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    in_valid,
  input  logic                    in_first,
  input  logic [3:0]              in_logical,
  input  logic [PARAM_CHANNELS*SUM_W-1:0] in_sum,
  output logic                    out_valid,
  output logic                    out_first,
  output logic [3:0]              out_logical,
  output logic [31:0]             out_logit,
  output logic                    out_decision
);
  localparam int C = PARAM_CHANNELS;
  localparam int M = PARAM_GRU_INPUT;
  localparam int H = PARAM_GRU_HIDDEN;
  localparam int K = BB_LOGICALS;
  localparam int ML = FP_LAT;
  localparam int E_P = (M + CPL - 1) / CPL;
  localparam int G = (H + CPL - 1) / CPL;
  localparam int L_C = chain_lat(C);
  localparam int L_M = chain_lat(M);
  localparam int L_H = chain_lat(H);
  localparam int LUT_OUT_REGS = 2;
  localparam int LUT_LAT = ML + 2 + LUT_OUT_REGS;    // fp32_lut
  localparam int GATE_LAT = ML + LUT_LAT + ML + LUT_LAT + ML + ML;

  // Offsets from in_valid.
  localparam int T_X = 4;                            // x0 valid (held; sum_q, mag_q, fx)
  localparam int T_M = T_X + CPL + L_C + 2;          // m complete (+2: m_q, m_q2)
  localparam int T_R = T_M + L_M - L_H;              // first R issue
  localparam int T_A = T_M + L_M;                    // a, c of group 0
  // a and c pass A_REG registers between their DSPFP32 chains and the gates.
  localparam int A_REG = 2;
  localparam int T_W = T_A + A_REG + GATE_LAT;       // h' of unit 0; readout issue
  localparam int T_HV = T_W + CPL;                   // h' complete (hv, the h probe)
  localparam int T_END = T_W + L_H;                  // logit

  initial begin
    if (T_R < 3 || T_X < 3 || T_M < 3) $error("bb_tail: an issue counter would start before the input");
    if (G < 2) $error("bb_tail: one gate lane (CPL >= the hidden size) is not supported");
    if (L_H + CPL + A_REG + GATE_LAT + 2 > PERIOD) $error("bb_tail: the recurrence does not close within a frame period");
    if (chain_skew(H - 1) != H - 1)
      $error("bb_tail: the readout chain needs H <= CHAIN_SEG");
    if (T_HV > T_END) $error("bb_tail: the h probe comes after the logit");
  end

  // Input valid, first, and logical, delayed to each offset.
  localparam int IW = 6;
  // No shift-register extraction on this chain.
  (* SHREG_EXTRACT = "NO" *) logic [IW-1:0] ctl [T_END+1];
  assign ctl[0] = {in_logical, in_first, in_valid && rst_n};
  for (genvar t = 1; t <= T_END; t++) begin : g_ctl
    always_ff @(posedge clk)
      if (!rst_n) ctl[t] <= '0; else ctl[t] <= ctl[t-1];
  end

  // An issue window: CPL cycles from a start pulse.
  function automatic int clog2p(input int v); return v <= 1 ? 1 : $clog2(v); endfunction
  localparam int CW = clog2p(CPL);

  // ---- x0 = fp32(sum) ----------------------------------------------------------
  // sum_q registers the sum at the tail. The conversion takes two cycles:
  // the sign and magnitude (mag_q), then the normalization. The conversion
  // is exact (|sum| < 2^24).
  (* SHREG_EXTRACT = "NO" *) logic [C*SUM_W-1:0] sum_q;
  logic [SUM_W:0] mag_q [C];
  logic sgn_q [C];
  logic [C*32-1:0] fx, x0;
  always_ff @(posedge clk) begin
    sum_q <= in_sum;
    for (int c = 0; c < C; c++) begin
      logic signed [SUM_W:0] v;
      v = (SUM_W+1)'($signed(sum_q[c*SUM_W +: SUM_W]));
      sgn_q[c] <= v[SUM_W];
      mag_q[c] <= v[SUM_W] ? -v : v;
    end
    for (int c = 0; c < C; c++) begin
      logic [31:0] f;
      f = fp32_from_int(32'(mag_q[c]));
      fx[c*32 +: 32] <= {sgn_q[c], f[30:0]};
    end
  end
  // x0 is held in a register from its valid cycle T_X, for the P stage.
  always_ff @(posedge clk)
    if (ctl[T_X-1][0]) x0 <= fx;

  // ---- P: m = leaky(W_p x0 + b_p) --------------------------------------------------
  logic [CW-1:0] kp;
  logic p_on;
  always_ff @(posedge clk)
    if (!rst_n) begin p_on <= 1'b0; kp <= '0; end
    else if (ctl[T_X-2][0]) begin p_on <= 1'b1; kp <= '0; end
    else if (p_on) begin
      if (kp == CW'(CPL - 1)) p_on <= 1'b0;
      kp <= kp + 1'b1;
    end

  logic [31:0] m_res [E_P];
  logic m_rv [E_P];
  // The counters run one cycle ahead: each cell registers its weight (from a
  // case ROM of the generated package) and samples it on the next cycle.
  // kp_d[d] is kp delayed by d cycles, for the cells of skew d.
  logic pv;
  always_ff @(posedge clk)
    if (!rst_n) pv <= 1'b0; else pv <= p_on;
  localparam int D_C = chain_skew(C - 1);
  (* SHREG_EXTRACT = "NO" *) logic [CW-1:0] kp_q [1:D_C];
  logic [CW-1:0] kp_d [D_C+1];
  assign kp_d[0] = kp;
  for (genvar d = 1; d <= D_C; d++) begin : g_kpd
    always_ff @(posedge clk) kp_q[d] <= kp_d[d-1];
    assign kp_d[d] = kp_q[d];
  end
  logic [C*32-1:0] x0_src;
  logic [C-1:0] x0_ce;
  fp32_chain_vec #(.N(C), .CPL(CPL)) u_x0v (.clk(clk), .rst_n(rst_n), .ld(ctl[T_X][0]),
    .v(x0), .src(x0_src), .ce(x0_ce));
  for (genvar e = 0; e < E_P; e++) begin : g_p
    logic [C*32-1:0] w;
    for (genvar i = 0; i < C; i++) begin : g_w
      (* DONT_TOUCH = "TRUE" *) logic [31:0] w_q;
      always_ff @(posedge clk) begin
        int r;
        logic [C*32-1:0] row;
        r = int'(kp_d[chain_skew(i)]) * E_P + e;
        row = r < M ? bb_pre_gru_row(r) : '0;
        w_q <= row[i*32 +: 32];
      end
      assign w[i*32 +: 32] = w_q;
    end
    (* DONT_TOUCH = "TRUE" *) logic [31:0] b_q;
    always_ff @(posedge clk)
      b_q <= (int'(kp) * E_P + e < M) ? bb_pre_gru_bias(int'(kp) * E_P + e) : '0;
    fp32_dot_chain #(.N(C)) u_dot (.clk(clk), .rst_n(rst_n), .valid_in(pv),
      .a(w), .b(x0_src), .b_ce(x0_ce), .bias(b_q), .result(m_res[e]), .valid_out(m_rv[e]));
  end

  // Each row result goes through two registers (m_q, m_q2) before the m_col
  // registers; m_q drives one load.
  (* SHREG_EXTRACT = "NO" *) logic [31:0] m_q [E_P];
  (* SHREG_EXTRACT = "NO" *) logic [31:0] m_q2 [E_P];
  logic m_qv0, m_qv;
  always_ff @(posedge clk) begin
    for (int e = 0; e < E_P; e++) begin
      m_q[e] <= m_res[e];
      m_q2[e] <= m_q[e];
    end
    if (!rst_n) begin m_qv0 <= 1'b0; m_qv <= 1'b0; end
    else begin m_qv0 <= m_rv[0]; m_qv <= m_qv0; end
  end

  // Collect the rows; on the last group, the activation of the whole vector goes to m.
  // m loads on cycle T_M - 1. Its load enable m_ld comes straight from the
  // control chain and has one copy per 64 loads.
  logic [31:0] m_col [CPL*E_P];
  logic [M*32-1:0] m;
  logic [CW-1:0] km;
  (* MAX_FANOUT = 64 *) logic m_ld;
  always_ff @(posedge clk) begin
    m_ld <= ctl[T_M-2][0];
    if (!rst_n) km <= '0;
    else if (m_qv) km <= (km == CW'(CPL - 1)) ? '0 : km + 1'b1;
    if (m_qv)
      for (int e = 0; e < E_P; e++) m_col[km * E_P + e] <= m_q2[e];
    if (m_ld)
      for (int r = 0; r < M; r++) begin
        logic [31:0] v;
        v = (r >= (CPL - 1) * E_P) ? m_q2[r - (CPL - 1) * E_P] : m_col[r];
        m[r*32 +: 32] <= fp32_leaky(v);
      end
  end

  // ---- I and R: a = W_ih m + b_ih, c = W_hh h + b_hh ---------------------------------
  logic [CW-1:0] ki, kr;
  logic i_on, r_on;
  always_ff @(posedge clk)
    if (!rst_n) begin i_on <= 1'b0; ki <= '0; r_on <= 1'b0; kr <= '0; end
    else begin
      if (ctl[T_M-2][0]) begin i_on <= 1'b1; ki <= '0; end
      else if (i_on) begin
        if (ki == CW'(CPL - 1)) i_on <= 1'b0;
        ki <= ki + 1'b1;
      end
      if (ctl[T_R-2][0]) begin r_on <= 1'b1; kr <= '0; end
      else if (r_on) begin
        if (kr == CW'(CPL - 1)) r_on <= 1'b0;
        kr <= kr + 1'b1;
      end
    end

  // State: h of each logical. hp is h of the logical in the R stage.
  logic [31:0] state [K][H];
  logic [H*32-1:0] hp;
  always_ff @(posedge clk)
    if (ctl[T_R-1][0])
      for (int j = 0; j < H; j++)
        hp[j*32 +: 32] <= ctl[T_R-1][1] ? 32'h0 : state[ctl[T_R-1][5:2]][j];

  logic iv, rv;
  logic [CW-1:0] kr_q;
  always_ff @(posedge clk) begin
    kr_q <= kr;
    if (!rst_n) begin iv <= 1'b0; rv <= 1'b0; end
    else begin iv <= i_on; rv <= r_on; end
  end

  // Delayed row counters of the I and R cells, as kp_d.
  localparam int D_M = chain_skew(M - 1);
  localparam int D_H = chain_skew(H - 1);
  (* SHREG_EXTRACT = "NO" *) logic [CW-1:0] ki_q [1:D_M];
  (* SHREG_EXTRACT = "NO" *) logic [CW-1:0] kr_dq [1:D_H];
  logic [CW-1:0] ki_d [D_M+1], kr_d [D_H+1];
  assign ki_d[0] = ki;
  assign kr_d[0] = kr;
  for (genvar d = 1; d <= D_M; d++) begin : g_kid
    always_ff @(posedge clk) ki_q[d] <= ki_d[d-1];
    assign ki_d[d] = ki_q[d];
  end
  for (genvar d = 1; d <= D_H; d++) begin : g_krd
    always_ff @(posedge clk) kr_dq[d] <= kr_d[d-1];
    assign kr_d[d] = kr_dq[d];
  end
  logic [M*32-1:0] m_src;
  logic [M-1:0] m_ce;
  logic [H*32-1:0] hp_src;
  logic [H-1:0] hp_ce;
  fp32_chain_vec #(.N(M), .CPL(CPL)) u_mv (.clk(clk), .rst_n(rst_n), .ld(ctl[T_M][0]),
    .v(m), .src(m_src), .ce(m_ce));
  fp32_chain_vec #(.N(H), .CPL(CPL)) u_hv (.clk(clk), .rst_n(rst_n), .ld(ctl[T_R][0]),
    .v(hp), .src(hp_src), .ce(hp_ce));

  logic [31:0] a_res [3][G], c_res [3][G];
  logic a_rv, c_rv;
  for (genvar g = 0; g < 3; g++) begin : g_gate
    for (genvar l = 0; l < G; l++) begin : g_lane
      logic [M*32-1:0] iw;
      logic [H*32-1:0] rw;
      for (genvar i = 0; i < M; i++) begin : g_iw
        (* DONT_TOUCH = "TRUE" *) logic [31:0] w_q;
        always_ff @(posedge clk) begin
          int j;
          logic [M*32-1:0] row;
          j = int'(ki_d[chain_skew(i)]) * G + l;
          row = j < H ? bb_gru_wih_row(g*H + j) : '0;
          w_q <= row[i*32 +: 32];
        end
        assign iw[i*32 +: 32] = w_q;
      end
      for (genvar i = 0; i < H; i++) begin : g_rw
        (* DONT_TOUCH = "TRUE" *) logic [31:0] w_q;
        always_ff @(posedge clk) begin
          int j;
          logic [H*32-1:0] row;
          j = int'(kr_d[chain_skew(i)]) * G + l;
          row = j < H ? bb_gru_whh_row(g*H + j) : '0;
          w_q <= row[i*32 +: 32];
        end
        assign rw[i*32 +: 32] = w_q;
      end
      (* DONT_TOUCH = "TRUE" *) logic [31:0] ib_q;
      (* DONT_TOUCH = "TRUE" *) logic [31:0] rb_q;
      always_ff @(posedge clk) begin
        ib_q <= (int'(ki) * G + l < H) ? bb_gru_bih_row(g*H + int'(ki) * G + l) : '0;
        rb_q <= (int'(kr) * G + l < H) ? bb_gru_bhh_row(g*H + int'(kr) * G + l) : '0;
      end
      logic va, vc;
      fp32_dot_chain #(.N(M)) u_i (.clk(clk), .rst_n(rst_n), .valid_in(iv),
        .a(iw), .b(m_src), .b_ce(m_ce), .bias(ib_q), .result(a_res[g][l]), .valid_out(va));
      fp32_dot_chain #(.N(H)) u_r (.clk(clk), .rst_n(rst_n), .valid_in(rv),
        .a(rw), .b(hp_src), .b_ce(hp_ce), .bias(rb_q), .result(c_res[g][l]), .valid_out(vc));
      if (g == 0 && l == 0) begin : g_v
        assign a_rv = va;
        assign c_rv = vc;
      end
    end
  end

  // h of each lane's unit, taken at the R issue and delayed to the gates.
  logic [G*32-1:0] h_issue, h_gate;
  always_comb
    for (int l = 0; l < G; l++) begin
      int j;
      j = int'(kr_q) * G + l;
      h_issue[l*32 +: 32] = j < H ? hp[(j % H)*32 +: 32] : 32'h0;
    end
  delay_line #(.WIDTH(G*32), .DELAY(L_H + A_REG)) u_hd (.clk(clk), .din(h_issue), .dout(h_gate));

  // a and c leave their chains through A_REG registers each (a_g, c_g). The
  // first register drives one load.
  logic [31:0] a_g [3][G], c_g [3][G];
  (* SHREG_EXTRACT = "NO" *) logic [31:0] a_q [A_REG][3][G];
  (* SHREG_EXTRACT = "NO" *) logic [31:0] c_q [A_REG][3][G];
  always_ff @(posedge clk)
    for (int g = 0; g < 3; g++)
      for (int l = 0; l < G; l++) begin
        a_q[0][g][l] <= a_res[g][l];
        c_q[0][g][l] <= c_res[g][l];
        for (int k = 1; k < A_REG; k++) begin
          a_q[k][g][l] <= a_q[k-1][g][l];
          c_q[k][g][l] <= c_q[k-1][g][l];
        end
      end
  assign a_g = a_q[A_REG-1];
  assign c_g = c_q[A_REG-1];

`ifndef SYNTHESIS
  always_ff @(posedge clk)
    if (rst_n && a_rv !== c_rv) $error("bb_tail: a and c are not aligned");
`endif

  // ---- gates: G lanes ------------------------------------------------------------------
  logic [G*32-1:0] hnew;
  // Each lane is a gru_gate_lane with the fused multiply-adds (FUSE) and two
  // table output registers.
  for (genvar l = 0; l < G; l++) begin : g_elem
    gru_gate_lane #(.FUSE(1'b1), .LUT_OUT_REGS(LUT_OUT_REGS)) u_lane (
      .clk(clk), .rst_n(rst_n), .valid_in(1'b1),
      .a_r(a_g[0][l]), .a_z(a_g[1][l]), .a_n(a_g[2][l]),
      .c_r(c_g[0][l]), .c_z(c_g[1][l]), .c_n(c_g[2][l]),
      .h_old(h_gate[l*32 +: 32]), .h_new(hnew[l*32 +: 32]), .e1_valid());
  end

  // Write h' into the state as it leaves the gates.
  logic [CW-1:0] kw;
  logic w_on;
  logic [3:0] w_logical;
  always_ff @(posedge clk)
    if (!rst_n) begin w_on <= 1'b0; kw <= '0; end
    else if (ctl[T_W - 1][0]) begin w_on <= 1'b1; kw <= '0; end
    else if (w_on) begin
      if (kw == CW'(CPL - 1)) w_on <= 1'b0;
      kw <= kw + 1'b1;
    end
  always_ff @(posedge clk)
    if (ctl[T_W - 1][0]) w_logical <= ctl[T_W - 1][5:2];

  always_ff @(posedge clk)
    if (w_on)
      for (int l = 0; l < G; l++) begin
        int j;
        j = int'(kw) * G + l;
        if (j < H) state[w_logical][j] <= hnew[l*32 +: 32];
      end

`ifndef SYNTHESIS
  // hv collects h' for the h probe of the co-simulation (tb_bb_cosim).
  logic [H*32-1:0] hv;
  always_ff @(posedge clk)
    if (w_on)
      for (int l = 0; l < G; l++)
        if (int'(kw) * G + l < H) hv[(int'(kw) * G + l)*32 +: 32] <= hnew[l*32 +: 32];
`endif

  // ---- readout ----------------------------------------------------------------------------
  // Cell j loads h'_j on cycle T_W + j. It leaves lane j mod G of the gates
  // on cycle T_W + j / G and waits j - j / G cycles.
  localparam logic [H*32-1:0] W_O = BB_READOUT_ROW;
  logic [H-1:0] o_ce;
  logic [H*32-1:0] o_b;
  for (genvar j = 0; j < H; j++) begin : g_oce
    assign o_ce[j] = ctl[T_W + j][0];
    if (j == j / G) begin : g_now
      assign o_b[j*32 +: 32] = hnew[(j % G)*32 +: 32];
    end else begin : g_wait
      delay_line #(.WIDTH(32), .DELAY(j - j / G)) u_ob (.clk(clk),
        .din(hnew[(j % G)*32 +: 32]), .dout(o_b[j*32 +: 32]));
    end
  end
  logic [31:0] logit;
  logic lv;
  fp32_dot_chain #(.N(H)) u_o (.clk(clk), .rst_n(rst_n), .valid_in(ctl[T_W][0]),
    .a(W_O), .b(o_b), .b_ce(o_ce), .bias(decoder_readout_bias()), .result(logit),
    .valid_out(lv));

  assign out_valid = ctl[T_END][0];
  assign out_first = ctl[T_END][1];
  assign out_logical = ctl[T_END][5:2];
  assign out_logit = logit;
  assign out_decision = fp32_gt0(logit);

`ifndef SYNTHESIS
  always_ff @(posedge clk)
    if (rst_n && lv !== out_valid) $error("bb_tail: readout valid is not aligned");
`endif

endmodule : bb_tail
