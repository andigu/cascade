// gru_cell.sv — FP32 tail per round: Linear + leaky ReLU, then one GRU step.
//
//   m  = leaky(W_p x + b_p)       leaky: fp32_leaky, slope 1/8
//   r  = SIG(a_r + c_r)          a_g = W_ih[g] m + b_ih[g]
//   z  = SIG(a_z + c_z)          c_g = W_hh[g] h + b_hh[g]
//   n  = TANH(a_n + r * c_n)
//   h' = n + z * (h - n)
//
// Gate rows follow torch.nn.GRU: r, z, n. Every product and sum is one DSPFP32
// operation (round to nearest even, flush to zero), and every dot product is
// an fp32_dot_tree tree with the bias added last, as in the NumPy oracle
// (cascade.model.quant.reference).
//
// x and m have IN words; h has HID words. Phase P issues the IN rows of W_p
// on one pipelined engine, one row per cycle. Phase H then issues lane
// j = 0..HID-1, one per cycle, on six engines: the r, z, n rows of W_ih (on
// m) and of W_hh (on h). Lane j's six results arrive together and flow
// through one elementwise pipeline. The state h commits after the last lane.
// A round must arrive no sooner than the P and H phases take
// (cascade/fpga/gen/tail.py tail_unfolded_round_cycles). clear resets h to +0
// before the step of that round (the first round of a shot).
//
// FOLD_GATES = 1 uses fewer DSPFP32s and more cycles: phase P runs on the
// W_ih engine, and phase H issues the r, z, n rows of a lane on consecutive
// cycles to one W_ih and one W_hh engine (3*HID cycles). Every dot product
// keeps its engine and its operands, so the results are bit-identical. A round
// must arrive no sooner than the unfolded minimum plus 2*HID - 2 cycles, and its
// phase P must follow the last phase H issue of the round before it
// (cascade/fpga/gen/tail.py tail_folded_round_cycles).
//
// P_ENGINES > 1 shortens phase P: engine e issues rows e, e + P_ENGINES, ...,
// so phase P takes ceil(IN / P_ENGINES) cycles. Each row keeps its own
// dot-product tree and sum order, so m is bit-identical. Engine 0 is u_pre;
// with FOLD_GATES it also runs the W_ih rows of phase H.
//
// H_LANES = K > 0 shortens the recurrence (g_split). The W_ih engines issue
// lane j = 0..HID-1 one per cycle as soon as m is ready, as above, but their
// results wait for the W_hh engines. W_ih m does not depend on h, so only
// the W_hh engines and the elementwise pipeline are on the recurrence. Those
// have K copies: issue i takes lanes iK .. iK + K - 1, so the W_hh engines
// issue HID / K times per round. Each lane writes its new word into the state
// as it leaves the elementwise pipeline, and the clear of a round zeroes the
// state one cycle before its first W_hh issue (a clear and a write in the same
// cycle: the clear wins). The clear travels from valid_in with the round, so
// rounds may overlap phase P. A round must arrive no sooner than
// max(HID / K + HH_LATENCY + HH_REG + 38, HID + 2, ceil(IN / P_ENGINES) + 2)
// cycles (38: the 6 multiply-adds and 2 tables of the elementwise pipeline).
// Every DSPFP32 operation keeps its operands and order, so h is bit-identical.
//
// HH_REG (CTRL_COPIES with H_LANES > 0) puts one register stage between the
// state and the W_hh engines. Each W_hh engine has its own DONT_TOUCH copy
// of the state (hh_q), and each copy bit drives one DSPFP32 input. The copy
// samples the state in the issue cycle, so the engines read the same state.
// The weights, bias and valid of each engine take one more cycle too, and the
// W_hh results arrive one cycle later. A W_hh dot product then takes
// HH_LATENCY + 1 cycles (HH_EFF) everywhere after the issue.
//
// IH_FOLD = 1 (with H_LANES > 0) runs the 3*HID W_ih rows on one engine, not
// three: issue 3j + g takes gate g of lane j, so the issues of a round take
// 3*HID cycles. The results go to the W_ih buffer (also at K = 1). The W_hh
// issues wait 2*HID cycles more, until the last lane is in the buffer. The
// recurrence is unchanged, but the latency grows by 2*HID cycles. A round must
// arrive no sooner than 3*HID + 2 cycles. Each row keeps its tree and sum
// order, so a_g and h are bit-identical.
//
// IH_ON_P = 1 (with H_LANES > 0 and P_ENGINES = 3) runs the W_ih rows on the
// phase P engines: engine g issues gate g of lane j in issue j, so the 3 W_ih
// engines go. The W_ih issues of a round must miss the phase P issues of the
// next round, which start ROUND_CYCLES later. When the W_ih issues end before
// them, they start as above. Otherwise they wait IH_WAIT cycles, to just
// after the next round's phase P, and read a copy of m (mi_q) taken then.
// Rounds must then arrive exactly ROUND_CYCLES apart, or at least
// 2 ROUND_CYCLES apart, and ROUND_CYCLES >= ceil(IN / 3) + HID. The W_hh
// issues and the clear wait the same IH_WAIT cycles. Each row keeps its
// engine's tree and sum order, so a_g and h are bit-identical.
//
// OPND_REG = 1 registers the operands of each phase P engine (u_pre and
// u_pre_e) after the operand mux: a, b, the bias and the valid. Each engine
// has its own DONT_TOUCH operand registers, so each register bit drives one
// DSPFP32 input. With IH_ON_P, engines 1 and 2 also take their own copy of
// the operand selects (h_v_sel drives only the mux of u_pre). The phase P
// results and the W_ih results of IH_ON_P then arrive one cycle later; m,
// m_done, T_IH, the W_ih to W_hh offset (IH_HH) and the clear follow. The
// operands and their order stay the same, so m and h are bit-identical, and
// the minimum round stays the same. OPND_REG needs unfolded gates.
//
// Every DSPFP32 operation takes FP_LAT cycles (fp32_pkg), the latency of the
// pinned fp_macc_ip.
//
// Two options shorten the recurrence; each is off by default.
// - ELEM_FUSE = 1 computes s_n = r * c_n + a_n and h' = z * d + n on one
//   DSPFP32 each, not two. The DSPFP32 rounds the product before the add,
//   and the unfused pair adds an exact -0 to the product, so both forms give
//   the same results. The elementwise pipeline drops from
//   6 MACC + 2 LUT to 4 MACC + 2 LUT cycles (gru_gate_lane FUSE).
// - LUT_FAST = 1 finds the table index in fabric (fp32_lut FAST): 4 cycles
//   per table instead of MACC + 3, and no DSPFP32.
// H_LANES may equal HID: one W_hh issue per round, with constant rows.

module gru_cell import decoder_pkg::*, decoder_params_pkg::*, fp32_pkg::*; #(
  parameter int IN = H,
  parameter int HID = PARAM_GRU_HIDDEN,
  parameter bit FOLD_GATES = 1'b0,
  parameter int P_ENGINES = 1,              // phase P engines
  parameter bit CTRL_COPIES = 1'b0,         // per-bank control copies (one more cycle)
  parameter int H_LANES = 0,                // 0: the schedule above; K > 0: g_split
  parameter bit IH_ON_P = 1'b0,             // W_ih rows on the phase P engines
  parameter int ROUND_CYCLES = 0,           // IH_ON_P: cycles between rounds
  parameter bit ELEM_FUSE = 1'b0,           // fused elementwise multiply-adds (header)
  parameter bit LUT_FAST = 1'b0,            // fabric table index (fp32_lut FAST)
  parameter bit IH_FOLD = 1'b0,             // H_LANES > 0: W_ih rows on one engine (header)
  parameter bit OPND_REG = 1'b0             // operand registers before the phase P engines (header)
)(
  input  logic              clk,
  input  logic              rst_n,
  input  logic              valid_in,
  input  logic              clear,         // with valid_in: start from h = +0
  input  logic [IN*32-1:0]  x,
  output logic [HID*32-1:0] h,
  output logic              valid_out
);
  localparam int MACC_LATENCY = FP_LAT;
  localparam int LUT_LATENCY = LUT_FAST ? 4 : FP_LAT + 3;   // fp32_lut
  localparam int IWP = $clog2(IN);
  localparam int PE = P_ENGINES;
  localparam int PROWS = (IN + PE - 1) / PE;   // phase P issues
  localparam int IW = $clog2(HID);
  // fp32_dot_tree latency: the products, ceil(log2 N) tree levels, the bias.
  localparam int IH_LATENCY = MACC_LATENCY * ($clog2(IN) + 2);
  localparam int HH_LATENCY = MACC_LATENCY * ($clog2(HID) + 2);
  localparam bit SPLIT = H_LANES > 0;
  localparam int NL = SPLIT ? H_LANES : 1;  // lanes per W_hh issue
  localparam int NG = HID / NL;             // W_hh issues per round
  // HH_REG: a state copy before each W_hh engine (header).
  localparam bit HH_REG = CTRL_COPIES && SPLIT;
  localparam int HH_EFF = HH_LATENCY + HH_REG;   // W_hh issue to W_hh result
  // PRE_REG: a register stage after the phase P engines (below).
  localparam bit PRE_REG = CTRL_COPIES && SPLIT;
  // IH_ON_P: phase P issues in cycles 3 .. PROWS + 2 after valid_in, and the
  // W_ih issues from T_IH = PROWS + IH_LATENCY + 6 + PRE_REG + OPND_REG on
  // (header). An issue is the cycle of the operand mux.
  localparam int T_IH = PROWS + IH_LATENCY + 6 + PRE_REG + OPND_REG;
  // IH_ON_P with OPND_REG: the W_ih results take one cycle more.
  localparam int IH_EFF = IH_LATENCY + (IH_ON_P ? OPND_REG : 0);
  localparam int IH_WAIT = (!IH_ON_P || T_IH + HID <= ROUND_CYCLES + 3) ? 0
                         : ROUND_CYCLES + 3 + PROWS - T_IH;
  localparam bit SHARE = FOLD_GATES || IH_ON_P;   // u_pre also runs W_ih rows

  // ---- constant rows ------------------------------------------------------------
  // The row-select registers below carry DONT_TOUCH.
  // Row g of engine e is row g*PE + e of W_p; rows past IN are zero.
  // Each table is one-dimensional, one row per word: row r of engine (or
  // gate) e is word e*RW + r (e*HW + r), the concatenation {e, r}. RW and HW
  // round the rows up to a power of two, so the row index never reaches the
  // next engine's rows; the padding words are never written.
  localparam int RW = 1 << IWP;   // words per engine of wp_row and bp
  localparam int HW = 1 << IW;    // words per gate of the W_ih, W_hh tables
  logic [IN*32-1:0]  wp_row [PE*RW];
  logic [31:0]       bp     [PE*RW];
  logic [IN*32-1:0]  wih_row [4*HW];
  logic [HID*32-1:0] whh_row [4*HW];
  logic [31:0]       bih [4*HW];
  logic [31:0]       bhh [4*HW];

  initial begin
    if (IN != PARAM_CHANNELS || HID != PARAM_GRU_HIDDEN)
      $error("gru_cell: IN and HID must match the parameter tables");
    if (SPLIT && (FOLD_GATES || HID % NL != 0))
      $error("gru_cell: H_LANES needs unfolded gates and must divide HID");
    if (IH_ON_P && (!SPLIT || PE != 3 || PROWS + HID > ROUND_CYCLES))
      $error("gru_cell: IH_ON_P needs H_LANES > 0, P_ENGINES = 3 and ROUND_CYCLES >= PROWS + HID");
    if (IH_FOLD && (!SPLIT || IH_ON_P))
      $error("gru_cell: IH_FOLD needs H_LANES > 0 and no IH_ON_P");
    if (OPND_REG && FOLD_GATES)
      $error("gru_cell: OPND_REG needs unfolded gates");
    // Each row is built in a variable and stored with one assignment.
    for (int e = 0; e < PE; e++)
      for (int g = 0; g < PROWS; g++) begin
        logic [IN*32-1:0] row;
        bp[e*RW + g] = (g*PE + e < IN) ? decoder_pre_gru_b(g*PE + e) : '0;
        for (int k = 0; k < IN; k++)
          row[k*32 +: 32] = (g*PE + e < IN) ? decoder_pre_gru_w(g*PE + e, k) : '0;
        wp_row[e*RW + g] = row;
      end
    for (int i = 0; i < HID; i++)
      for (int g = 0; g < 3; g++) begin
        logic [IN*32-1:0] ih;
        logic [HID*32-1:0] hh;
        bih[g*HW + i] = decoder_gru_bih(g*HID + i);
        bhh[g*HW + i] = decoder_gru_bhh(g*HID + i);
        for (int k = 0; k < IN; k++) ih[k*32 +: 32] = decoder_gru_wih(g*HID + i, k);
        for (int k = 0; k < HID; k++) hh[k*32 +: 32] = decoder_gru_whh(g*HID + i, k);
        wih_row[g*HW + i] = ih;
        whh_row[g*HW + i] = hh;
      end
  end

  // ---- phase P: m = leaky(W_p x + b_p) -----------------------------------------------
  logic [IN*32-1:0] x_q;
  logic clear_q;
  logic p_active;
  logic [IWP-1:0] p_row;

  // With CTRL_COPIES the input takes one more register, and one copy of its
  // valid per bank of BANK words loads x_q.
  localparam int XBANKS = (IN + 3) / 4;
  logic vin, cin;
  logic [IN*32-1:0] xin;
  logic [XBANKS-1:0] x_en;
  if (CTRL_COPIES) begin : g_in
    logic v_r, c_r;
    logic [IN*32-1:0] x_r;
    (* DONT_TOUCH = "TRUE" *) logic [XBANKS-1:0] v_b;
    always_ff @(posedge clk) begin
      x_r <= x;
      c_r <= clear;
      if (!rst_n) begin
        v_r <= 1'b0;
        v_b <= '0;
      end else begin
        v_r <= valid_in;
        v_b <= {XBANKS{valid_in}};
      end
    end
    assign vin = v_r;
    assign cin = c_r;
    assign xin = x_r;
    assign x_en = v_b;
  end else begin : g_in_direct
    assign vin = valid_in;
    assign cin = clear;
    assign xin = x;
    assign x_en = {XBANKS{valid_in}};
  end

  always_ff @(posedge clk) begin
    for (int k = 0; k < IN; k++)
      if (x_en[k / 4]) x_q[k*32 +: 32] <= xin[k*32 +: 32];
    if (vin) clear_q <= cin;
    if (!rst_n) begin
      p_active <= 1'b0;
      p_row <= '0;
    end else if (vin) begin
      p_active <= 1'b1;
      p_row <= '0;
    end else if (p_active) begin
      p_active <= p_row != IWP'(PROWS - 1);
      p_row <= p_row + 1'b1;
    end
  end

  // The row select registers its constant row and bias before the engine.
  // One copy of the row index per bank of BANK words drives only the LUTs
  // of that bank. The copies add one cycle.
  localparam int BANK = 4;
  localparam int PBANKS = (IN + BANK - 1) / BANK;
  (* DONT_TOUCH = "TRUE" *) logic [IWP-1:0] p_row_c [PBANKS+1];
  (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] p_b_q;
  (* DONT_TOUCH = "TRUE" *) logic [31:0] p_bias_q;
  logic p_v_c, p_v_q;
  always_ff @(posedge clk) begin
    for (int b = 0; b <= PBANKS; b++) p_row_c[b] <= p_row;
    for (int k = 0; k < IN; k++) p_b_q[k*32 +: 32] <= wp_row[int'(p_row_c[k / BANK])][k*32 +: 32];
    p_bias_q <= bp[int'(p_row_c[PBANKS])];
    if (!rst_n) begin
      p_v_c <= 1'b0;
      p_v_q <= 1'b0;
    end else begin
      p_v_c <= p_active;
      p_v_q <= p_v_c;
    end
  end

  // With FOLD_GATES, u_pre is also the W_ih engine of phase H (g_fold). With
  // IH_ON_P, u_pre and u_pre_e run the W_ih rows of gates 0, 1, 2.
  logic [31:0] p_res;
  logic p_vo;
  logic h_v_c, h_v_q;
  logic [IN*32-1:0] m_q;
  logic [IN*32-1:0] m_ih;                  // the m that the W_ih rows read
  logic [IN*32-1:0] fold_wih_q;
  logic [31:0] fold_bih_q;
  logic pre_vo;
  logic pre_is_h;                          // SHARE: the result is a phase-H row
  // h_v_sel holds one copy of h_v_q per word, plus one for the bias. They pick
  // the phase-H operands.
  (* DONT_TOUCH = "TRUE" *) logic [IN:0] h_v_sel;
  logic [IN*32-1:0] pre_a, pre_b;
  always_comb
    for (int k = 0; k < IN; k++) begin
      pre_a[k*32 +: 32] = SHARE && h_v_sel[k] ? m_ih[k*32 +: 32] : x_q[k*32 +: 32];
      pre_b[k*32 +: 32] = SHARE && h_v_sel[k] ? fold_wih_q[k*32 +: 32] : p_b_q[k*32 +: 32];
    end
  logic [31:0] pre_bias;
  logic pre_v;
  assign pre_bias = SHARE && h_v_sel[IN] ? fold_bih_q : p_bias_q;
  assign pre_v = SHARE ? (p_v_q || h_v_q) : p_v_q;
  // OPND_REG: the operand registers of u_pre (header).
  logic [IN*32-1:0] pre_a_o, pre_b_o;
  logic [31:0] pre_bias_o;
  logic pre_v_o;
  if (OPND_REG) begin : g_pre_opnd
    (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] a_q, b_q;
    (* DONT_TOUCH = "TRUE" *) logic [31:0] bias_q;
    (* DONT_TOUCH = "TRUE" *) logic v_q;
    always_ff @(posedge clk) begin
      a_q <= pre_a;
      b_q <= pre_b;
      bias_q <= pre_bias;
      if (!rst_n) v_q <= 1'b0;
      else v_q <= pre_v;
    end
    assign pre_a_o = a_q;
    assign pre_b_o = b_q;
    assign pre_bias_o = bias_q;
    assign pre_v_o = v_q;
  end else begin : g_pre_now
    assign pre_a_o = pre_a;
    assign pre_b_o = pre_b;
    assign pre_bias_o = pre_bias;
    assign pre_v_o = pre_v;
  end
  fp32_dot_tree #(.N(IN)) u_pre (
    .clk(clk), .rst_n(rst_n), .valid_in(pre_v_o),
    .a(pre_a_o), .b(pre_b_o), .bias(pre_bias_o),
    .result(p_res), .valid_out(pre_vo));
  assign p_vo = SHARE ? (pre_vo && !pre_is_h) : pre_vo;

  // Engines 1 .. PE-1 of phase P, each with its own row-index copies and row
  // registers. They issue in the cycles of engine 0, so their results arrive
  // with p_vo. With IH_ON_P, engine e also issues W_ih gate e of each lane.
  // With OPND_REG each engine registers its operands, as u_pre does.
  logic [IW-1:0] lane;
  logic [31:0] p_res_e [PE];
  assign p_res_e[0] = p_res;
  for (genvar e = 1; e < PE; e++) begin : g_p_engine
    (* DONT_TOUCH = "TRUE" *) logic [IWP-1:0] row_c [PBANKS+1];
    (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] b_q;
    (* DONT_TOUCH = "TRUE" *) logic [31:0] bias_q;
    always_ff @(posedge clk) begin
      for (int b = 0; b <= PBANKS; b++) row_c[b] <= p_row;
      for (int k = 0; k < IN; k++) b_q[k*32 +: 32] <= wp_row[e*RW + int'(row_c[k / BANK])][k*32 +: 32];
      bias_q <= bp[e*RW + int'(row_c[PBANKS])];
    end
    logic [IN*32-1:0] e_a, e_b;
    logic [31:0] e_bias;
    if (IH_ON_P) begin : g_ih_rows
      (* DONT_TOUCH = "TRUE" *) logic [IW-1:0] lane_ih [IN+1];
      (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] wih_q;
      (* DONT_TOUCH = "TRUE" *) logic [31:0] bih_q;
      always_ff @(posedge clk) begin
        for (int b = 0; b <= IN; b++) lane_ih[b] <= lane;
        for (int k = 0; k < IN; k++) wih_q[k*32 +: 32] <= wih_row[e*HW + int'(lane_ih[k])][k*32 +: 32];
        bih_q <= bih[e*HW + int'(lane_ih[IN])];
      end
      // OPND_REG: this engine's own copy of h_v_sel.
      logic [IN:0] sel;
      if (OPND_REG) begin : g_sel
        (* DONT_TOUCH = "TRUE" *) logic [IN:0] sel_q;
        always_ff @(posedge clk)
          if (!rst_n) sel_q <= '0;
          else sel_q <= {(IN+1){h_v_c}};
        assign sel = sel_q;
      end else begin : g_sel_shared
        assign sel = h_v_sel;
      end
      always_comb
        for (int k = 0; k < IN; k++) begin
          e_a[k*32 +: 32] = sel[k] ? m_ih[k*32 +: 32] : x_q[k*32 +: 32];
          e_b[k*32 +: 32] = sel[k] ? wih_q[k*32 +: 32] : b_q[k*32 +: 32];
        end
      assign e_bias = sel[IN] ? bih_q : bias_q;
    end else begin : g_p_rows
      assign e_a = x_q;
      assign e_b = b_q;
      assign e_bias = bias_q;
    end
    logic e_v;
    assign e_v = IH_ON_P ? (p_v_q || h_v_q) : p_v_q;
    logic [IN*32-1:0] e_a_o, e_b_o;
    logic [31:0] e_bias_o;
    logic e_v_o;
    if (OPND_REG) begin : g_opnd
      (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] a_q, b_q;
      (* DONT_TOUCH = "TRUE" *) logic [31:0] o_bias_q;
      (* DONT_TOUCH = "TRUE" *) logic v_q;
      always_ff @(posedge clk) begin
        a_q <= e_a;
        b_q <= e_b;
        o_bias_q <= e_bias;
        if (!rst_n) v_q <= 1'b0;
        else v_q <= e_v;
      end
      assign e_a_o = a_q;
      assign e_b_o = b_q;
      assign e_bias_o = o_bias_q;
      assign e_v_o = v_q;
    end else begin : g_opnd_now
      assign e_a_o = e_a;
      assign e_b_o = e_b;
      assign e_bias_o = e_bias;
      assign e_v_o = e_v;
    end
    fp32_dot_tree #(.N(IN)) u_pre_e (
      .clk(clk), .rst_n(rst_n), .valid_in(e_v_o),
      .a(e_a_o), .b(e_b_o), .bias(e_bias_o),
      .result(p_res_e[e]), .valid_out());
  end

  // PRE_REG (CTRL_COPIES with H_LANES > 0): one register stage after the
  // phase P engines, with a copy of the results and their valid per bank of
  // 4 m words. m, m_done and everything after them move one cycle later
  // (PRE_REG above).
  logic p_vo_m;                            // p_vo, aligned with the m writes
  if (PRE_REG) begin : g_p_vo_m
    always_ff @(posedge clk)
      if (!rst_n) p_vo_m <= 1'b0;
      else p_vo_m <= p_vo;
  end else begin : g_p_vo_now
    assign p_vo_m = p_vo;
  end

  logic [IN*32-1:0] m;
  logic [IWP-1:0] m_row;
  logic m_done;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      m_row <= '0;
      m_done <= 1'b0;
    end else begin
      m_done <= p_vo_m && m_row == IWP'(PROWS - 1);
      if (p_vo_m) m_row <= (m_row == IWP'(PROWS - 1)) ? '0 : m_row + 1'b1;
    end
  end
  if (CTRL_COPIES) begin : g_m_banked
    // One copy of the row counter per bank of 4 words decodes that bank's
    // write enables. With PRE_REG each bank also takes its own copy of the
    // results and their valid.
    (* DONT_TOUCH = "TRUE" *) logic [IWP-1:0] m_row_b [XBANKS];
    logic [XBANKS-1:0] wv_b;
    logic [31:0] wres_b [XBANKS][PE];
    if (PRE_REG) begin : g_pre_reg
      (* DONT_TOUCH = "TRUE" *) logic [XBANKS-1:0] pv_b;
      (* DONT_TOUCH = "TRUE" *) logic [31:0] pres_b [XBANKS][PE];
      always_ff @(posedge clk) begin
        if (!rst_n) pv_b <= '0;
        else pv_b <= {XBANKS{p_vo}};
        for (int b = 0; b < XBANKS; b++)
          for (int e = 0; e < PE; e++) pres_b[b][e] <= p_res_e[e];
      end
      assign wv_b = pv_b;
      assign wres_b = pres_b;
    end else begin : g_pre_now
      assign wv_b = {XBANKS{p_vo}};
      always_comb
        for (int b = 0; b < XBANKS; b++)
          for (int e = 0; e < PE; e++) wres_b[b][e] = p_res_e[e];
    end
    always_ff @(posedge clk)
      for (int b = 0; b < XBANKS; b++)
        if (!rst_n) m_row_b[b] <= '0;
        else if (wv_b[b]) m_row_b[b] <= (m_row_b[b] == IWP'(PROWS - 1)) ? '0 : m_row_b[b] + 1'b1;
    always_ff @(posedge clk)
      for (int k = 0; k < IN; k++)
        if (wv_b[k / 4] && m_row_b[k / 4] == IWP'(k / PE))
          m[k*32 +: 32] <= fp32_leaky(wres_b[k / 4][k % PE]);
  end else if (PE == 1) begin : g_m_flat
    always_ff @(posedge clk)
      if (p_vo) m[int'(m_row)*32 +: 32] <= fp32_leaky(p_res_e[0]);
  end else begin : g_m_rows
    // Word k loads when the row counter equals k / PE.
    always_ff @(posedge clk)
      for (int k = 0; k < IN; k++)
        if (p_vo && m_row == IWP'(k / PE)) m[k*32 +: 32] <= fp32_leaky(p_res_e[k % PE]);
  end

  // ---- phase H: six engines, one lane per cycle -------------------------------------------
  logic h_active;
  logic [1:0] gsel;                        // FOLD_GATES: the gate of the issue

  // One copy of m_done per word loads m_q.
  (* DONT_TOUCH = "TRUE" *) logic [IN-1:0] m_done_c;
  always_ff @(posedge clk)
    if (!rst_n) m_done_c <= '0;
    else m_done_c <= {IN{p_vo_m && m_row == IWP'(PROWS - 1)}};

  // IH_ON_P: the W_ih issues start IH_WAIT cycles after m_done, from a copy
  // of m_q taken then (m_q changes before they end).
  logic m_done_ih;
  delay_line #(.WIDTH(1), .DELAY(IH_WAIT)) u_ih_wait (.clk(clk), .din(m_done), .dout(m_done_ih));
  if (IH_WAIT > 0) begin : g_mi
    (* DONT_TOUCH = "TRUE" *) logic [IN-1:0] mi_ld;
    logic [IN*32-1:0] mi_q;
    always_ff @(posedge clk) begin
      if (!rst_n) mi_ld <= '0;
      else mi_ld <= {IN{m_done_ih}};
      for (int k = 0; k < IN; k++)
        if (mi_ld[k]) mi_q[k*32 +: 32] <= m_q[k*32 +: 32];
    end
    assign m_ih = mi_q;
  end else begin : g_no_mi
    assign m_ih = m_q;
  end

  always_ff @(posedge clk) begin
    for (int k = 0; k < IN; k++)
      if (m_done_c[k]) m_q[k*32 +: 32] <= m[k*32 +: 32];
    if (!rst_n) begin
      h_active <= 1'b0;
      lane <= '0;
      gsel <= '0;
    end else if (m_done_ih) begin
      h_active <= 1'b1;
      lane <= '0;
      gsel <= '0;
    end else if (h_active) begin
      if (!(FOLD_GATES || IH_FOLD) || gsel == 2'd2) begin
        h_active <= lane != IW'(HID - 1);
        lane <= lane + 1'b1;
        gsel <= '0;
      end else begin
        gsel <= gsel + 1'b1;
      end
    end
  end

  // The state the engines read; clear zeroes it for the first round of a shot.
  logic lane_v;                              // a lane leaves the elementwise pipeline
  logic [IW-1:0] out_lane;
  logic [HID*32-1:0] h_state;
  logic [31:0] h_new_l [NL];                 // the new words of an issue's lanes
  logic [31:0] hold_w [NL];                  // SPLIT: the old words of an issue's lanes
  logic split_clear;                         // SPLIT: zero h_state in two cycles
  if (SPLIT) begin : g_hs_lanes
    // Each lane writes its word as it leaves the elementwise pipeline. One
    // copy of the clear per word.
    (* DONT_TOUCH = "TRUE" *) logic [HID-1:0] clr_c;
    always_ff @(posedge clk)
      if (!rst_n) clr_c <= '0;
      else clr_c <= {HID{split_clear}};
    always_ff @(posedge clk)
      for (int k = 0; k < HID; k++)
        if (!rst_n || clr_c[k]) h_state[k*32 +: 32] <= '0;
        else if (lane_v && int'(out_lane) == k / NL) h_state[k*32 +: 32] <= h_new_l[k % NL];
  end else if (CTRL_COPIES) begin : g_hs_banked
    // One copy of the clear and load enables per bank of 4 words.
    localparam int HB = (HID + 3) / 4;
    (* DONT_TOUCH = "TRUE" *) logic [HB-1:0] clr_b, ld_b;
    always_ff @(posedge clk)
      if (!rst_n) begin
        clr_b <= '0;
        ld_b <= '0;
      end else begin
        clr_b <= {HB{p_vo && m_row == IWP'(PROWS - 1) && clear_q}};
        ld_b <= {HB{lane_v && out_lane == IW'(HID - 1)}};
      end
    always_ff @(posedge clk)
      for (int k = 0; k < HID; k++)
        if (!rst_n) h_state[k*32 +: 32] <= '0;
        else if (clr_b[k / 4]) h_state[k*32 +: 32] <= '0;
        else if (ld_b[k / 4]) h_state[k*32 +: 32] <= h[k*32 +: 32];
  end else begin : g_hs_flat
    always_ff @(posedge clk)
      if (!rst_n) h_state <= '0;
      else if (m_done && clear_q) h_state <= '0;
      else if (valid_out) h_state <= h;
  end

  // The lane select registers its constant rows and biases before the
  // engines, through one copy of the lane index per bank of LBANK words.
  localparam int LBANK = 1;
  localparam int IHBANKS = (IN + LBANK - 1) / LBANK;
  localparam int HHBANKS = (HID + LBANK - 1) / LBANK;
  always_ff @(posedge clk)
    if (!rst_n) begin
      h_v_c <= 1'b0;
      h_v_q <= 1'b0;
      h_v_sel <= '0;
    end else begin
      h_v_c <= h_active;
      h_v_q <= h_v_c;
      h_v_sel <= {(IN+1){h_v_c}};
    end

  logic [31:0] a_res [3], c_res [3];
  logic [2:0] a_vo, c_vo;
  for (genvar g = 0; g < ((FOLD_GATES || SPLIT) ? 0 : 3); g++) begin : g_gate
    (* DONT_TOUCH = "TRUE" *) logic [IW-1:0] lane_ih [IHBANKS+1];
    (* DONT_TOUCH = "TRUE" *) logic [IW-1:0] lane_hh [HHBANKS+1];
    (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] wih_q;
    (* DONT_TOUCH = "TRUE" *) logic [HID*32-1:0] whh_q;
    (* DONT_TOUCH = "TRUE" *) logic [31:0] bih_q, bhh_q;
    always_ff @(posedge clk) begin
      for (int b = 0; b <= IHBANKS; b++) lane_ih[b] <= lane;
      for (int b = 0; b <= HHBANKS; b++) lane_hh[b] <= lane;
      for (int k = 0; k < IN; k++)
        wih_q[k*32 +: 32] <= wih_row[g*HW + int'(lane_ih[k / LBANK])][k*32 +: 32];
      for (int k = 0; k < HID; k++)
        whh_q[k*32 +: 32] <= whh_row[g*HW + int'(lane_hh[k / LBANK])][k*32 +: 32];
      bih_q <= bih[g*HW + int'(lane_ih[IHBANKS])];
      bhh_q <= bhh[g*HW + int'(lane_hh[HHBANKS])];
    end
    logic [31:0] a_raw, c_raw;
    logic a_raw_v, c_raw_v;
    fp32_dot_tree #(.N(IN)) u_ih (
      .clk(clk), .rst_n(rst_n), .valid_in(h_v_q),
      .a(m_q), .b(wih_q), .bias(bih_q),
      .result(a_raw), .valid_out(a_raw_v));
    fp32_dot_tree #(.N(HID)) u_hh (
      .clk(clk), .rst_n(rst_n), .valid_in(h_v_q),
      .a(h_state), .b(whh_q), .bias(bhh_q),
      .result(c_raw), .valid_out(c_raw_v));
    // The shorter engine waits for the longer one.
    if (IH_LATENCY >= HH_LATENCY) begin : g_align_hh
      assign a_res[g] = a_raw;
      assign a_vo[g] = a_raw_v;
      delay_line #(.WIDTH(33), .DELAY(IH_LATENCY - HH_LATENCY)) u_align
        (.clk(clk), .din({c_raw_v, c_raw}), .dout({c_vo[g], c_res[g]}));
    end else begin : g_align_ih
      assign c_res[g] = c_raw;
      assign c_vo[g] = c_raw_v;
      delay_line #(.WIDTH(33), .DELAY(HH_LATENCY - IH_LATENCY)) u_align
        (.clk(clk), .din({a_raw_v, a_raw}), .dout({a_vo[g], a_res[g]}));
    end
  end
  if (FOLD_GATES) begin : g_fold
    // One W_ih engine (also phase P) and one W_hh engine. The gate of each
    // issue travels beside the engines; the r and z results wait for n.
    (* DONT_TOUCH = "TRUE" *) logic [IW-1:0] lane_ih [IHBANKS+1];
    (* DONT_TOUCH = "TRUE" *) logic [IW-1:0] lane_hh [HHBANKS+1];
    (* DONT_TOUCH = "TRUE" *) logic [1:0] g_ih [IHBANKS+1];
    (* DONT_TOUCH = "TRUE" *) logic [1:0] g_hh [HHBANKS+1];
    (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] wih_q;
    (* DONT_TOUCH = "TRUE" *) logic [HID*32-1:0] whh_q;
    (* DONT_TOUCH = "TRUE" *) logic [31:0] bih_q, bhh_q;
    assign fold_wih_q = wih_q;
    assign fold_bih_q = bih_q;
    logic [1:0] g_d1, g_d2;
    always_ff @(posedge clk) begin
      for (int b = 0; b <= IHBANKS; b++) begin lane_ih[b] <= lane; g_ih[b] <= gsel; end
      for (int b = 0; b <= HHBANKS; b++) begin lane_hh[b] <= lane; g_hh[b] <= gsel; end
      for (int k = 0; k < IN; k++)
        wih_q[k*32 +: 32] <= wih_row[int'(g_ih[k / LBANK])*HW + int'(lane_ih[k / LBANK])][k*32 +: 32];
      for (int k = 0; k < HID; k++)
        whh_q[k*32 +: 32] <= whh_row[int'(g_hh[k / LBANK])*HW + int'(lane_hh[k / LBANK])][k*32 +: 32];
      bih_q <= bih[int'(g_ih[IHBANKS])*HW + int'(lane_ih[IHBANKS])];
      bhh_q <= bhh[int'(g_hh[HHBANKS])*HW + int'(lane_hh[HHBANKS])];
      g_d1 <= gsel;
      g_d2 <= g_d1;
    end

    // u_pre runs the W_ih rows. Phases P and H never overlap: phase H starts
    // after the last P row.
    logic [31:0] e_res, c_raw;
    logic e_vo, c_raw_v;
    assign e_res = p_res;
    assign e_vo = pre_vo;
    fp32_dot_tree #(.N(HID)) u_hh (
      .clk(clk), .rst_n(rst_n), .valid_in(h_v_q),
      .a(h_state), .b(whh_q), .bias(bhh_q),
      .result(c_raw), .valid_out(c_raw_v));
    logic e_is_h;
    logic [1:0] e_g;
    delay_line #(.WIDTH(3), .DELAY(IH_LATENCY)) u_tag
      (.clk(clk), .din({h_v_q, g_d2}), .dout({e_is_h, e_g}));
    assign pre_is_h = e_is_h;

    // Align the shorter engine, as in the unfolded engines.
    logic [31:0] a_al, c_al;
    logic a_al_v, c_al_v;
    logic [1:0] g_al;
    if (IH_LATENCY >= HH_LATENCY) begin : g_align_hh
      assign a_al = e_res;
      assign a_al_v = e_vo && e_is_h;
      assign g_al = e_g;
      delay_line #(.WIDTH(33), .DELAY(IH_LATENCY - HH_LATENCY)) u_align
        (.clk(clk), .din({c_raw_v, c_raw}), .dout({c_al_v, c_al}));
    end else begin : g_align_ih
      assign c_al = c_raw;
      assign c_al_v = c_raw_v;
      delay_line #(.WIDTH(35), .DELAY(HH_LATENCY - IH_LATENCY)) u_align
        (.clk(clk), .din({e_vo && e_is_h, e_g, e_res}), .dout({a_al_v, g_al, a_al}));
    end

    logic [31:0] ar_q, cr_q, az_q, cz_q;
    always_ff @(posedge clk) begin
      if (c_al_v && g_al == 2'd0) begin ar_q <= a_al; cr_q <= c_al; end
      if (c_al_v && g_al == 2'd1) begin az_q <= a_al; cz_q <= c_al; end
    end
    assign a_res[0] = ar_q;
    assign c_res[0] = cr_q;
    assign a_res[1] = az_q;
    assign c_res[1] = cz_q;
    assign a_res[2] = a_al;
    assign c_res[2] = c_al;
    assign a_vo = {1'b0, 1'b0, a_al_v && g_al == 2'd2};
    assign c_vo = {1'b0, 1'b0, c_al_v && g_al == 2'd2};
  end else if (IH_ON_P) begin : g_ih_on_p
    // u_pre runs gate 0 of the W_ih rows (g_p_engine runs gates 1 and 2).
    (* DONT_TOUCH = "TRUE" *) logic [IW-1:0] lane_ih [IHBANKS+1];
    (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] wih_q;
    (* DONT_TOUCH = "TRUE" *) logic [31:0] bih_q;
    always_ff @(posedge clk) begin
      for (int b = 0; b <= IHBANKS; b++) lane_ih[b] <= lane;
      for (int k = 0; k < IN; k++)
        wih_q[k*32 +: 32] <= wih_row[int'(lane_ih[k / LBANK])][k*32 +: 32];
      bih_q <= bih[int'(lane_ih[IHBANKS])];
    end
    assign fold_wih_q = wih_q;
    assign fold_bih_q = bih_q;
    // OPND_REG: the engines take h_v_q one cycle later.
    delay_line #(.WIDTH(1), .DELAY(IH_LATENCY + OPND_REG)) u_tag
      (.clk(clk), .din(h_v_q), .dout(pre_is_h));
  end else begin : g_unfolded
    assign pre_is_h = 1'b0;
    assign fold_wih_q = '0;
    assign fold_bih_q = '0;
  end

  if (SPLIT) begin : g_split
    // The W_hh issue i starts OFF cycles after W_ih lane 0 (H_LANES in the
    // header). With one lane, the W_hh result meets the W_ih result directly.
    // With K lanes, the W_ih results go to a buffer, and lane iK + K - 1 must
    // be in it one cycle before issue i reads it. IH_EFF: the W_ih issue to
    // its result (one cycle more with IH_ON_P and OPND_REG).
    localparam int IH_HH = IH_EFF - HH_EFF;
    // IH_FOLD: the last lane is in the buffer 2*HID cycles later.
    localparam bit ABUF = NL > 1 || IH_FOLD;  // the W_ih results go to a buffer
    localparam int OFF0 = !ABUF ? IH_HH : (IH_FOLD ? 3 * HID : HID) - NG + 2 + IH_HH;
    localparam int OFF = (OFF0 > 0) ? OFF0 : 0;
    localparam int GW = (NG > 1) ? $clog2(NG) : 1;

    // W_ih engines: lane j issues with h_v_q, as in g_gate. With IH_ON_P the
    // phase P engines run them.
    logic [31:0] a_raw [3];
    logic a_raw_v;
    if (IH_FOLD) begin : g_ih_fold
      // One engine: issue 3j + g takes gate g of lane j (gsel).
      (* DONT_TOUCH = "TRUE" *) logic [IW-1:0] lane_ih [IHBANKS+1];
      (* DONT_TOUCH = "TRUE" *) logic [1:0] g_ih [IHBANKS+1];
      (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] wih_q;
      (* DONT_TOUCH = "TRUE" *) logic [31:0] bih_q;
      always_ff @(posedge clk) begin
        for (int b = 0; b <= IHBANKS; b++) begin
          lane_ih[b] <= lane;
          g_ih[b] <= gsel;
        end
        for (int k = 0; k < IN; k++)
          wih_q[k*32 +: 32] <= wih_row[int'(g_ih[k / LBANK])*HW + int'(lane_ih[k / LBANK])][k*32 +: 32];
        bih_q <= bih[int'(g_ih[IHBANKS])*HW + int'(lane_ih[IHBANKS])];
      end
      logic [31:0] res;
      fp32_dot_tree #(.N(IN)) u_ih (
        .clk(clk), .rst_n(rst_n), .valid_in(h_v_q),
        .a(m_q), .b(wih_q), .bias(bih_q),
        .result(res), .valid_out(a_raw_v));
      for (genvar g = 0; g < 3; g++) begin : g_res
        assign a_raw[g] = res;
      end
    end else if (IH_ON_P) begin : g_ih_p
      for (genvar g = 0; g < 3; g++) begin : g_res
        assign a_raw[g] = p_res_e[g];
      end
      assign a_raw_v = pre_vo && pre_is_h;
    end
    for (genvar g = 0; g < ((IH_ON_P || IH_FOLD) ? 0 : 3); g++) begin : g_ih
      (* DONT_TOUCH = "TRUE" *) logic [IW-1:0] lane_ih [IHBANKS+1];
      (* DONT_TOUCH = "TRUE" *) logic [IN*32-1:0] wih_q;
      (* DONT_TOUCH = "TRUE" *) logic [31:0] bih_q;
      always_ff @(posedge clk) begin
        for (int b = 0; b <= IHBANKS; b++) lane_ih[b] <= lane;
        for (int k = 0; k < IN; k++)
          wih_q[k*32 +: 32] <= wih_row[g*HW + int'(lane_ih[k / LBANK])][k*32 +: 32];
        bih_q <= bih[g*HW + int'(lane_ih[IHBANKS])];
      end
      logic v;
      fp32_dot_tree #(.N(IN)) u_ih (
        .clk(clk), .rst_n(rst_n), .valid_in(h_v_q),
        .a(m_q), .b(wih_q), .bias(bih_q),
        .result(a_raw[g]), .valid_out(v));
      if (g == 0) begin : g_v
        assign a_raw_v = v;
      end
    end

    // W_hh issues: grp counts the issues, OFF cycles behind lane.
    logic c_start, c_active, c_v_c, c_v_q;
    logic [GW-1:0] grp, grp_c, grp_q;      // grp_q: the group of the issue
    // HH_REG: the engines take their operands one cycle after the issue.
    logic c_v_e;                           // the valid of the engines
    logic [GW-1:0] grp_e;                  // the group that selects the rows
    if (HH_REG) begin : g_hh_late
      always_ff @(posedge clk)
        if (!rst_n) c_v_e <= 1'b0;
        else c_v_e <= c_v_q;
      assign grp_e = grp_c;
    end else begin : g_hh_now
      assign c_v_e = c_v_q;
      assign grp_e = grp;
    end
    delay_line #(.WIDTH(1), .DELAY(OFF)) u_cstart (.clk(clk), .din(m_done_ih), .dout(c_start));
    always_ff @(posedge clk) begin
      grp_c <= grp;
      grp_q <= grp_c;
      if (!rst_n) begin
        c_active <= 1'b0;
        grp <= '0;
        c_v_c <= 1'b0;
        c_v_q <= 1'b0;
      end else begin
        c_v_c <= c_active;
        c_v_q <= c_v_c;
        if (c_start) begin
          c_active <= 1'b1;
          grp <= '0;
        end else if (c_active) begin
          c_active <= grp != GW'(NG - 1);
          grp <= (grp == GW'(NG - 1)) ? '0 : grp + 1'b1;
        end
      end
    end

    // The clear of the round, from valid_in to two cycles before the first
    // W_hh issue: valid_in, phase P, m_done (PROWS + IH_LATENCY + 3), then
    // OFF + 3 cycles to the issue, the IH_WAIT of IH_ON_P, PRE_REG and OPND_REG.
    delay_line #(.WIDTH(1), .DELAY(PROWS + IH_LATENCY + 4 + OFF + IH_WAIT + PRE_REG + OPND_REG)) u_clear
      (.clk(clk), .din(vin && cin), .dout(split_clear));

    logic [31:0] c_raw [3][NL];
    logic c_raw_v;
    for (genvar g = 0; g < 3; g++) begin : g_hh
      for (genvar k = 0; k < NL; k++) begin : g_lane
        (* DONT_TOUCH = "TRUE" *) logic [GW-1:0] grp_hh [HHBANKS+1];
        (* DONT_TOUCH = "TRUE" *) logic [HID*32-1:0] whh_q;
        (* DONT_TOUCH = "TRUE" *) logic [31:0] bhh_q;
        always_ff @(posedge clk) begin
          for (int b = 0; b <= HHBANKS; b++) grp_hh[b] <= grp_e;
          for (int j = 0; j < HID; j++)
            whh_q[j*32 +: 32] <= whh_row[g*HW + int'(grp_hh[j / LBANK])*NL + k][j*32 +: 32];
          bhh_q <= bhh[g*HW + int'(grp_hh[HHBANKS])*NL + k];
        end
        // HH_REG: this engine's copy of the state, taken in the issue cycle.
        logic [HID*32-1:0] hh_a;
        if (HH_REG) begin : g_hq
          (* DONT_TOUCH = "TRUE" *) logic [HID*32-1:0] hh_q;
          always_ff @(posedge clk) hh_q <= h_state;
          assign hh_a = hh_q;
        end else begin : g_hnow
          assign hh_a = h_state;
        end
        logic v;
        fp32_dot_tree #(.N(HID)) u_hh (
          .clk(clk), .rst_n(rst_n), .valid_in(c_v_e),
          .a(hh_a), .b(whh_q), .bias(bhh_q),
          .result(c_raw[g][k]), .valid_out(v));
        if (g == 0 && k == 0) begin : g_v
          assign c_raw_v = v;
        end
      end
    end
    for (genvar k = 0; k < NL; k++) begin : g_hold
      assign hold_w[k] = h_state[(int'(grp_q)*NL + k)*32 +: 32];
    end

    // The W_ih results of each lane, aligned with its W_hh results.
    logic [31:0] a_al [3][NL];
    if (!ABUF) begin : g_a_direct
      for (genvar g = 0; g < 3; g++) begin : g_al
        delay_line #(.WIDTH(32), .DELAY((IH_HH < 0) ? -IH_HH : 0)) u_align
          (.clk(clk), .din(a_raw[g]), .dout(a_al[g][0]));
      end
    end else begin : g_a_buf
      // Lane j goes to bank j mod K, word j / K. Issue i reads word i of
      // every bank one cycle before its W_hh results.
      // IH_FOLD: the results of a lane arrive gate by gate (a_g).
      logic [IW-1:0] a_wr;
      logic [1:0] a_g;
      logic a_last;                        // the last result of a lane
      logic [31:0] abuf [3][NL][NG];
      logic rd_v;
      logic [GW-1:0] rd_grp;
      delay_line #(.WIDTH(1), .DELAY(HH_EFF - 1)) u_rd
        (.clk(clk), .din(c_v_q), .dout(rd_v));
      assign a_last = !IH_FOLD || a_g == 2'd2;
      always_ff @(posedge clk) begin
        if (!rst_n) begin
          a_wr <= '0;
          a_g <= '0;
          rd_grp <= '0;
        end else begin
          if (a_raw_v && a_last) a_wr <= (a_wr == IW'(HID - 1)) ? '0 : a_wr + 1'b1;
          if (a_raw_v && IH_FOLD) a_g <= a_last ? '0 : a_g + 1'b1;
          if (rd_v) rd_grp <= (rd_grp == GW'(NG - 1)) ? '0 : rd_grp + 1'b1;
        end
        for (int g = 0; g < 3; g++)
          if (a_raw_v && (!IH_FOLD || a_g == 2'(g)))
            abuf[g][int'(a_wr) % NL][int'(a_wr) / NL] <= a_raw[g];
        if (rd_v)
          for (int g = 0; g < 3; g++)
            for (int k = 0; k < NL; k++) a_al[g][k] <= abuf[g][k][rd_grp];
      end
    end

    // Lane 0 runs through the elementwise pipeline below.
    for (genvar g = 0; g < 3; g++) begin : g_res
      assign a_res[g] = a_al[g][0];
      assign c_res[g] = c_raw[g][0];
    end
    assign a_vo = {3{c_raw_v}};
    assign c_vo = {3{c_raw_v}};

    // Lanes 1 .. K-1: copies of the elementwise pipeline below.
    for (genvar k = 1; k < NL; k++) begin : g_elem
      logic [31:0] h_old_k;
      delay_line #(.WIDTH(32), .DELAY(HH_EFF)) u_hold
        (.clk(clk), .din(hold_w[k]), .dout(h_old_k));
      gru_gate_lane #(.FUSE(ELEM_FUSE), .LUT_FAST(LUT_FAST)) u_lane (
        .clk(clk), .rst_n(rst_n), .valid_in(c_raw_v),
        .a_r(a_al[0][k]), .a_z(a_al[1][k]), .a_n(a_al[2][k]),
        .c_r(c_raw[0][k]), .c_z(c_raw[1][k]), .c_n(c_raw[2][k]),
        .h_old(h_old_k), .h_new(h_new_l[k]), .e1_valid());
    end
  end else begin : g_unsplit
    assign split_clear = 1'b0;
    for (genvar k = 0; k < NL; k++) begin : g_hold
      assign hold_w[k] = '0;
    end
  end

  // The lane's old state word, aligned with the engine outputs (the engine
  // latency, the index copies, and the row-select register).
  localparam int DOT_LATENCY = (IH_LATENCY > HH_LATENCY) ? IH_LATENCY : HH_LATENCY;
  logic [31:0] h_old;
  // With SPLIT, the word of lane 0 of the W_hh issue, aligned with its results.
  delay_line #(.WIDTH(32), .DELAY(SPLIT ? HH_EFF : DOT_LATENCY + 2)) u_hold
    (.clk(clk), .din(SPLIT ? hold_w[0] : h_state[lane*32 +: 32]), .dout(h_old));

  // ---- elementwise pipeline (gru_gate_lane) ---------------------------------------------
  logic [31:0] h_new;
  logic e1_v;
  gru_gate_lane #(.FUSE(ELEM_FUSE), .LUT_FAST(LUT_FAST)) u_lane (
    .clk(clk), .rst_n(rst_n), .valid_in(c_vo[0]),
    .a_r(a_res[0]), .a_z(a_res[1]), .a_n(a_res[2]),
    .c_r(c_res[0]), .c_z(c_res[1]), .c_n(c_res[2]),
    .h_old(h_old), .h_new(h_new), .e1_valid(e1_v));
  assign h_new_l[0] = h_new;

  // lane valid through the elementwise pipeline
  localparam int ELEM_LATENCY = (ELEM_FUSE ? 4 : 6) * MACC_LATENCY + 2 * LUT_LATENCY - MACC_LATENCY;
  delay_line #(.WIDTH(1), .DELAY(ELEM_LATENCY)) u_lane_v
    (.clk(clk), .din(e1_v), .dout(lane_v));

  // ---- collect the new state ----------------------------------------------------------------
  // out_lane counts the issues; each brings the words of NL lanes.
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      out_lane <= '0;
      valid_out <= 1'b0;
    end else begin
      valid_out <= lane_v && out_lane == IW'(NG - 1);
      if (lane_v) out_lane <= (out_lane == IW'(NG - 1)) ? '0 : out_lane + 1'b1;
    end
    if (lane_v)
      for (int k = 0; k < NL; k++) h[(int'(out_lane)*NL + k)*32 +: 32] <= h_new_l[k];
  end

endmodule : gru_cell
