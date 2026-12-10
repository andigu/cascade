// color_head.sv — tile-to-data head on the center logical: one C-channel sum per round.
//
// The trunk streams one INT8 pixel per tile, in the generator's frame order.
// The head keeps the COLOR_HEAD_TILES tiles that it reads, for the current
// trunk round (cur) and the one before (prev). Data qubit i reads its 3 tiles
// in both rounds: tap 3*time + k is tile k of the data qubit, time 0 the
// current round (round t+1) and time 1 the previous one (round t). Its output
// is the head's value for round t, so a shot of T real rounds gives T-1
// outputs. A tile outside the triangle reads zero.
//
// The data qubits fire one by one at the cycles of color_head_fire_cycle,
// counted from the first position of a trunk frame; cascade.fpga.gen.color schedules
// them after their tiles arrive and COLOR_HEAD_FOLD + 1 cycles apart. The
// fires of a round may spill into the next round, up to COLOR_HEAD_FOLD + 1
// cycles before its first fire. The tiles go through three banks, cur, prev
// and prev2, shifted at each round start, so a fire after the next round
// start (a late fire) reads prev and prev2 in place of cur and prev. Two
// sequencers take alternate rounds. Each fire registers a 6-tap window; the
// folded depthwise reads it for COLOR_HEAD_FOLD + 1 cycles.
//
//   window -> head_core: depthwise (kernel by sublattice) -> Monarch expand
//          -> leaky -> Monarch contract -> requant -> sum over the data qubits
//
// The trunk output stream lags the embedding by ROUND_OFFSET rounds (one per
// layer) and carries pre-roll and flush rounds. The head emits for a round
// only if both of its rounds are real trunk rounds.

(* keep_hierarchy = "yes" *)
module color_head import decoder_pkg::*, decoder_params_pkg::*; #(
  parameter int SUM_W = 16,
  parameter int ROUND_OFFSET = PARAM_NUM_LAYERS   // trunk layers
)(
  input  logic                 clk,
  input  logic                 rst_n,
  input  logic                 valid_in,
  input  logic                 frame_start,    // with position 0 of a frame
  input  logic                 stream_start,   // with the first site of a shot
  input  logic                 pad,            // site of a flush round (round_ctrl)
  input  logic [PIX_W-1:0]     din,
  output logic [H*SUM_W-1:0]   sum_out,
  output logic                 stream_start_out,
  output logic                 valid_out
);
  localparam int U = COLOR_HEAD_TILES;
  localparam int UW = COLOR_HEAD_U_W;
  localparam int AW = COLOR_POS_W;
  localparam int CW = COLOR_HEAD_CYCLE_W;
  localparam int NQ = COLOR_HEAD_W;
  localparam int K = HEAD_DW_TAPS;                // 6
  localparam int WIN_W = K * PIX_W;

  initial begin
    if (SUM_W < ACT_W + clog2c(NQ)) $error("color_head: SUM_W too narrow");
    if (H % COLOR_HEAD_FOLD != 0) $error("color_head: COLOR_HEAD_FOLD must divide the channels");
  end

  // ---- ingress register ----------------------------------------------------------
  (* max_fanout = 64 *) logic valid_i;
  logic frame_start_i, stream_start_i, pad_i;
  logic [PIX_W-1:0] din_i;
  always_ff @(posedge clk) begin
    din_i <= din;
    frame_start_i <= frame_start;
    stream_start_i <= stream_start;
    pad_i <= pad;
    if (!rst_n) valid_i <= 1'b0; else valid_i <= valid_in;
  end

  logic [AW-1:0] pos_cnt, pos;
  assign pos = frame_start_i ? '0 : pos_cnt;
  always_ff @(posedge clk)
    if (!rst_n) pos_cnt <= '0;
    else if (valid_i) pos_cnt <= pos + 1'b1;

  // ---- stage j: the tile, its write enables, and the round start, registered -----
  // Each head tile has its own registered write enable.
  logic [UW:0] slot;
  assign slot = color_head_slot(int'(pos));
  (* max_fanout = 32 *) logic [U-1:0] we_j;
  (* max_fanout = 32 *) logic round_start_j;
  logic pad_j, stream_start_j;
  logic [PIX_W-1:0] din_j;
  always_ff @(posedge clk) begin
    din_j <= din_i;
    pad_j <= pad_i;
    stream_start_j <= stream_start_i;
    if (!rst_n) begin
      we_j <= '0;
      round_start_j <= 1'b0;
    end else begin
      for (int u = 0; u < U; u++)
        we_j[u] <= valid_i && slot[UW] && slot[UW-1:0] == UW'(u);
      round_start_j <= valid_i && frame_start_i;
    end
  end

  // ---- head tiles: this round and the two rounds before ---------------------------
  // prev2 holds the round before prev for late fires (COLOR_HEAD_SPILL).
  logic [PIX_W-1:0] cur [U];
  logic [PIX_W-1:0] prev [U];
  logic [PIX_W-1:0] prev2 [U];
  initial for (int u = 0; u < U; u++) begin cur[u] = '0; prev[u] = '0; prev2[u] = '0; end
  always_ff @(posedge clk) begin
    for (int u = 0; u < U; u++)
      if (we_j[u]) cur[u] <= din_j;
    if (round_start_j)
      for (int u = 0; u < U; u++) begin
        prev[u] <= cur[u];
        if (COLOR_HEAD_SPILL) prev2[u] <= prev[u];
      end
  end

  // ---- which rounds to emit ------------------------------------------------------
  // After the first site of trunk round u, real_q[j] says whether embedding
  // round u-j was real. Trunk round u holds embedding round u-ROUND_OFFSET.
  // Emit for round u if trunk rounds u and u-1 are real; the first emitted
  // round of a shot is the one whose round u-2 is not.
  localparam int RB = ROUND_OFFSET + 3;
  logic [RB-1:0] real_q, real_next;
  always_comb begin
    real_next[0] = !pad_j;
    for (int j = 1; j < RB; j++)
      real_next[j] = !stream_start_j && real_q[j-1];
  end
  always_ff @(posedge clk)
    if (!rst_n) real_q <= '0;
    else if (round_start_j) real_q <= real_next;

  // ---- fire sequencers -------------------------------------------------------------
  // Sequencer s takes the rounds that start while seq_sel = s. Its hc counts
  // the cycles since position 0 of its frame reached the head input:
  // round_start_j is high in cycle 2. fq indexes the next fire; its descriptor
  // and cycle are registered ahead of it. emit and first hold the round's
  // flags; late says that the next round has started.
  localparam int FQW = clog2c(NQ + 1);
  localparam int NS = COLOR_HEAD_SPILL ? 2 : 1;
  logic seq_sel;
  always_ff @(posedge clk)
    if (!rst_n || NS == 1) seq_sel <= 1'b0;
    else if (round_start_j) seq_sel <= !seq_sel;

  // fire_s is registered: fire_next_s predicts it one cycle ahead.
  logic [NS-1:0] fire_s, fire_next_s, late_s, late_next_s, emit_s, first_s, fq0_s, fqlast_s;
  logic [(UW+1)*3:0] desc_s [NS];
  for (genvar q = 0; q < NS; q++) begin : g_seq
    logic [CW-1:0] hc;
    logic [FQW-1:0] fq;
    (* max_fanout = 32 *) logic [(UW+1)*3:0] desc_q;
    logic [CW-1:0] fire_at_q, fire_at_n;   // the cycles of fire fq and fq + 1
    logic [CW-1:0] hc_next;
    logic fire_r;
    logic start;
    assign start = round_start_j && seq_sel == 1'(q);
    assign fire_s[q] = fire_r;
    // fire_s of the next cycle: hc_next == fire_at_q, or fire_at_n after a
    // fire, while fire fq (or fq + 1) exists.
    assign hc_next = start ? CW'(3) : (hc != '1) ? hc + 1'b1 : hc;
    assign fire_next_s[q] = start ? (NQ > 0 && CW'(3) == color_head_fire_cycle(0))
                          : fire_r ? (fq + 1'b1 != FQW'(NQ) && hc_next == fire_at_n)
                          : (fq != FQW'(NQ) && hc_next == fire_at_q);
    assign desc_s[q] = desc_q;
    assign fq0_s[q] = fq == '0;
    assign fqlast_s[q] = fq == FQW'(NQ - 1);
    // A window loads one cycle after its fire: late then if the next round
    // has started by that cycle.
    assign late_next_s[q] = late_s[q] || (round_start_j && !start);

    always_ff @(posedge clk)
      if (!rst_n) fire_r <= 1'b0;
      else fire_r <= fire_next_s[q];

    always_ff @(posedge clk)
      if (!rst_n) begin
        hc <= '1;
        fq <= FQW'(NQ);
        late_s[q] <= 1'b0;
        emit_s[q] <= 1'b0;
        first_s[q] <= 1'b0;
      end else if (start) begin
        hc <= CW'(3);
        fq <= '0;
        desc_q <= color_head_fire(0);
        fire_at_q <= color_head_fire_cycle(0);
        fire_at_n <= color_head_fire_cycle(1);
        late_s[q] <= 1'b0;
        emit_s[q] <= real_next[ROUND_OFFSET] && real_next[ROUND_OFFSET+1];
        first_s[q] <= !real_next[ROUND_OFFSET+2];
      end else begin
        if (hc != '1) hc <= hc + 1'b1;
        if (round_start_j) late_s[q] <= 1'b1;
        if (fire_s[q]) begin
          fq <= fq + 1'b1;
          desc_q <= color_head_fire(int'(fq) + 1);
          fire_at_q <= fire_at_n;
          fire_at_n <= color_head_fire_cycle(int'(fq) + 2);
        end
      end
  end

  // The firing sequencer (at most one fires per cycle).
  // fire and fire_q1 are registers of their own, with copies (max_fanout).
  (* max_fanout = 32 *) logic fire;
  (* max_fanout = 32 *) logic fire_q1;
  logic [(UW+1)*3:0] desc_q;
  logic emit_q, first_q, late_f, fq_first, fq_last;
  always_ff @(posedge clk)
    if (!rst_n) begin
      fire <= 1'b0;
      fire_q1 <= 1'b0;
    end else begin
      fire <= |fire_next_s;
      fire_q1 <= NS > 1 && fire_next_s[NS-1];
    end
  assign desc_q = desc_s[fire_q1];
  assign emit_q = emit_s[fire_q1];
  assign first_q = first_s[fire_q1];
  assign late_f = COLOR_HEAD_SPILL && late_next_s[fire_q1];
  assign fq_first = fq0_s[fire_q1];
  assign fq_last = fqlast_s[fire_q1];

  // ---- window, registered -----------------------------------------------------------
  // A fire registers its selects and a load flag; the window loads in the
  // next cycle. The fire also decodes each tap's tile into a one-hot select
  // with its zero flag folded in (oh_q), so the window mux is an AND-OR of
  // registered selects. PARAM_HEAD_BINARY_SEL keeps the binary select of
  // each tap instead (sel_q). Only the select form in use has drivers and
  // loads.
  (* max_fanout = 32 *) logic load_q;
  (* max_fanout = 32 *) logic [(UW+1)*3-1:0] sel_q;
  (* max_fanout = 32 *) logic [U-1:0] oh_q [3];
  logic win_type_d;
  // load_late selects the previous round for every window word.
  (* max_fanout = 32 *) logic load_late;
  logic load_emit, load_first, load_last, load_stream;
  always_ff @(posedge clk) begin
    if (fire) begin
      if (PARAM_HEAD_BINARY_SEL)
        sel_q <= desc_q[(UW+1)*3-1:0];
      else
        for (int k = 0; k < 3; k++)
          for (int u = 0; u < U; u++)
            oh_q[k][u] <= desc_q[(UW+1)*k + UW] && desc_q[(UW+1)*k +: UW] == UW'(u);
      win_type_d <= desc_q[(UW+1)*3];
      load_late <= late_f;
      load_emit <= emit_q;
      load_first <= fq_first;
      load_last <= fq_last;
      load_stream <= first_q;
    end
    if (!rst_n) load_q <= 1'b0;
    else load_q <= fire;
  end

  // The window mux takes two cycles. In the load cycle each group of up to
  // WIN_GS tiles ORs its selected taps into a partial window (part_q); in the
  // next cycle win_q ORs the partials.
  localparam int WIN_GS = 7;
  localparam int WIN_NG = PARAM_HEAD_BINARY_SEL ? 1 : (U + WIN_GS - 1) / WIN_GS;
  logic [WIN_W-1:0] part_q [WIN_NG];
  logic part_v, part_type, part_first, part_last, part_stream;
  always_ff @(posedge clk) begin
    if (load_q) begin
      for (int g = 0; g < WIN_NG; g++)
        for (int k = 0; k < 3; k++)
          for (int ch = 0; ch < H; ch++) begin
            logic [ACT_W-1:0] c, p;
            if (PARAM_HEAD_BINARY_SEL) begin
              logic ok;
              logic [UW-1:0] u;
              ok = sel_q[(UW+1)*k + UW];
              u = sel_q[(UW+1)*k +: UW];
              c = ok ? (load_late ? prev[u][ch*ACT_W +: ACT_W] : cur[u][ch*ACT_W +: ACT_W]) : '0;
              p = ok ? (load_late ? prev2[u][ch*ACT_W +: ACT_W] : prev[u][ch*ACT_W +: ACT_W]) : '0;
            end else begin
              c = '0;
              p = '0;
              for (int u = g * WIN_GS; u < U && u < (g + 1) * WIN_GS; u++) begin
                c |= {ACT_W{oh_q[k][u]}} & (load_late ? prev[u][ch*ACT_W +: ACT_W] : cur[u][ch*ACT_W +: ACT_W]);
                p |= {ACT_W{oh_q[k][u]}} & (load_late ? prev2[u][ch*ACT_W +: ACT_W] : prev[u][ch*ACT_W +: ACT_W]);
              end
            end
            part_q[g][(ch*K + k)*ACT_W +: ACT_W] <= c;
            part_q[g][(ch*K + 3 + k)*ACT_W +: ACT_W] <= p;
          end
      part_type <= win_type_d;
      part_first <= load_first;
      part_last <= load_last;
      part_stream <= load_stream;
    end
    if (!rst_n) part_v <= 1'b0;
    else part_v <= load_q && load_emit;
  end

  logic [WIN_W-1:0] win_q;
  logic win_v, win_type, win_first, win_last, win_stream;
  always_ff @(posedge clk) begin
    if (part_v) begin
      logic [WIN_W-1:0] w;
      w = '0;
      for (int g = 0; g < WIN_NG; g++) w |= part_q[g];
      win_q <= w;
      win_type <= part_type;
      win_first <= part_first;
      win_last <= part_last;
      win_stream <= part_stream;
    end
    if (!rst_n) win_v <= 1'b0;
    else win_v <= part_v;
  end

  // ---- depthwise, Monarch stage, and the sum over the round (head_core) --------------
  // dw_out, main_acc, head_out and their valids are the co-simulation probes.
  localparam int FOLD = COLOR_HEAD_FOLD;
  logic [PIX_W-1:0] dw_out;                        // head_depthwise
  logic [H*MONARCH_ACC_W-1:0] main_acc;            // head_main
  logic [PIX_W-1:0] head_out;                      // head_out
  logic dw_v, main_v, out_v;
  // mon_sr carries {valid, first, last, stream} beside the head_core Monarch
  // stage. Its last stage enables and clears the H sum accumulators
  // (max_fanout). This module holds it (head_core SR_EXT).
  localparam int SR_N = HEAD_EXPAND_LAT + 2*SHIFT_REQUANT_LAT + HEAD_CONTRACT_LAT;
  logic [3:0] sr_d;
  logic [4*SR_N-1:0] sr_q;
  (* shreg_extract = "no", max_fanout = 32 *) logic [3:0] mon_sr [SR_N];
  always_ff @(posedge clk) begin
    mon_sr[0] <= sr_d;
    for (int i = 1; i < SR_N; i++) mon_sr[i] <= mon_sr[i-1];
    if (!rst_n) for (int i = 0; i < SR_N; i++) mon_sr[i][3] <= 1'b0;
  end
  always_comb
    for (int i = 0; i < SR_N; i++) sr_q[4*i +: 4] = mon_sr[i];

  head_core #(.K(K), .F(FOLD), .SUM_W(SUM_W), .SUM_BANKED(1'b0), .SR_EXT(1'b1)) u_hc (
    .clk(clk), .rst_n(rst_n), .valid_in(win_v), .valid_in_c({(H/FOLD){win_v}}), .set(win_type),
    .tag_in({win_first, win_last, win_stream}), .x(win_q), .sum_out(sum_out),
    .stream_start_out(stream_start_out), .valid_out(valid_out), .dw_out(dw_out), .dw_v(dw_v),
    .main_acc(main_acc), .main_v(main_v), .head_out(head_out), .out_v(out_v),
    .sr_d(sr_d), .sr_q(sr_q));

endmodule : color_head
