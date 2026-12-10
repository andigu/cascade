// data_head.sv — check-to-data head: one 32-channel vector per round.
//
// The trunk streams one INT8 pixel per stabilizer site, row by row. Data qubit
// r of the logical column COL sits between stabilizer rows r, r+1 and columns
// COL, COL+1. When site (r+1, COL+1) arrives, the head forms the 2x2x2 window
// of that data qubit: the four sites in this round (time tap 0, round t+1)
// and the same four in the previous round (time tap 1, round t). The output
// is the head's value for round t. There is no time padding, so a shot of T
// real rounds gives T-1 outputs.
//
// The trunk output stream lags the embedding by ROUND_OFFSET rounds (one per
// layer) and carries pre-roll and flush rounds. The head emits for a round
// only if both of its rounds are real trunk rounds.
//
//   window -> depthwise (kernel by parity of r + COL) -> Monarch expand -> leaky
//          -> Monarch contract -> sum over r
//
// head_core (rtl/common) runs the depthwise on DSP58s folded over FOLD cycles
// per data qubit, the Monarch step on the generated cores monarch_he and
// monarch_hc, and the sum of the GRIDW-1 data-qubit vectors of a round, which
// it emits after the last one, with a stream_start marker on the first emitted
// round of each shot. This module builds the windows.
// Window lanes: channel i, tap lag*4 + ky*2 + kx at byte i*8 + tap, where ky=0
// is row r and kx=0 is column COL.
//
// With P sites per clock (P = 2), each input word holds P sites of a row,
// and data qubits arrive GRIDW/P cycles apart. Columns COL and COL+1 are
// sites COL%P and (COL+1)%P of words COL/P and (COL+1)/P. When the round's
// data qubits arrive faster than the folded depthwise takes them (FOLD + 1
// > GRIDW/P, small d), a queue of up to GRIDW-1 windows feeds the depthwise
// one window every FOLD + 1 cycles.

(* keep_hierarchy = "yes" *)
module data_head import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int GRIDW = GRID_W,
  parameter int COL   = LOGICAL_COLUMN,
  parameter int SUM_W = 16,
  parameter int ROUND_OFFSET = PARAM_NUM_LAYERS,  // trunk layers
  parameter int P = 1,                            // sites per valid cycle
  // decoder_top EXTRA_COPIES. 1: one copy of win_v per operand of the
  // depthwise (win_v_c) and decoded position flags per bank group (c0_g,
  // c1_g, cz_g, rz_g). 0: the depthwise loads its phase counters on win_v.
  parameter bit EXTRA_COPIES = 1'b0
)(
  input  logic                 clk,
  input  logic                 rst_n,
  input  logic                 valid_in,
  input  logic                 stream_start,   // with the first site of a shot
  input  logic                 pad,            // site of a flush round (round_ctrl)
  input  logic [P*PIX_W-1:0]   din,
  output logic [H*SUM_W-1:0]   sum_out,
  output logic                 stream_start_out,
  output logic                 valid_out
);
  localparam int RW = clog2c(GRIDW);
  localparam int WIN_W = 8 * PIX_W;               // 8 taps x 32 channels x INT8
  localparam int GWP = GRIDW / P;                 // words per row
  // Word and site of columns COL (0) and COL+1 (1).
  localparam int W0 = COL / P, E0 = COL % P;
  localparam int W1 = (COL + 1) / P, E1 = (COL + 1) % P;
  localparam bit SAME_WORD = (W0 == W1);

  initial begin
    if (COL < 0 || COL > GRIDW - 2) $error("data_head: COL out of range");
    if (SUM_W < ACT_W + clog2c(GRIDW)) $error("data_head: SUM_W too narrow");
  end

  // ---- ingress register ------------------------------------------------------
  // The inputs, registered; valid_i has max_fanout 64.
  (* max_fanout = 64 *) logic valid_i;
  logic stream_start_i, pad_i;
  logic [P*PIX_W-1:0] din_i;
  always_ff @(posedge clk) begin
    din_i <= din;
    stream_start_i <= stream_start;
    pad_i <= pad;
    if (!rst_n) valid_i <= 1'b0; else valid_i <= valid_in;
  end

  // ---- site position ---------------------------------------------------------
  logic [RW-1:0] row_q, col_q;                    // position of the next site
  logic [RW-1:0] row, col;
  assign row = stream_start_i ? '0 : row_q;
  assign col = stream_start_i ? '0 : col_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      row_q <= '0;
      col_q <= '0;
    end else if (valid_i) begin
      if (col == RW'(GWP - 1)) begin
        col_q <= '0;
        row_q <= (row == RW'(GRIDW - 1)) ? '0 : row + 1'b1;
      end else begin
        col_q <= col + 1'b1;
        row_q <= row;
      end
    end
  end

  // ---- stage j: the site, its position, and the decoded enables, registered --
  // The column-buffer and window enables and the window row select come from
  // registers (max_fanout 32).
  (* max_fanout = 32 *) logic [RW-1:0] row_j;
  (* max_fanout = 32 *) logic we0_j, we1_j, fire_j, round_start_j;
  logic pad_j, stream_start_j;
  logic [P*PIX_W-1:0] din_j;
  always_ff @(posedge clk) begin
    din_j <= din_i;
    row_j <= row;
    pad_j <= pad_i;
    stream_start_j <= stream_start_i;
    if (!rst_n) begin
      we0_j <= 1'b0;
      we1_j <= 1'b0;
      fire_j <= 1'b0;
      round_start_j <= 1'b0;
    end else begin
      we0_j <= valid_i && col == RW'(W0);
      we1_j <= valid_i && col == RW'(W1);
      fire_j <= valid_i && col == RW'(W1) && row != '0;
      round_start_j <= valid_i && row == '0 && col == '0;
    end
  end

  // ---- which rounds to emit ------------------------------------------------------
  // After the first site of trunk round u, real_q[j] says whether embedding
  // round u-j was real. Trunk round u holds embedding round u-ROUND_OFFSET.
  // Emit for round u if trunk rounds u and u-1 are real; the first emitted
  // round of a shot is the one whose round u-2 is not.
  localparam int RB = ROUND_OFFSET + 3;
  logic [RB-1:0] real_q, real_next;
  logic emit_q, first_q;

  always_comb begin
    real_next[0] = !pad_j;
    for (int j = 1; j < RB; j++)
      real_next[j] = !stream_start_j && real_q[j-1];
  end

  always_ff @(posedge clk)
    if (!rst_n) begin
      real_q <= '0;
      emit_q <= 1'b0;
      first_q <= 1'b0;
    end else if (round_start_j) begin
      real_q <= real_next;
      emit_q <= real_next[ROUND_OFFSET] && real_next[ROUND_OFFSET+1];
      first_q <= !real_next[ROUND_OFFSET+2];
    end

  // ---- window, registered -----------------------------------------------------
  // emit_q updates on the round's first site. The first data qubit fires on
  // row 1, after that site. The window holds until the next data qubit, one
  // row (GRIDW cycles) later, while the conv reads it.

  logic [WIN_W-1:0] win_q;
  logic win_v, win_parity, win_first, win_last, win_stream;

  // Each bank of BC channels has its own registered copy (DONT_TOUCH) of the
  // row selects and enables.
  localparam int BC = 1;                 // channels per bank
  localparam int BW = BC * ACT_W;        // bits per bank
  localparam int NB = PIX_W / BW;
  (* DONT_TOUCH = "TRUE" *) logic [RW-1:0] row_b [NB];
  (* DONT_TOUCH = "TRUE" *) logic [RW-1:0] row_m1_b [NB];
  (* DONT_TOUCH = "TRUE" *) logic [NB-1:0] we0_b, we1_b, fire_b, rs_b;
  // Each group of VG banks has its own copy of valid_i, loaded from
  // valid_in in the same cycle.
  localparam int VG = 4;
  localparam int NVG = (NB + VG - 1) / VG;
  (* DONT_TOUCH = "TRUE" *) logic [NVG-1:0] valid_g;
  always_ff @(posedge clk)
    if (!rst_n) valid_g <= '0; else valid_g <= {NVG{valid_in}};
  // Each group also has its own copy of stream_start_i, for its own row
  // and column (row_g, col_g).
  (* DONT_TOUCH = "TRUE" *) logic [NVG-1:0] stream_g;
  always_ff @(posedge clk) stream_g <= {NVG{stream_start}};
`ifndef SYNTHESIS
  always @(posedge clk)
    if (rst_n && valid_g[0] !== valid_i)
      $error("data_head: valid_g does not match valid_i");
  always @(posedge clk)
    if (rst_n && stream_g[0] !== stream_start_i)
      $error("data_head: stream_g does not match stream_start_i");
`endif
  logic [RW-1:0] row_g [NVG];
  logic [RW-1:0] col_g [NVG];
  for (genvar gv = 0; gv < NVG; gv++) begin : g_pos
    assign row_g[gv] = stream_g[gv] ? '0 : row_q;
    assign col_g[gv] = stream_g[gv] ? '0 : col_q;
  end
  // EXTRA_COPIES: each group also has its own decoded column and row flags,
  // loaded one cycle early from the next counter values: c0_g is col_q ==
  // W0, c1_g col_q == W1, cz_g col_q == 0, rz_g row_q == 0. Without
  // EXTRA_COPIES the flags are unused.
  logic [RW-1:0] col_nx, row_nx;            // col_q, row_q on the next cycle
  always_comb begin
    col_nx = col_q;
    row_nx = row_q;
    if (!rst_n) begin
      col_nx = '0;
      row_nx = '0;
    end else if (valid_i) begin
      if (col == RW'(GWP - 1)) begin
        col_nx = '0;
        row_nx = (row == RW'(GRIDW - 1)) ? '0 : row + 1'b1;
      end else begin
        col_nx = col + 1'b1;
        row_nx = row;
      end
    end
  end
  (* DONT_TOUCH = EXTRA_COPIES ? "TRUE" : "FALSE" *) logic [NVG-1:0] c0_g, c1_g, cz_g, rz_g;
  always_ff @(posedge clk) begin
    if (EXTRA_COPIES) begin
      c0_g <= {NVG{col_nx == RW'(W0)}};
      c1_g <= {NVG{col_nx == RW'(W1)}};
      cz_g <= {NVG{col_nx == '0}};
      rz_g <= {NVG{row_nx == '0}};
    end
  end
`ifndef SYNTHESIS
  always @(posedge clk)
    if (EXTRA_COPIES && rst_n &&
        (c0_g[0] !== (col_q == RW'(W0)) || c1_g[0] !== (col_q == RW'(W1)) ||
         cz_g[0] !== (col_q == '0) || rz_g[0] !== (row_q == '0)))
      $error("data_head: decoded position flags do not match col_q, row_q");
`endif
  // With stream_g the position is (0, 0).
  always_ff @(posedge clk)
    for (int b = 0; b < NB; b++) begin
      row_b[b] <= row_g[b / VG];
      row_m1_b[b] <= row_g[b / VG] - 1'b1;
      if (!rst_n) begin
        we0_b[b] <= 1'b0;
        we1_b[b] <= 1'b0;
        fire_b[b] <= 1'b0;
        rs_b[b] <= 1'b0;
      end else begin
        if (EXTRA_COPIES) begin
          we0_b[b] <= valid_g[b / VG] && (stream_g[b / VG] ? (W0 == 0) : c0_g[b / VG]);
          we1_b[b] <= valid_g[b / VG] && (stream_g[b / VG] ? (W1 == 0) : c1_g[b / VG]);
          fire_b[b] <= valid_g[b / VG] && !stream_g[b / VG] && c1_g[b / VG] && !rz_g[b / VG];
          rs_b[b] <= valid_g[b / VG] && (stream_g[b / VG] || (rz_g[b / VG] && cz_g[b / VG]));
        end else begin
          we0_b[b] <= valid_g[b / VG] && col_g[b / VG] == RW'(W0);
          we1_b[b] <= valid_g[b / VG] && col_g[b / VG] == RW'(W1);
          fire_b[b] <= valid_g[b / VG] && col_g[b / VG] == RW'(W1) && row_g[b / VG] != '0;
          rs_b[b] <= valid_g[b / VG] && row_g[b / VG] == '0 && col_g[b / VG] == '0;
        end
      end
    end
  for (genvar b = 0; b < NB; b++) begin : g_bank
    logic [BW-1:0] cur_b  [GRIDW][2];
    logic [BW-1:0] prev_b [GRIDW][2];
    logic [BW-1:0] tap_b [8];
    always_ff @(posedge clk) begin
      if (we0_b[b]) cur_b[row_b[b]][0] <= din_j[E0*PIX_W + b*BW +: BW];
      if (we1_b[b]) cur_b[row_b[b]][1] <= din_j[E1*PIX_W + b*BW +: BW];
      if (rs_b[b])
        for (int r = 0; r < GRIDW; r++) begin
          prev_b[r][0] <= cur_b[r][0];
          prev_b[r][1] <= cur_b[r][1];
        end
    end
    always_comb begin
      tap_b[0] = cur_b[row_m1_b[b]][0];
      tap_b[1] = cur_b[row_m1_b[b]][1];
      tap_b[2] = SAME_WORD ? din_j[E0*PIX_W + b*BW +: BW] : cur_b[row_b[b]][0];
      tap_b[3] = din_j[E1*PIX_W + b*BW +: BW];
      tap_b[4] = prev_b[row_m1_b[b]][0];
      tap_b[5] = prev_b[row_m1_b[b]][1];
      tap_b[6] = prev_b[row_b[b]][0];
      tap_b[7] = prev_b[row_b[b]][1];
    end
    always_ff @(posedge clk)
      if (fire_b[b])
        for (int c = 0; c < BC; c++)
          for (int tt = 0; tt < 8; tt++)
            win_q[((b*BC + c)*8 + tt)*ACT_W +: ACT_W] <= tap_b[tt][c*ACT_W +: ACT_W];
  end

  always_ff @(posedge clk) begin
    if (fire_j) begin
      win_parity <= (int'(row_j) - 1 + COL) % 2 == 1;
      win_first  <= row_j == RW'(1);
      win_last   <= row_j == RW'(GRIDW - 1);
      win_stream <= first_q;
    end
    if (!rst_n) win_v <= 1'b0;
    else win_v <= fire_j && emit_q;
  end
  // win_v_c: copies of win_v, one per operand vector of the depthwise
  // (folded_layer valid_in_c).
  localparam int HDW_NX = H / HEAD_FOLD;
  // Without EXTRA_COPIES win_v_c is unused.
  (* DONT_TOUCH = EXTRA_COPIES ? "TRUE" : "FALSE" *) logic [HDW_NX-1:0] win_v_c;
  always_ff @(posedge clk)
    if (EXTRA_COPIES) begin
      if (!rst_n) win_v_c <= '0;
      else win_v_c <= {HDW_NX{fire_j && emit_q}};
    end

  // ---- the depthwise input ---------------------------------------------------------
  // The depthwise (head_core) takes FOLD cycles per data qubit, and data
  // qubits arrive GRIDW / P cycles apart. The tag carries {first, last, stream}.
  localparam int FOLD = HEAD_FOLD;
  // Cycles between data qubits, and whether they need the window queue.
  localparam int ROW_CYC = GWP;
  localparam bit QUEUE = (FOLD + 1 > ROW_CYC);
  initial if (P == 1 && FOLD >= GRIDW) $error("data_head: FOLD must be below GRIDW");

  // Depthwise input: the window register, or the head of the window queue.
  logic [WIN_W-1:0] hdw_x;
  logic hdw_v, hdw_parity;
  logic [HDW_NX-1:0] hdw_v_c;
  logic [2:0] hdw_tag;
  if (!QUEUE) begin : g_direct
    assign hdw_x = win_q;
    assign hdw_v = win_v;
    assign hdw_v_c = EXTRA_COPIES ? win_v_c : {HDW_NX{win_v}};
    assign hdw_parity = win_parity;
    assign hdw_tag = {win_first, win_last, win_stream};
  end else begin : g_queue
    // A circular buffer of the round's GRIDW-1 windows. An issue loads the
    // depthwise input register and holds it for FOLD + 1 cycles, the
    // cycles the folded layer reads it.
    localparam int QD = GRIDW - 1;
    localparam int QW = clog2c(QD + 1);
    localparam int TW = clog2c(FOLD + 2);
    logic [WIN_W+3:0] qmem [QD];                   // {parity, tag, window}
    logic [QW-1:0] wr, rd, cnt;
    logic [TW-1:0] wait_q;
    logic push, pop;
    logic [WIN_W-1:0] x_q;
    logic v_q, par_q;
    logic [2:0] tag_q;
    assign push = win_v;
    assign pop = cnt != '0 && wait_q == '0;
    always_ff @(posedge clk) begin
      if (push) qmem[wr] <= {win_parity, win_first, win_last, win_stream, win_q};
      if (pop) {par_q, tag_q, x_q} <= qmem[rd];
      if (!rst_n) begin
        wr <= '0;
        rd <= '0;
        cnt <= '0;
        wait_q <= '0;
        v_q <= 1'b0;
      end else begin
        if (push) wr <= (wr == QW'(QD - 1)) ? '0 : wr + 1'b1;
        if (pop) rd <= (rd == QW'(QD - 1)) ? '0 : rd + 1'b1;
        cnt <= cnt + QW'(push) - QW'(pop);
        wait_q <= pop ? TW'(FOLD) : (wait_q != '0 ? wait_q - 1'b1 : '0);
        v_q <= pop;
      end
    end
`ifndef SYNTHESIS
    always_ff @(posedge clk)
      if (rst_n && push && !pop && cnt == QW'(QD)) $error("data_head: window queue overflow");
`endif
    assign hdw_x = x_q;
    assign hdw_v = v_q;
    assign hdw_v_c = {HDW_NX{v_q}};
    assign hdw_parity = par_q;
    assign hdw_tag = tag_q;
  end

  // ---- depthwise, Monarch stage, and the sum over the round (head_core) ----------
  // dw_out, main_acc, head_out and their valids are the co-simulation probes.
  logic [PIX_W-1:0] dw_out;                        // head_depthwise
  logic [H*MONARCH_ACC_W-1:0] main_acc;            // head_main
  logic [PIX_W-1:0] head_out;                      // head_out
  logic dw_v, main_v, out_v;
  head_core #(.K(HEAD_DW_TAPS), .F(FOLD), .SUM_W(SUM_W), .VALID_COPIES(1'b1),
              .VALID_IN_C(EXTRA_COPIES), .SUM_BANKED(1'b1), .SR_EXT(1'b0)) u_hc (
    .clk(clk), .rst_n(rst_n), .valid_in(hdw_v), .valid_in_c(hdw_v_c), .set(hdw_parity),
    .tag_in(hdw_tag), .x(hdw_x), .sum_out(sum_out), .stream_start_out(stream_start_out),
    .valid_out(valid_out), .dw_out(dw_out), .dw_v(dw_v), .main_acc(main_acc), .main_v(main_v),
    .head_out(head_out), .out_v(out_v), .sr_d(), .sr_q('0));

endmodule : data_head
