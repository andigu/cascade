// color_top.sv — the streaming color-code decoder (docs/fpga.md), at a
// fixed latency.
//
//   round_ctrl -> embedding -> L x color_layer -> (per tile, COLOR_II cycles, INT8)
//     -> color_head -> (per round, INT16 sum) -> fp32_tail: int_to_fp32 -> (fp32)
//     -> gru_cell (Linear+leaky ReLU, GRU; +state) -> linear_readout -> decision
//
// The trunk runs once per tile, one tile every COLOR_II cycles, COLOR_N tiles
// per round, in the generator's frame order. The head emits once per round,
// and everything after it runs once per round. A round takes
// PARAM_ROUND_CYCLES cycles.
//
// Control markers {pad, shot_start, frame_start} travel with the data, as in
// the surface decoder_top: layer k takes its markers from the aligned
// markers of layer k-1, delayed layer_lat(k-1) - 1 cycles (color_pkg) to one
// cycle ahead of its input, and a sink register beside the layer restores
// that cycle. Each SLR crossing (before layers SLR01_LAYER, SLR12_LAYER, SLR23_LAYER) is a TX,
// RX, and distribution register, for the data and for the markers.
//
// Split over two FPGAs, each FPGA holds trunk layers LAYER_LO to LAYER_HI-1.
// The first FPGA (LAYER_LO = 0) holds the controller and the embedding, and
// sends the input of layer LAYER_HI on link_out: the pixel, its valid, and
// its markers {pad, shot_start, frame_start}, all of one site in one word. The
// second FPGA (LAYER_HI = L) takes that word on link_in as the input of layer
// LAYER_LO, and holds the head and the FP32 tail. Every layer masks its input
// rounds by its markers (color_layer ROUND_OFFSET), so the markers cross the
// link with the data. The link must keep the cycle spacing of the words.
// Part a registers the word once before link_out; part b registers it twice
// after link_in (RX and distribution), as an SLR crossing does. Unused
// outputs of a part are zero. The defaults build the whole decoder.
//
// The SLR boundaries (SLR01_LAYER, SLR12_LAYER, SLR23_LAYER) are layer
// indices; a boundary at or after LAYER_HI means no trunk layer there. The
// head and the tail sit in HEAD_SLR: in the SLR of the last layer, or alone
// in the next SLR, behind one more crossing.

module color_top import decoder_pkg::*, decoder_params_pkg::*, color_pkg::*; #(
  parameter int  L           = PARAM_NUM_LAYERS,
  parameter int  LAYER_LO    = 0,                 // first trunk layer of this FPGA
  parameter int  LAYER_HI    = L,                 // one after its last trunk layer
  parameter int  V           = COLOR_N,
  // The SLR split of part a (or of the whole decoder) or of part b (generator --slr-split-b).
  parameter int  SLR01_LAYER = (LAYER_LO == 0) ? PARAM_SLR01_LAYER : PARAM_B_SLR01_LAYER, // first layer in SLR1
  parameter int  SLR12_LAYER = (LAYER_LO == 0) ? PARAM_SLR12_LAYER : PARAM_B_SLR12_LAYER, // first layer in SLR2
  parameter int  SLR23_LAYER = (LAYER_LO == 0) ? PARAM_SLR23_LAYER : PARAM_B_SLR23_LAYER, // first layer in SLR3
  parameter int  HEAD_SLR    = PARAM_HEAD_SLR     // SLR of the head and the tail (LAYER_HI = L)
)(
  input  logic        clk,
  input  logic        rst_n,
  input  logic        run,
  input  logic        shot_start,      // pulse while idle, before asserting run
  input  logic [3:0]  code,            // tile code 3x + z of the current site
  output logic        decision,        // per-round logical decision
  output logic        decision_valid,
  output logic        shot_start_accepted,
  input  logic             link_in_valid,
  input  logic [PIX_W-1:0] link_in_data,
  input  logic [2:0]       link_in_mark,    // {pad, shot_start, frame_start}
  output logic             link_out_valid,
  output logic [PIX_W-1:0] link_out_data,
  output logic [2:0]       link_out_mark
);
  initial if (LAYER_LO < 0 || LAYER_LO >= LAYER_HI || LAYER_HI > L || (LAYER_LO > 0 && LAYER_HI < L))
    $error("color_top: a part must hold the first or the last trunk layer");

  localparam int CTRL_XW = 3;                 // {pad, shot_start, frame_start}
  localparam int LAT_EMB = 2;                 // embedding with code copies

  logic v_ctrl, fs_ctrl, fe_ctrl, pd_ctrl;
  (* KEEP = "TRUE" *) logic ss_ctrl;
  logic [PIX_W-1:0] emb_pix;
  logic emb_v;
  logic [PIX_W-1:0] pix [L+1];
  logic cv [L+1];
  logic [PIX_W-1:0] layer_pix [L];
  logic layer_v [L];
  logic [CTRL_XW-1:0] link_mk_rx;             // part b: the markers of layer LAYER_LO, one cycle early

  if (LAYER_LO == 0) begin : g_ctrl
    logic [clog2c(V)-1:0] sidx;

    // L flush rounds: each layer's output lags its input by one round.
    round_ctrl #(.V(V), .P(1), .II(COLOR_II), .FLUSH_ROUNDS(L), .ROUND_CYCLES(PARAM_ROUND_CYCLES)) u_ctrl (
      .clk(clk), .rst_n(rst_n), .run(run), .shot_start_req(shot_start),
      .valid(v_ctrl), .pad(pd_ctrl), .site_type(), .shot_start(ss_ctrl),
      .frame_start(fs_ctrl), .frame_end(fe_ctrl), .site_index(sidx));

    embedding #(.CODE_W(4), .P(1), .GROUP_CH(8), .CODE_KEEP(1'b1)) u_emb (
      .clk(clk), .rst_n(rst_n), .valid_in(v_ctrl), .code(pd_ctrl ? 4'd0 : code),
      .pixel_out(emb_pix), .valid_out(emb_v));
    assign link_mk_rx = '0;
  end else begin : g_link_in
    // The link RX pipe (u_link_rx): an RX stage, then a distribution stage
    // for the data and the valid, both DONT_TOUCH + KEEP. The markers take
    // one RX register (rx_mark_q).
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [CTRL_XW-1:0] rx_mark_q;
    always_ff @(posedge clk) rx_mark_q <= link_in_mark;
    stream_pipe #(.W(PIX_W), .DEPTH(2), .KEEP_MASK(3)) u_link_rx (
      .clk(clk), .rst_n(rst_n), .in_valid(link_in_valid), .in_data(link_in_data), .in_meta(1'b0),
      .out_valid(cv[LAYER_LO]), .out_data(pix[LAYER_LO]), .out_meta(), .stage_valid());
    assign link_mk_rx = rx_mark_q;
    assign {v_ctrl, fs_ctrl, fe_ctrl, pd_ctrl, ss_ctrl} = '0;
    assign emb_pix = '0;
    assign emb_v = 1'b0;
  end

  assign shot_start_accepted = ss_ctrl;

  if (LAYER_LO == 0) begin : g_pix0
    assign pix[0] = emb_pix;
    assign cv[0] = emb_v;
  end

  localparam bit CTRL_CROSS = (SLR01_LAYER > LAYER_LO && SLR01_LAYER < LAYER_HI);
  localparam bit TRUNK12 = (CTRL_CROSS && SLR12_LAYER > SLR01_LAYER && SLR12_LAYER < LAYER_HI);
  localparam bit TRUNK23 = (TRUNK12 && SLR23_LAYER > SLR12_LAYER && SLR23_LAYER < LAYER_HI);
  // The SLR of the last trunk layer of this FPGA.
  localparam int LAST_SLR = TRUNK23 ? 3 : TRUNK12 ? 2 : CTRL_CROSS ? 1 : 0;

  logic [CTRL_XW-1:0] mk_d [L];               // aligned markers of each layer
  initial if (LAYER_HI == L && HEAD_SLR < LAST_SLR)
    $error("color_top: HEAD_SLR %0d is before the SLR of the last layer", HEAD_SLR);

  for (genvar k = LAYER_LO; k < LAYER_HI; k++) begin : g_layer
    localparam int SLR_DLY = ((k >= SLR01_LAYER) ? 3 : 0) +
                             ((TRUNK12 && k >= SLR12_LAYER) ? 3 : 0) +
                             ((TRUNK23 && k >= SLR23_LAYER) ? 3 : 0);
    localparam bit CROSS = (CTRL_CROSS && k == SLR01_LAYER) || (TRUNK12 && k == SLR12_LAYER) ||
                           (TRUNK23 && k == SLR23_LAYER);
    // Layer 0 follows the embedding; layer k > 0 follows layer k-1.
    localparam int CHAIN_DLY = (k == 0) ? (LAT_EMB + SLR_DLY - 1) : (layer_lat(k-1) - 1);

    logic [CTRL_XW-1:0] mk_src, mk_pre;
    if (k == 0) begin : g_src_ctrl
      assign mk_src = {pd_ctrl, ss_ctrl, fs_ctrl};
    end else if (k > LAYER_LO) begin : g_src_prev
      assign mk_src = mk_d[k-1];
    end

    // Part b's first layer takes its markers from the link, one cycle ahead
    // of the data: no chain. Every other layer has its marker chain (u_mk):
    // CHAIN_DLY cycles, then the SLR crossing where the layer opens an SLR.
    localparam bit LINK = (k == LAYER_LO && k > 0);
    if (LINK) begin : g_ctl_link
      assign mk_pre = link_mk_rx;
    end else begin : g_ctl
      marker_chain #(.W(CTRL_XW), .DELAY(CHAIN_DLY), .CROSS(CROSS ? 1 : 0)) u_mk (
        .clk(clk), .din(mk_src), .dout(mk_pre), .fse_tap(), .sse_tap());
    end

    logic fs_pre, ss_pre, pd_pre;
    assign {pd_pre, ss_pre, fs_pre} = mk_pre;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic fs_d, ss_d, pd_d;
    always_ff @(posedge clk) begin
      fs_d <= fs_pre;
      ss_d <= ss_pre;
      pd_d <= pd_pre;
    end
    assign mk_d[k] = {pd_d, ss_d, fs_d};

    color_layer #(.BLOCK_IDX(k)) u_layer (
      .clk(clk), .rst_n(rst_n), .valid_in(cv[k]),
      .frame_start(fs_d), .frame_start_early(fs_pre),
      .stream_start(ss_d), .stream_start_early(ss_pre),
      .pad(pd_d), .pad_early(pd_pre),
      .pixel_in(pix[k]), .pixel_out(layer_pix[k]), .valid_out(layer_v[k]));

    if ((CTRL_CROSS && k == SLR01_LAYER - 1) || (TRUNK12 && k == SLR12_LAYER - 1) ||
        (TRUNK23 && k == SLR23_LAYER - 1)) begin : g_slr
      (* keep_hierarchy = "yes" *)
      stream_pipe #(.W(PIX_W), .DEPTH(3), .KEEP_MASK(7)) u_pipe (
        .clk(clk), .rst_n(rst_n), .in_valid(layer_v[k]), .in_data(layer_pix[k]), .in_meta(1'b0),
        .out_valid(cv[k+1]), .out_data(pix[k+1]), .out_meta(), .stage_valid());
    end else begin : g_no_slr
      assign pix[k+1] = layer_pix[k];
      assign cv[k+1] = layer_v[k];
    end
  end

  localparam int SUM_W = 16;
  logic [H*SUM_W-1:0] pooled;
  logic pv;
  logic [H*32-1:0] xf;
  logic fv;
  logic [PARAM_GRU_HIDDEN*32-1:0] hs;
  logic rv;
  logic [31:0] lg;
  logic dec, ov;

  if (LAYER_HI == L) begin : g_head
    // ---- head: per tile -> per round ------------------------------------------------
    // The head markers follow the last layer: its aligned markers, delayed
    // layer_lat(L-1) - 1 cycles, and a final register beside the head. Without
    // trunk layers in HEAD_SLR, the trunk output and the markers cross into it here.
    logic [CTRL_XW-1:0] head_mk_pre, head_mk_aligned, head_mk;
    for (genvar b = 0; b < CTRL_XW; b++) begin : g_head_mk
      (* DONT_TOUCH = "TRUE", KEEP_HIERARCHY = "TRUE" *)
      delay_line #(.WIDTH(1), .DELAY(layer_lat(L-1) - 1), .PRESERVE(1'b1)) u_dly
        (.clk(clk), .din(mk_d[L-1][b]), .dout(head_mk_pre[b]));
    end
    always_ff @(posedge clk) head_mk_aligned <= head_mk_pre;

    logic [PIX_W-1:0] head_pix;
    logic head_v;
    if (HEAD_SLR > LAST_SLR) begin : g_slr_head
      logic [PIX_W+CTRL_XW-1:0] payload_out;
      (* keep_hierarchy = "yes" *)
      stream_pipe #(.W(PIX_W + CTRL_XW), .DEPTH(3), .KEEP_MASK(7)) u_pipe (
        .clk(clk), .rst_n(rst_n), .in_valid(cv[L]), .in_data({head_mk_aligned, pix[L]}),
        .in_meta(1'b0), .out_valid(head_v), .out_data(payload_out), .out_meta(), .stage_valid());
      assign head_pix = payload_out[PIX_W-1:0];
      assign head_mk = payload_out[PIX_W +: CTRL_XW];
    end else begin : g_no_slr_head
      assign head_pix = pix[L];
      assign head_v = cv[L];
      assign head_mk = head_mk_aligned;
    end

    logic pooled_stream;
    color_head #(.SUM_W(SUM_W), .ROUND_OFFSET(L)) u_head (
      .clk(clk), .rst_n(rst_n), .valid_in(head_v),
      .frame_start(head_mk[0]), .stream_start(head_mk[1]), .pad(head_mk[2]),
      .din(head_pix), .sum_out(pooled), .stream_start_out(pooled_stream), .valid_out(pv));

    // ---- FP32 tail: integer sum -> fp32 dequant -> register -> GRU -> readout -----------
    // IN_REG: a register stage before the GRU (fp32_tail).
    fp32_tail #(.IN(H), .SUM_W(SUM_W), .HID(PARAM_GRU_HIDDEN), .IN_REG(1'b1),
                .P_ENGINES(PARAM_TAIL_P_ENGINES), .H_LANES(PARAM_TAIL_H_LANES),
                .IH_ON_P(PARAM_TAIL_IH_ON_P), .ROUND_CYCLES(PARAM_ROUND_CYCLES),
                .ELEM_FUSE(PARAM_TAIL_FAST_LOOP), .LUT_FAST(PARAM_TAIL_FAST_LOOP),
                .OPND_REG(PARAM_TAIL_OPND_REG)) u_tail (
      .clk(clk), .rst_n(rst_n), .valid_in(pv), .stream_start(pooled_stream),
      .din(pooled), .scale(DECODER_DEQUANT_SCALE), .xf(xf), .fv(fv), .h(hs), .h_valid(rv),
      .logit(lg), .decision(dec), .valid_out(ov));
    assign link_out_valid = 1'b0;
    assign link_out_data = '0;
    assign link_out_mark = '0;
  end else begin : g_link_out
    // The markers of layer LAYER_HI: the aligned markers of the last layer,
    // delayed layer_lat(LAYER_HI-1) - 1 cycles to one cycle ahead of its
    // output, and a register that aligns them with it. A TX register before
    // link_out holds the word of one site.
    logic [CTRL_XW-1:0] mk_chain;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [CTRL_XW-1:0] mk_aligned, tx_mark_q;
    for (genvar b = 0; b < CTRL_XW; b++) begin : g_mk
      (* DONT_TOUCH = "TRUE", KEEP_HIERARCHY = "TRUE" *)
      delay_line #(.WIDTH(1), .DELAY(layer_lat(LAYER_HI-1) - 1), .PRESERVE(1'b1)) u_dly
        (.clk(clk), .din(mk_d[LAYER_HI-1][b]), .dout(mk_chain[b]));
    end
    always_ff @(posedge clk) begin
      mk_aligned <= mk_chain;
      tx_mark_q <= mk_aligned;
    end
    // The TX stage of the data and the valid (u_link_tx), DONT_TOUCH + KEEP.
    stream_pipe #(.W(PIX_W), .DEPTH(1), .KEEP_MASK(1)) u_link_tx (
      .clk(clk), .rst_n(rst_n), .in_valid(cv[LAYER_HI]), .in_data(pix[LAYER_HI]), .in_meta(1'b0),
      .out_valid(link_out_valid), .out_data(link_out_data), .out_meta(), .stage_valid());
    assign link_out_mark = tx_mark_q;
    assign {pooled, pv, xf, fv, hs, rv, lg, dec, ov} = '0;
  end

  assign decision = dec;
  assign decision_valid = ov;

endmodule : color_top
