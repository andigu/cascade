// decoder_top.sv — the surface decoder: a fixed-latency stream at II = 1.
//
//   round_ctrl ─► embedding ─► L × conv_layer ─►(per-site, II=1, INT8)
//        ─► data_head ─►(per-round, INT16 sum)─► fp32_tail: int_to_fp32 ─►(fp32)
//        ─► gru_cell (Linear+leaky ReLU, GRU; +state) ─► linear_readout ─► decision
//
// Rate change: the conv stack runs once per SITE (II=1, V sites/round); the
// head emits once per ROUND, and everything after it runs once per round.
// `data_head` counts sites itself, so no frame_end threads through the conv stack.
//
// site_type / frame_start are delayed per conv stage to align with each layer's
// input. The SLR0->SLR1 register adds one cycle before layer SLR01_LAYER.
// The embedding takes one cycle, and surface_pkg layer_lat(k) is the
// registered pipeline of layer k. tb_conv_layer asserts the same layer latency.
//
// With P sites per clock (SITES_PER_CLK = 2), the trunk stream carries P
// sites of a row per valid cycle, site p at [p*PIX_W +: PIX_W], and the
// syndrome input takes site p at [2p +: 2]. A round of sites takes V/P
// cycles. The line buffers look GRIDW/P cycles ahead, so layer_lat has
// GRIDW/P in place of GRIDW.
//
// Two FPGAs (cascade.fpga.gen.surface --split K). Each FPGA holds trunk layers
// LAYER_LO to LAYER_HI - 1. Part a (LAYER_LO = 0, LAYER_HI = K =
// PARAM_SPLIT_LAYER) holds the controller, the embedding and layers 0 to
// K - 1, and sends the input of layer K on link_out: the P-site word, its
// valid, and its markers {pad, shot_start, frame_start, site_type}. Part b
// (LAYER_LO = K, LAYER_HI = L) holds layers K to L - 1, the head and the
// FP32 tail, and takes the word on link_in as the input of layer K. The link
// must keep the cycle spacing of the words. Part a registers the word once
// before link_out. Part b registers it twice after link_in (RX and
// distribution), as an SLR crossing does. The SLR boundaries of part b are
// PARAM_B_SLR01_LAYER, PARAM_B_SLR12_LAYER and PARAM_B_SLR23_LAYER, and its
// head sits in PARAM_HEAD_SLR. The whole decoder (the defaults) leaves the
// link ports unused: link_in is not read, and link_out is 0.
// The generate blocks g_ctrl (controller, embedding), g_link_in,
// g_link_out and g_head (head markers, head, FP32 tail) hold the parts'
// own cells.


module decoder_top import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int  L             = PARAM_NUM_LAYERS, // number of convolution layers
  parameter int  V             = V_SITES,
  parameter int  GRIDW = GRID_W,
  parameter int  LAYER_LO      = 0,                // first trunk layer of this FPGA
  parameter int  LAYER_HI      = L,                // one after its last trunk layer
  // The SLR split of part a (or of the whole decoder) or of part b (generator --slr-split-b).
  parameter int  SLR01_LAYER   = (LAYER_LO == 0) ? PARAM_SLR01_LAYER : PARAM_B_SLR01_LAYER, // first conv layer in SLR1
  parameter int  SLR12_LAYER   = (LAYER_LO == 0) ? PARAM_SLR12_LAYER : PARAM_B_SLR12_LAYER, // first conv layer in SLR2
  parameter int  SLR23_LAYER   = (LAYER_LO == 0) ? SLR23_FIRST : PARAM_B_SLR23_LAYER,       // first conv layer in SLR3
  parameter int  HEAD_SLR      = PARAM_HEAD_SLR,   // SLR of part b's head and tail (LAYER_LO > 0)
  parameter int  P             = SITES_PER_CLK, // sites per valid cycle
  // Register stages after each conv layer's output (cascade.fpga.gen --interlayer-pipe).
  parameter int  INTERLAYER_PIPE = PARAM_INTERLAYER_PIPE,
  // 1: the stages of a layer before an SLR boundary pipe sit after the pipe
  // (cascade.fpga.gen --ilp-after-crossing).
  parameter bit  ILP_AFTER_CROSSING = PARAM_ILP_AFTER_CROSSING != 0,
  parameter logic [31:0] DEQUANT_SCALE = DECODER_DEQUANT_SCALE
)(
  input  logic        clk,
  input  logic        rst_n,
  input  logic        run,
  input  logic shot_start,      // pulse while idle, before asserting run
  input  logic [2*P-1:0] syndrome,     // detection-event stream in
  output logic        decision,        // per-round logical decision
  output logic        decision_valid,
  output logic        shot_start_accepted,
  input  logic               link_in_valid,
  input  logic [P*PIX_W-1:0] link_in_data,
  input  logic [3:0]         link_in_mark,   // {pad, shot_start, frame_start, site_type}
  output logic               link_out_valid,
  output logic [P*PIX_W-1:0] link_out_data,
  output logic [3:0]         link_out_mark
);
  initial if (LAYER_LO < 0 || LAYER_LO >= LAYER_HI || LAYER_HI > L || (LAYER_LO > 0 && LAYER_HI < L))
    $error("decoder_top: trunk layers %0d to %0d of %0d; a part must hold the first or the last layer",
           LAYER_LO, LAYER_HI - 1, L);
  // EXTRA_COPIES adds control copies in the modules that all parts share
  // (conv_layer and data_head EXTRA_COPIES) and one more link-in stage for
  // the first layer's bank copies (LINK_X; decision latency + 1 clock).
  // Only a part with a link input takes it, from the package
  // (PARAM_EXTRA_COPIES, generator flag --extra-copies). Part a and the
  // whole decoder take 0.
  localparam bit EXTRA_COPIES = LAYER_LO > 0 && PARAM_EXTRA_COPIES != 0;

  // ---- control: valid, site type, frame and round markers ----
  logic v_ctrl, fs_ctrl, fe_ctrl, pd_ctrl;
  (* KEEP = "TRUE" *) logic ss_ctrl;
  site_type_e st_ctrl;
  logic [clog2c(V)-1:0] sidx;
  // ---- embedding ----
  logic [P*PIX_W-1:0] emb_pix; 
  logic emb_v;

  if (LAYER_LO == 0) begin : g_ctrl
    // L flush rounds: each layer's output lags its input by one round.
    logic st_bit;
    round_ctrl #(.V(V), .P(P), .II(1), .FLUSH_ROUNDS(L), .ROUND_CYCLES(ROUND_CYCLES),
                 .SITE_TYPE(1'b1), .GRIDW(GRIDW)) u_ctrl (
      .clk(clk), .rst_n(rst_n), .run(run), .shot_start_req(shot_start),
      .valid(v_ctrl), .pad(pd_ctrl), .site_type(st_bit), .shot_start(ss_ctrl),
      .frame_start(fs_ctrl), .frame_end(fe_ctrl), .site_index(sidx));
    assign st_ctrl = site_type_e'(st_bit);

    assign shot_start_accepted = ss_ctrl;

    embedding #(.CODE_W(2), .P(P)) u_emb (
      .clk(clk), .rst_n(rst_n), .valid_in(v_ctrl), .code(pd_ctrl ? '0 : syndrome),
      .pixel_out(emb_pix), .valid_out(emb_v));
  end else begin : g_no_ctrl
    // Part b has no controller: the first layer takes the link.
    assign {v_ctrl, fs_ctrl, fe_ctrl, pd_ctrl, ss_ctrl} = '0;
    assign st_ctrl = site_type_e'(1'b0);
    assign sidx = '0;
    assign emb_pix = '0;
    assign emb_v = 1'b0;
    assign shot_start_accepted = 1'b0;
  end

  // ---- the trunk layers ----

  logic [P*PIX_W-1:0] pix [L+1];
  logic cv [L+1];
  logic [P*PIX_W-1:0] conv_pix [L];
  logic conv_v [L];
  localparam int CTRL_XW = 4;                 // {pad, shot_start, frame_start, site_type}
  logic [CTRL_XW-1:0] link_mk_rx;             // part b: the markers of layer LAYER_LO, LINK_X + 1 cycles early
  localparam int NBK_D = (P*PIX_W + 63) / 64;   // 64-bit banks of a layer word
  localparam int NBM_D = (NBK_D + 3) / 4;       // groups of 4 banks
  // EXTRA_COPIES: part b delays the link word and valid one more cycle
  // (g_no_lk), so the link markers lead by LINK_X + 1.
  localparam int LINK_X = EXTRA_COPIES ? 1 : 0;
  // cvt[k]: copies of cv[k] for the temporal buffer of layer k (conv_layer
  // valid_tb_in). With EXTRA_COPIES after an SLR boundary pipe they load from
  // its RX valid (g_conv[k-1].g_vtb).
  logic [NBK_D:0] cvt [L+1];

  if (LAYER_LO == 0) begin : g_pix0
    assign pix[0] = emb_pix;
    assign cv[0]  = emb_v;
    assign cvt[0] = {(NBK_D+1){emb_v}};
    assign link_mk_rx = '0;
  end else begin : g_link_in
    // The link RX pipe (u_link_rx): an RX stage (0), then a distribution
    // stage (1) for the word and the valid, both DONT_TOUCH + KEEP. The
    // markers take one RX register (rx_mark_q).
    // LINK_X: one more stage (2) for the word and the valid, so that the
    // markers lead them by two cycles. The stage carries no DONT_TOUCH, as
    // g_ilp. The first layer then makes its temporal-buffer markers and
    // valids in copies, one per 4 banks (u_mk taps, lx_valid_tb).
    localparam int LINK_DEPTH = 2 + LINK_X;
    logic [LINK_DEPTH-1:0] link_sv;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [CTRL_XW-1:0] rx_mark_q;
    always_ff @(posedge clk) rx_mark_q <= link_in_mark;
    assign link_mk_rx = rx_mark_q;
    stream_pipe #(.W(P*PIX_W), .DEPTH(LINK_DEPTH), .KEEP_MASK(3)) u_link_rx (
      .clk(clk), .rst_n(rst_n), .in_valid(link_in_valid), .in_data(link_in_data), .in_meta(1'b0),
      .out_valid(cv[LAYER_LO]), .out_data(pix[LAYER_LO]), .out_meta(), .stage_valid(link_sv));
    if (LINK_X > 0) begin : g_no_lk
      (* DONT_TOUCH = "TRUE" *) logic [NBM_D:0] lx_valid_tb;
      always_ff @(posedge clk) begin
        if (!rst_n) lx_valid_tb <= '0;
        else lx_valid_tb <= {(NBM_D+1){link_sv[1]}};
      end
      for (genvar b = 0; b < NBK_D; b++) begin : g_b
        assign cvt[LAYER_LO][b] = lx_valid_tb[b / 4];
      end
      assign cvt[LAYER_LO][NBK_D] = lx_valid_tb[NBM_D];
    end else begin : g_lk_direct
      assign cvt[LAYER_LO] = {(NBK_D+1){cv[LAYER_LO]}};
    end
  end

  // Control markers travel with the data. Layer k takes its markers from the
  // aligned markers of layer k-1, delayed layer_lat(k-1) - 1 cycles to one cycle
  // ahead of its input ("pre"). Before the first layer of SLR1 (and of SLR2, SLR3)
  // the markers cross the die through their own TX -> RX -> distribution
  // registers, which take three of those cycles.
  // A boundary at or after LAYER_HI means no trunk layer in that SLR. For
  // the whole decoder these reduce to the conditions on L.
  localparam bit CTRL_CROSS = (SLR01_LAYER > LAYER_LO && SLR01_LAYER < LAYER_HI);
  // With trunk layers in SLR2 (TRUNK12), the data crosses SLR1 -> SLR2 before
  // layer SLR12_LAYER, and the head sits in SLR2 beside the last layers.
  // With trunk layers in SLR3 as well (TRUNK23), the data also crosses
  // SLR2 -> SLR3 before layer SLR23_LAYER, and the head sits in SLR3.
  localparam bit TRUNK12 = (SLR12_LAYER > SLR01_LAYER && SLR12_LAYER < LAYER_HI);
  localparam bit TRUNK23 = (TRUNK12 && SLR23_LAYER > SLR12_LAYER && SLR23_LAYER < LAYER_HI);
  localparam bit WHOLE = (LAYER_LO == 0 && LAYER_HI == L);
  // The SLR of the last trunk layer of this FPGA.
  localparam int LAST_SLR = TRUNK23 ? 3 : TRUNK12 ? 2 : CTRL_CROSS ? 1 : 0;
  // Straddled boundaries (surface_pkg STRADDLE_MASK, cascade.fpga.gen
  // --straddle-layers). The first layer of the SLR straddles the boundary:
  // its front sits in the SLR before, and the data crosses inside the layer
  // (conv_layer STRADDLE), after the depthwise. The boundary then has no
  // data crossing before the layer, and its markers cross before the next
  // layer instead, which takes the layer's XPIPE + 3 extra cycles. The next
  // layer must sit in the same SLR.
  localparam bit ST01 = CTRL_CROSS && ((STRADDLE_MASK >> SLR01_LAYER) & 1) != 0;
  localparam bit ST12 = TRUNK12 && ((STRADDLE_MASK >> SLR12_LAYER) & 1) != 0;
  localparam bit ST23 = TRUNK23 && ((STRADDLE_MASK >> SLR23_LAYER) & 1) != 0;
  // A site-straddled layer (surface_pkg SITE_STRADDLE_MASK, conv_layer
  // SITE_SPLIT) is a straddled layer whose site-0 back stays in the front
  // SLR. Its latency and its marker crossing are those of a straddled layer.
  initial if ((SITE_STRADDLE_MASK & ~STRADDLE_MASK) != 0)
    $error("decoder_top: site-straddled layers %0h must also be straddled layers %0h",
           SITE_STRADDLE_MASK, STRADDLE_MASK);
  initial begin
    if (ST01 && (SLR01_LAYER + 1 >= LAYER_HI || (TRUNK12 && SLR12_LAYER == SLR01_LAYER + 1)))
      $error("decoder_top: straddled layer %0d needs a next layer in SLR1", SLR01_LAYER);
    if (ST12 && (SLR12_LAYER + 1 >= LAYER_HI || (TRUNK23 && SLR23_LAYER == SLR12_LAYER + 1)))
      $error("decoder_top: straddled layer %0d needs a next layer in SLR2", SLR12_LAYER);
    if (ST23 && SLR23_LAYER + 1 >= LAYER_HI)
      $error("decoder_top: straddled layer %0d needs a next layer in SLR3", SLR23_LAYER);
  end

  logic [CTRL_XW-1:0] mk_d [L];               // aligned markers of each layer

  genvar k;

  generate
    for (k = LAYER_LO; k < LAYER_HI; k++) begin : g_conv
      // Layers SLR01_LAYER+ consume data after the explicit TX->RX->distribution boundary.
      // A straddled layer moves its boundary's three cycles after itself and
      // adds INTERLAYER_PIPE more (conv_layer XPIPE).
      localparam int SLR_DLY = ((k >= SLR01_LAYER + ST01) ? 3 : 0) +
                               ((TRUNK12 && k >= SLR12_LAYER + ST12) ? 3 : 0) +
                               ((TRUNK23 && k >= SLR23_LAYER + ST23) ? 3 : 0) +
                               ((ST01 && k > SLR01_LAYER) ? INTERLAYER_PIPE : 0) +
                               ((ST12 && k > SLR12_LAYER) ? INTERLAYER_PIPE : 0) +
                               ((ST23 && k > SLR23_LAYER) ? INTERLAYER_PIPE : 0);
      localparam int DLY = 1 + trunk_lat(k) + SLR_DLY;   // the embedding takes one cycle
      // The first layer of part b takes its markers from the link,
      // LINK_X + 1 cycles ahead of the data (link_mk_rx): its chain is
      // LINK_X cycles.
      localparam bit LINK = (k == LAYER_LO && k > 0);
      localparam bit CROSS01 = (CTRL_CROSS && k == SLR01_LAYER + ST01);
      localparam bit CROSS12 = (TRUNK12 && k == SLR12_LAYER + ST12);
      localparam bit CROSS23 = (TRUNK23 && k == SLR23_LAYER + ST23);
      // This layer straddles a boundary (conv_layer STRADDLE: 1, 2 or 3).
      localparam int STRADDLE = (ST01 && k == SLR01_LAYER) ? 1 :
                                (ST12 && k == SLR12_LAYER) ? 2 :
                                (ST23 && k == SLR23_LAYER) ? 3 : 0;
      // A site-straddled layer keeps the back of site 0 in the front SLR.
      localparam int SITE_SPLIT = (STRADDLE != 0 && ((SITE_STRADDLE_MASK >> k) & 1) != 0) ? 1 : 0;
      // The layer after a straddled one waits its XPIPE extra cycles.
      localparam bit AFTER_ST = (ST01 && k == SLR01_LAYER + 1) ||
                                (ST12 && k == SLR12_LAYER + 1) ||
                                (ST23 && k == SLR23_LAYER + 1);
      // Layer 0 delays the controller's markers to DLY - 1. Every later layer
      // delays the previous layer's aligned markers by layer_lat(k-1) - 1; a
      // crossing adds its three registers after the chain.
      localparam int CHAIN_DLY = LINK ? LINK_X : (k == 0) ? (DLY - 1) :
                                 (layer_lat(k-1) - 1 + (AFTER_ST ? INTERLAYER_PIPE : 0));
      // An SLR boundary pipe follows this layer.
      localparam bit BPIPE = (k == SLR01_LAYER - 1 && (WHOLE || CTRL_CROSS) && !ST01) ||
                             (TRUNK12 && k == SLR12_LAYER - 1 && !ST12) ||
                             (TRUNK23 && k == SLR23_LAYER - 1 && !ST23);
      initial if (CHAIN_DLY < 0)
        $error("decoder_top: layer %0d has a marker chain of %0d cycles", k, CHAIN_DLY);

      logic [CTRL_XW-1:0] mk_src, mk_pre;
      if (k == 0) begin : g_src_ctrl
        assign mk_src = {pd_ctrl, ss_ctrl, fs_ctrl, logic'(st_ctrl)};
      end else if (LINK) begin : g_src_link
        assign mk_src = link_mk_rx;
      end else begin : g_src_prev
        assign mk_src = mk_d[k-1];
      end

      // The marker chain of the layer (u_mk): CHAIN_DLY cycles, then the SLR
      // crossing (CROSS01/12/23) where the layer opens an SLR.
      // fse_tb_x, sse_tb_x: frame_start_early and stream_start_early, one
      // copy per temporal-buffer bank of the layer (conv_layer TB_EARLY_IN).
      // With EXTRA_COPIES the copies are registers of u_mk (fse_tb_dist,
      // sse_tb_dist), NBM_D of them, each serving 4 neighbouring banks: at a
      // crossing they load from the RX register; on the
      // first layer of part b they load from the link markers, at the timing
      // of the chain. Otherwise (TB_EARLY_IN 0) conv_layer takes the banks'
      // markers from frame_start_early and stream_start_early and does not
      // read fse_tb_x, sse_tb_x.
      localparam int CROSS = CROSS01 ? 1 : CROSS12 ? 2 : CROSS23 ? 3 : 0;
      localparam bit LINK_TAPS = LINK && LINK_X > 0 && CROSS == 0;
      localparam int TAPS = (EXTRA_COPIES && CROSS != 0) || LINK_TAPS ? NBM_D : 0;
      logic [(TAPS > 0 ? TAPS : 1)-1:0] fse_tap, sse_tap;
      marker_chain #(.W(CTRL_XW), .DELAY(CHAIN_DLY), .CROSS(CROSS), .TAPS(TAPS),
                     .TAP_FROM_IN(LINK_TAPS), .FS_BIT(1), .SS_BIT(2)) u_mk (
        .clk(clk), .din(mk_src), .dout(mk_pre), .fse_tap(fse_tap), .sse_tap(sse_tap));
      logic [NBK_D-1:0] fse_tb_x, sse_tb_x;
      if (TAPS > 0) begin : g_tap
        for (genvar b = 0; b < NBK_D; b++) begin : g_tbx
          assign fse_tb_x[b] = fse_tap[b / 4];
          assign sse_tb_x[b] = sse_tap[b / 4];
        end
      end else begin : g_no_tap
        assign fse_tb_x = '0;
        assign sse_tb_x = '0;
      end

      logic st_pre, fs_pre, ss_pre, pd_pre;
      assign {pd_pre, ss_pre, fs_pre, st_pre} = mk_pre;
      (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic st_d, fs_d, ss_d, pd_d;

      // The chain ends one cycle early, and a sink register beside the layer
      // input restores that cycle. fs_pre is also the one-cycle-early round
      // pulse that rebases the BRAM address register.
      always_ff @(posedge clk) begin
        st_d <= st_pre;
        fs_d <= fs_pre;
        ss_d <= ss_pre;
        pd_d <= pd_pre;
      end
      assign mk_d[k] = {pd_d, ss_d, fs_d, st_d};

      conv_layer #(.BLOCK_IDX(k),
                   .V(V), .GRIDW(GRIDW), .P(P),
                   .STRADDLE(STRADDLE), .XPIPE(INTERLAYER_PIPE), .SITE_SPLIT(SITE_SPLIT),
                   .EXTRA_COPIES(EXTRA_COPIES),
                   .TB_EARLY_IN(TAPS > 0),
                   .VALID_TB_IN(EXTRA_COPIES),
                   // conv_layer g_relaxed at the layers of PARAM_RELAXED_RESID_MASK.
                   .PRESERVE_RESID_ENDPOINT(((PARAM_RELAXED_RESID_MASK >> k) & 1) == 0)) u_cv (.clk(clk),
                                                                                          .rst_n(rst_n), 
                                                                                          .valid_in(cv[k]),
                                                                                          .site_type(site_type_e'(st_d)), 
                                                                                          .frame_start(fs_d),
                                                                                          .frame_start_early(fs_pre),
                                                                                          .stream_start(ss_d),
                                                                                          .stream_start_early(ss_pre),
                                                                                          .pad(pd_d),
                                                                                          .pad_early(pd_pre),
                                                                                          .fse_tb_in(fse_tb_x),
                                                                                          .sse_tb_in(sse_tb_x),
                                                                                          .valid_tb_in(cvt[k]),
                                                                                          .pixel_in(pix[k]), 
                                                                                          .pixel_out(conv_pix[k]),
                                                                                          .valid_out(conv_v[k])
                                                                                        );

      // INTERLAYER_PIPE register stages after the layer output: no
      // DONT_TOUCH, SRL extraction off. layer_lat includes them.
      // ILP_POST: the stages of a layer before an SLR boundary pipe sit
      // after the pipe, in the next layer's SLR; the layer output then feeds
      // the TX register directly. The latency is the same.
      localparam bit ILP_POST = BPIPE && ILP_AFTER_CROSSING && INTERLAYER_PIPE > 0;
      initial if (ILP_POST && EXTRA_COPIES)
        $error("decoder_top: ILP_AFTER_CROSSING does not combine with EXTRA_COPIES");
      logic [P*PIX_W-1:0] ilp_in_pix, out_pix, pipe_in_pix, bnd_pix;
      logic ilp_in_v, out_v, pipe_in_v, bnd_v;
      assign ilp_in_pix = ILP_POST ? bnd_pix : conv_pix[k];
      assign ilp_in_v = ILP_POST ? bnd_v : conv_v[k];
      assign pipe_in_pix = ILP_POST ? conv_pix[k] : out_pix;
      assign pipe_in_v = ILP_POST ? conv_v[k] : out_v;
      if (INTERLAYER_PIPE > 0) begin : g_ilp
        stream_pipe #(.W(P*PIX_W), .DEPTH(INTERLAYER_PIPE), .KEEP_MASK(0)) u_ilp (
          .clk(clk), .rst_n(rst_n), .in_valid(ilp_in_v), .in_data(ilp_in_pix), .in_meta(1'b0),
          .out_valid(out_v), .out_data(out_pix), .out_meta(), .stage_valid());
      end else begin : g_no_ilp
        assign out_pix = ilp_in_pix;
        assign out_v = ilp_in_v;
      end

      // SLR crossings: stream_pipe stages TX (0), RX (1) and distribution
      // (2), each DONT_TOUCH + KEEP, keep_hierarchy on the instance. TX and
      // RX each have fanout one.
      logic cv_rx;                            // the boundary pipe's RX valid
      if (k == SLR01_LAYER - 1 && (WHOLE || CTRL_CROSS) && !ST01) begin : g_slr01
        logic [2:0] sv;
        (* keep_hierarchy = "yes" *)
        stream_pipe #(.W(P*PIX_W), .DEPTH(3), .KEEP_MASK(7)) u_pipe (
          .clk(clk), .rst_n(rst_n), .in_valid(pipe_in_v), .in_data(pipe_in_pix), .in_meta(1'b0),
          .out_valid(bnd_v), .out_data(bnd_pix), .out_meta(), .stage_valid(sv));
        assign cv_rx = sv[1];
      end else if (TRUNK12 && k == SLR12_LAYER - 1 && !ST12) begin : g_slr12
        logic [2:0] sv;
        (* keep_hierarchy = "yes" *)
        stream_pipe #(.W(P*PIX_W), .DEPTH(3), .KEEP_MASK(7)) u_pipe (
          .clk(clk), .rst_n(rst_n), .in_valid(pipe_in_v), .in_data(pipe_in_pix), .in_meta(1'b0),
          .out_valid(bnd_v), .out_data(bnd_pix), .out_meta(), .stage_valid(sv));
        assign cv_rx = sv[1];
      end else if (TRUNK23 && k == SLR23_LAYER - 1 && !ST23) begin : g_slr23
        logic [2:0] sv;
        (* keep_hierarchy = "yes" *)
        stream_pipe #(.W(P*PIX_W), .DEPTH(3), .KEEP_MASK(7)) u_pipe (
          .clk(clk), .rst_n(rst_n), .in_valid(pipe_in_v), .in_data(pipe_in_pix), .in_meta(1'b0),
          .out_valid(bnd_v), .out_data(bnd_pix), .out_meta(), .stage_valid(sv));
        assign cv_rx = sv[1];
      end else begin : g_no_slr_boundary
        assign bnd_pix = pipe_in_pix;
        assign bnd_v = pipe_in_v;
        assign cv_rx = 1'b0;
      end
      assign pix[k+1] = ILP_POST ? out_pix : bnd_pix;
      assign cv[k+1] = ILP_POST ? out_v : bnd_v;
      // EXTRA_COPIES: after a boundary pipe, the next
      // layer's temporal-buffer valids come from NBM_D + 1 copies of the RX
      // valid (valid_tb_dist, one per 4 banks and one for layer_valid_tb_q),
      // as the distribution valid.
      if (EXTRA_COPIES && BPIPE) begin : g_vtb
        (* DONT_TOUCH = "TRUE" *) logic [NBM_D:0] valid_tb_dist;
        always_ff @(posedge clk)
          if (!rst_n) valid_tb_dist <= '0;
          else valid_tb_dist <= {(NBM_D+1){cv_rx}};
        for (genvar b = 0; b < NBK_D; b++) begin : g_b
          assign cvt[k+1][b] = valid_tb_dist[b / 4];
        end
        assign cvt[k+1][NBK_D] = valid_tb_dist[NBM_D];
      end else begin : g_no_vtb
        assign cvt[k+1] = {(NBK_D+1){cv[k+1]}};
      end

    end

  endgenerate

  // The head and the tail (whole decoder, part b), or the link to part b
  // (part a). The head sum and the tail nets stay at the top for the probes.
  localparam int SUM_W = 16;
  logic [H*SUM_W-1:0] pooled;
  logic pv;
  logic [H*32-1:0] xf;
  logic fv;
  logic [PARAM_GRU_HIDDEN*32-1:0] hs;
  logic rv;
  logic [31:0] lg;
  logic dec, ov;
  if (LAYER_HI < L) begin : g_link_out
    // The link to part b: the markers of layer LAYER_HI are the aligned
    // markers of the last layer, delayed layer_lat(LAYER_HI-1) - 1 cycles to one cycle
    // ahead of its output, and a register that aligns them with it. A TX
    // register before link_out holds the word.
    logic [CTRL_XW-1:0] link_mk_chain;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [CTRL_XW-1:0] mk_aligned, tx_mark_q;
    for (genvar b = 0; b < CTRL_XW; b++) begin : g_mk
      (* DONT_TOUCH = "TRUE", KEEP_HIERARCHY = "TRUE" *)
      delay_line #(.WIDTH(1), .DELAY(layer_lat(LAYER_HI-1) - 1), .PRESERVE(1'b1)) u_dly
        (.clk(clk), .din(mk_d[LAYER_HI-1][b]), .dout(link_mk_chain[b]));
    end
    always_ff @(posedge clk) begin
      mk_aligned <= link_mk_chain;
      tx_mark_q <= mk_aligned;
    end
    // The TX stage of the word and the valid (u_link_tx), DONT_TOUCH + KEEP.
    stream_pipe #(.W(P*PIX_W), .DEPTH(1), .KEEP_MASK(1)) u_link_tx (
      .clk(clk), .rst_n(rst_n), .in_valid(cv[LAYER_HI]), .in_data(pix[LAYER_HI]), .in_meta(1'b0),
      .out_valid(link_out_valid), .out_data(link_out_data), .out_meta(), .stage_valid());
    assign link_out_mark = tx_mark_q;
    // Part a has no head or tail.
    assign decision = 1'b0;
    assign decision_valid = 1'b0;
    assign {pooled, pv, xf, fv, hs, rv, lg, dec, ov} = '0;
  end else begin : g_head
    assign link_out_valid = 1'b0;
    assign link_out_data = '0;
    assign link_out_mark = '0;
    // Check-to-data head: per-site -> per-round. The head and the FP32 tail sit
    // in the last SLR. Without trunk layers in SLR2, the trunk output and the
    // shot marker cross into SLR2 here.
    logic [P*PIX_W-1:0] head_pix;
    logic head_v;
    logic pool_stream_pre, pool_stream_aligned, head_stream;
    logic pool_pad_pre, pool_pad_aligned, head_pad;
    // The head markers follow the last layer: its aligned markers, delayed
    // layer_lat(L-1) - 1 cycles, and a final register beside the head (or beside the
    // SLR12 crossing when the head sits alone in SLR2).
    (* DONT_TOUCH = "TRUE", KEEP_HIERARCHY = "TRUE" *)
    delay_line #(.WIDTH(1), .DELAY(layer_lat(L-1) - 1), .PRESERVE(1'b1)) u_pool_ssd
      (.clk(clk), .din(mk_d[L-1][2]), .dout(pool_stream_pre));
    (* DONT_TOUCH = "TRUE", KEEP_HIERARCHY = "TRUE" *)
    delay_line #(.WIDTH(1), .DELAY(layer_lat(L-1) - 1), .PRESERVE(1'b1)) u_pool_pdd
      (.clk(clk), .din(mk_d[L-1][3]), .dout(pool_pad_pre));

    always_ff @(posedge clk) begin
      pool_stream_aligned <= pool_stream_pre;
      pool_pad_aligned <= pool_pad_pre;
    end

    // The whole decoder puts the head in SLR2 behind this crossing when SLR2
    // holds no trunk layer. Part b puts it behind this crossing when
    // HEAD_SLR is after the SLR of its last layer.
    localparam bit HEAD_CROSS = (LAYER_LO > 0) ? (HEAD_SLR > LAST_SLR) : !TRUNK12;
    // The head may sit alone only in SLR2, behind the SLR1 -> SLR2 crossing.
    initial if (LAYER_LO > 0 && (HEAD_SLR < LAST_SLR || (HEAD_CROSS && (LAST_SLR != 1 || HEAD_SLR != 2))))
      $error("decoder_top: HEAD_SLR %0d with the last layer in SLR%0d", HEAD_SLR, LAST_SLR);
    if (HEAD_CROSS) begin : g_slr12
      logic [P*PIX_W+1:0] payload_in, payload_out;
      assign payload_in = {pool_pad_aligned, pool_stream_aligned, pix[L]};

      (* keep_hierarchy = "yes" *)
      stream_pipe #(.W(P*PIX_W+2), .DEPTH(3), .KEEP_MASK(7)) u_pipe (
        .clk(clk), .rst_n(rst_n), .in_valid(cv[L]), .in_data(payload_in), .in_meta(1'b0),
        .out_valid(head_v), .out_data(payload_out), .out_meta(), .stage_valid());
      assign head_pix = payload_out[P*PIX_W-1:0];
      assign head_stream = payload_out[P*PIX_W];
      assign head_pad = payload_out[P*PIX_W+1];
    end else begin : g_no_slr12
      assign head_pix = pix[L];
      assign head_v = cv[L];
      assign head_stream = pool_stream_aligned;
      assign head_pad = pool_pad_aligned;
    end

    logic pooled_stream;

    data_head #(.GRIDW(GRIDW), .SUM_W(SUM_W), .ROUND_OFFSET(L), .P(P), .EXTRA_COPIES(EXTRA_COPIES)) u_head (
      .clk(clk), .rst_n(rst_n),
      .valid_in(head_v), .stream_start(head_stream), .pad(head_pad), .din(head_pix),
      .sum_out(pooled), .stream_start_out(pooled_stream), .valid_out(pv)
    );

    // FP32 tail: integer sum -> fp32 dequant (dtype boundary) -> Linear + leaky ReLU
    // and one GRU step per round -> linear readout. The dequant and readout
    // DSPFP32 lanes come from cascade.fpga.gen.surface (0: one lane per channel or product).
    fp32_tail #(.IN(H), .SUM_W(SUM_W), .HID(PARAM_GRU_HIDDEN),
                .DEQ_LANES(PARAM_TAIL_DEQ_LANES), .RO_LANES(PARAM_TAIL_RO_LANES),
                .FOLD_GATES(GRU_FOLD_GATES), .P_ENGINES(PARAM_TAIL_P_ENGINES),
                .H_LANES(PARAM_TAIL_H_LANES), .ELEM_FUSE(PARAM_TAIL_FAST_LOOP != 0),
                .LUT_FAST(PARAM_TAIL_FAST_LOOP != 0), .ROUND_CYCLES(ROUND_CYCLES),
                .CTRL_COPIES(1'b1), .IH_FOLD(PARAM_TAIL_IH_FOLD != 0),
                .IH_ON_P(PARAM_TAIL_IH_ON_P != 0), .OPND_REG(PARAM_TAIL_OPND_REG != 0)) u_tail (
      .clk(clk), .rst_n(rst_n), .valid_in(pv), .stream_start(pooled_stream),
      .din(pooled), .scale(DEQUANT_SCALE), .xf(xf), .fv(fv), .h(hs), .h_valid(rv),
      .logit(lg), .decision(dec), .valid_out(ov));

    assign decision = dec;
    assign decision_valid = ov;
  end

endmodule
