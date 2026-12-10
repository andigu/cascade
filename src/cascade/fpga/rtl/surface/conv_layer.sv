
// conv_layer.sv — one surface trunk layer: input masks, temporal buffer,
// window, depthwise, Monarch stage, and post-norm residual. The valid and the
// site type travel beside the data with matched latency (delay_line).
//
// Time taps are centered: output round t uses input rounds t-1, t, t+1 and
// the residual of round t. The layer computes it when round t+1 arrives, so
// its output stream lags its input stream by one round. The first output
// round of a shot is a pre-roll with no meaning, and the input needs one
// zero round after the last one. The layer therefore zeroes every input round
// outside the shot's real range: the ROUND_OFFSET rounds after each
// stream_start (the upstream layers' pre-roll) and the pad (flush) rounds,
// delayed by the same ROUND_OFFSET.
//
// With P sites per clock (P = 2), the stream word holds P sites of a row,
// site p at [p*PIX_W +: PIX_W]. The temporal buffer, the line buffers, the
// skip FIFO, and the input mask handle whole words. The depthwise conv, the
// Monarch stage, and the post-norm have one copy per site; copy p > 0 sits
// in g_site[p]. Site p has the type of site 0 when p is even, the other
// type when p is odd.
//
// STRADDLE > 0 splits the layer across an SLR boundary (decoder_top,
// surface_pkg STRADDLE_MASK). The front (input masks, temporal buffer,
// window, depthwise, skip FIFO) sits in SLR STRADDLE - 1. The back (Monarch,
// residual endpoint, post-norm) sits in SLR STRADDLE. The depthwise output
// and the skip FIFO output pass XPIPE register stages and then one
// stream_pipe of 3 DONT_TOUCH + KEEP stages (TX, RX, distribution). Its block is named g_slr01,
// g_slr12 or g_slr23, as the layer-boundary crossings in decoder_top, so the
// floorplan and the checks find it. Both paths gain XPIPE + 3 cycles; the
// skip FIFO keeps its depth.
//
// SITE_SPLIT S > 0 (with STRADDLE > 0, surface_pkg SITE_STRADDLE_MASK) is
// a site straddle: the backs of sites 0 to S - 1 (Monarch, post-norm, residual
// endpoint banks) stay in the front SLR, and only the backs of sites S to
// P - 1 sit in SLR STRADDLE. The crossing then carries the depthwise and skip
// words of sites S to P - 1, and the post-norm output of sites 0 to S - 1:
// (2P - S) x PIX_W bits and the valid, in the same XPIPE stages and
// crossing pipe. Every site gains the same XPIPE + 3 cycles: the crossed
// sites before their Monarch stage, the others after their post-norm. The
// sites that stay take their residual from the skip FIFO directly. The layer
// latency equals that of STRADDLE alone.

(* keep_hierarchy = "yes" *)
module conv_layer import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int BLOCK_IDX = 0,                // the block of the generated constants and cores
  parameter int V = V_SITES,
  parameter int GRIDW = GRID_W,
  // 1: the residual bank registers carry DONT_TOUCH and stay a timing
  // endpoint before the post-norm DSP58s (g_preserved). 0: synthesis may
  // absorb them into the DSP58 input registers (g_relaxed).
  parameter bit PRESERVE_RESID_ENDPOINT = 1'b1,
  parameter int ROUND_OFFSET = BLOCK_IDX,     // rounds of upstream pre-roll
  parameter int P = 1,                        // sites per valid cycle
  parameter int STRADDLE = 0,                 // 0: one SLR; 1 to 3: back in this SLR, front in the one before
  parameter int XPIPE = 0,                    // register stages before the straddle crossing
  parameter int SITE_SPLIT = 0,               // STRADDLE > 0: sites whose back stays in the front SLR
  parameter bit TB_EARLY_IN = 1'b0,           // per-bank early markers from fse_tb_in, sse_tb_in
  parameter bit VALID_TB_IN = 1'b0,           // temporal-buffer valids from valid_tb_in
  // The extra control copies of a part with a link input (decoder_top
  // EXTRA_COPIES): the line_buffer and depthwise_conv copies, per-bank
  // stream_start copies and round history, early site-type copies (ST_PRE),
  // the frame-start copy per line-buffer lane (fs_wa_l) and the site-type
  // root (line_buffer st_rt_q).
  parameter bit EXTRA_COPIES = 1'b0
)(
  input  logic             clk,
  input  logic             rst_n,
  input  logic             valid_in,
  input  site_type_e       site_type,
  input  logic             frame_start,
  input  logic             frame_start_early,
  input  logic stream_start,
  input  logic stream_start_early,
  input  logic             pad,             // site of a flush round (round_ctrl)
  input  logic             pad_early,       // pad one cycle early
  // TB_EARLY_IN: copies of frame_start_early and stream_start_early, one per
  // temporal-buffer bank (decoder_top, at an SLR crossing).
  input  logic [(P*PIX_W+63)/64-1:0] fse_tb_in,
  input  logic [(P*PIX_W+63)/64-1:0] sse_tb_in,
  // VALID_TB_IN: copies of valid_in (decoder_top, after an SLR boundary
  // pipe). Bit b drives bank b, the top bit layer_valid_tb_q and wa_valid_q.
  input  logic [(P*PIX_W+63)/64:0] valid_tb_in,
  input  logic [P*PIX_W-1:0] pixel_in,      // INT8 residual stream in
  output logic [P*PIX_W-1:0] pixel_out,     // INT8 residual stream out
  output logic             valid_out
);

  // Each layer's Monarch stage has its own latency, monarch_core_lat
  // (decoder_params_pkg): both cores and the expand requant. surface_pkg
  // layer_lat follows it per layer. The instance takes the core part as E_LAT
  // and C_LAT 0.
  localparam int MONO_EC_LAT = monarch_core_lat(BLOCK_IDX) - SHIFT_REQUANT_LAT;
  localparam int MONO_LAT = monarch_core_lat(BLOCK_IDX);

  // The centered spatial stencil is a line buffer with GRIDW+1 cycles of
  // lookahead; the latency before the Monarch stage is 22 + GRIDW. With P
  // sites per clock the line buffer looks GRIDW/P words ahead.

  localparam int PW = P * PIX_W;              // bits per stream word
  // A straddled layer adds XPIPE stages and the three crossing registers
  // between the depthwise and the Monarch stage, and as many on the skip path.
  localparam int XLAT = (STRADDLE != 0) ? XPIPE + 3 : 0;
  localparam int PRE_MONARCH_LAT = 22 + GRIDW / P + XLAT;
  localparam int LAT_MAIN = PRE_MONARCH_LAT + MONO_LAT;
  localparam int SKIP_DEPTH_FROM_INGRESS = LAT_MAIN - 1;
  // Control lanes of the line buffers: LB_VALID_LANES (decoder_params_pkg).
  localparam int WA_VALID_LANES = 3*LB_VALID_LANES;

  // The residual of output round t is input round t, one round before the
  // round being received. The temporal buffer already holds that round, so
  // the skip path starts from its t-1 slice.

  // ---- control sources ----------------------------------------------------------
  // c_* are the shared markers and valid, pix_* the per-bank markers of the
  // input mask, and tb_* those of the temporal-buffer banks. tb_ss and tb_sse
  // are one cycle later, as layer_stream_start_q. All come from the ports.
  localparam int NBK = (PW + 63) / 64;
  logic c_fs, c_fse, c_ss, c_sse, c_valid;
  site_type_e c_st;
  logic [NBK-1:0] pix_fse, pix_sse, pix_pde, pix_ss, pix_pd;
  logic [NBK-1:0] tb_fse, tb_fs, tb_valid, tb_ss, tb_sse;
  // The input masks of layer_pixel_q (mask_pix) and layer_tbpix_q (mask_tb):
  // one register per 64-bit bank.
  logic [NBK-1:0] mask_pix, mask_tb;

  // ---- input round masking ----------------------------------------------------
  // After the first site of round u, real_q[j] says whether round u-j was a
  // real (not flush) round at the embedding; rounds before stream_start are
  // not. This layer's input round is real if the embedding round
  // ROUND_OFFSET rounds earlier was. Each bank of MASK_BW pixel bits keeps
  // its own copy of this state.
  localparam int MASK_BW = 64;
  localparam int MASK_BANKS = (PW + MASK_BW - 1) / MASK_BW;
  (* DONT_TOUCH = "TRUE" *) logic [ROUND_OFFSET:0] real_q [MASK_BANKS];
  // The round_real of the next cycle, registered from the one-cycle-early
  // markers. The input mask takes it straight from this register.
  (* DONT_TOUCH = "TRUE" *) logic [MASK_BANKS-1:0] round_real_r;
  // Each bank has its own copy of frame_start, loaded from
  // frame_start_early. The copy drives the ROUND_OFFSET + 1 enable pins of
  // the bank's real_q. A frame start is always a valid site, so the enable
  // needs no valid_in.
  (* DONT_TOUCH = "TRUE" *) logic [MASK_BANKS-1:0] real_en_q;

  for (genvar mb = 0; mb < MASK_BANKS; mb++) begin : g_round_real
    logic [ROUND_OFFSET:0] real_next;
    always_comb begin
      real_next[0] = !pix_pd[mb];
      for (int j = 1; j <= ROUND_OFFSET; j++)
        real_next[j] = !pix_ss[mb] && real_q[mb][j-1];
    end
    // real_q cannot change in the cycle before a frame start (V > 1), so
    // real_q here is the value the frame start will see.
    logic [ROUND_OFFSET:0] real_next_early;
    always_comb begin
      real_next_early[0] = !pix_pde[mb];
      for (int j = 1; j <= ROUND_OFFSET; j++)
        real_next_early[j] = !pix_sse[mb] && real_q[mb][j-1];
    end

    // round_real_r loads at each early frame start and holds between them.
    // The frame start reloads the same value (pad and stream_start are the
    // early markers one cycle later), so the hold replaces that reload.
    always_ff @(posedge clk)
      if (!rst_n)
        round_real_r[mb] <= 1'b0;
      else if (pix_fse[mb])
        round_real_r[mb] <= real_next_early[ROUND_OFFSET];

    assign mask_pix[mb] = round_real_r[mb];

    always_ff @(posedge clk)
      if (!rst_n) begin
        real_en_q[mb] <= 1'b0;
        real_q[mb] <= '0;
      end else begin
        real_en_q[mb] <= pix_fse[mb];
        if (real_en_q[mb])
          real_q[mb] <= real_next;
      end
  end

  initial begin
    if (BLOCK_IDX < 0 || BLOCK_IDX >= PARAM_NUM_LAYERS)
      $error("conv_layer BLOCK_IDX is outside decoder parameter table");
  end

  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [PW-1:0] layer_pixel_q;
  // layer_tbpix_q is a copy of layer_pixel_q for the temporal buffer.
  // layer_pixel_q drives only the live delay line (u_live).
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [PW-1:0] layer_tbpix_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic layer_valid_tb_q;
  (* DONT_TOUCH = "TRUE" *) logic wa_valid_q;            // layer_valid_tb_q for tb_valid_g
  localparam int TB_BANKS = (PW + 63) / 64;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [TB_BANKS-1:0] layer_valid_tb_bank_q;
  // A second per-bank valid copy drives only that bank's address counter
  // (temporal_buffer valid_addr_bank). The other bank copy drives the write
  // and read-pipe enables.
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [TB_BANKS-1:0] tbaddr_valid_bank_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [TB_BANKS-1:0] layer_fs_tb_bank_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [TB_BANKS-1:0] layer_fse_tb_bank_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) site_type_e layer_site_type_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic layer_frame_start_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic layer_frame_start_early_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic layer_stream_start_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic layer_stream_start_early_q;

  initial begin
    if (MASK_BANKS != NBK || TB_BANKS != NBK)
      $error("conv_layer: mask and temporal-buffer banks must be the 64-bit banks");
  end

  assign c_fs = frame_start;
  assign c_fse = frame_start_early;
  assign c_ss = stream_start;
  assign c_sse = stream_start_early;
  assign c_st = site_type;
  assign c_valid = VALID_TB_IN ? valid_tb_in[NBK] : valid_in;
  assign pix_fse = {NBK{frame_start_early}};
  assign pix_sse = {NBK{stream_start_early}};
  assign pix_pde = {NBK{pad_early}};
  assign pix_ss = {NBK{stream_start}};
  assign pix_pd = {NBK{pad}};
  // At an SLR crossing (TB_EARLY_IN) the temporal-buffer banks take their
  // early markers from per-bank copies at the crossing.
  assign tb_fse = TB_EARLY_IN ? fse_tb_in : {NBK{frame_start_early}};
  assign tb_fs = {NBK{frame_start}};
  // After an SLR boundary pipe (VALID_TB_IN) the temporal-buffer valids
  // come from copies at the boundary's RX register.
  assign tb_valid = VALID_TB_IN ? valid_tb_in[NBK-1:0] : {NBK{valid_in}};
`ifndef SYNTHESIS
  always @(posedge clk)
    if (VALID_TB_IN && rst_n && valid_tb_in !== {(NBK+1){valid_in}})
      $error("conv_layer: valid_tb_in does not match valid_in");
`endif
  // With EXTRA_COPIES each temporal-buffer bank has its own stream_start copies:
  // tb_sse_q equals layer_stream_start_early_q, and tb_ss_q
  // layer_stream_start_q. They feed the bank's own round history
  // (temporal_buffer BANK_HIST). Without EXTRA_COPIES tb_sse_q and tb_ss_q
  // are unused.
  (* DONT_TOUCH = EXTRA_COPIES ? "TRUE" : "FALSE" *) logic [NBK-1:0] tb_sse_q, tb_ss_q;
  always_ff @(posedge clk) begin
    if (EXTRA_COPIES) begin
      tb_sse_q <= TB_EARLY_IN ? sse_tb_in : {NBK{stream_start_early}};
      tb_ss_q <= tb_sse_q;
    end
  end
  assign tb_ss = EXTRA_COPIES ? tb_ss_q : {NBK{layer_stream_start_q}};
  assign tb_sse = EXTRA_COPIES ? tb_sse_q : {NBK{layer_stream_start_early_q}};
`ifndef SYNTHESIS
  always @(posedge clk)
    if (EXTRA_COPIES && rst_n && (tb_sse_q !== {NBK{layer_stream_start_early_q}} ||
                                tb_ss_q !== {NBK{layer_stream_start_q}} ||
                                tb_fse !== {NBK{frame_start_early}}))
      $error("conv_layer: per-bank temporal-buffer markers do not match");
`endif
  assign mask_tb = mask_pix;

  always_ff @(posedge clk) begin
    for (int mb = 0; mb < MASK_BANKS; mb++)
      for (int k = mb * MASK_BW; k < (mb + 1) * MASK_BW && k < PW; k++)
      begin
        layer_pixel_q[k] <= mask_pix[k / MASK_BW] && pixel_in[k];
        layer_tbpix_q[k] <= mask_tb[k / MASK_BW] && pixel_in[k];
      end
    layer_site_type_q <= c_st;
    layer_frame_start_q <= c_fs;
    layer_frame_start_early_q <= c_fse;
    layer_fs_tb_bank_q <= tb_fs;
    layer_fse_tb_bank_q <= tb_fse;
    layer_stream_start_q <= c_ss;
    layer_stream_start_early_q <= c_sse;
    if (!rst_n) begin
      layer_valid_tb_q <= 1'b0;
      wa_valid_q <= 1'b0;
      layer_valid_tb_bank_q <= '0;
      tbaddr_valid_bank_q <= '0;
    end else begin
      layer_valid_tb_q <= c_valid;
      wa_valid_q <= c_valid;
      layer_valid_tb_bank_q <= tb_valid;
      tbaddr_valid_bank_q <= tb_valid;
    end
  end

  // ---- temporal state ----
  // The temporal slices (and the live slice with them) reach the window
  // TM1_LAT cycles after layer_pixel_q: the BRAM read, then the mask register.
  localparam int TM1_LAT = 2;
  logic [PW-1:0] s_t_pre, s_t, s_tm1, s_tm2;
  logic [PW-1:0] s_tm1_safe, s_tm2_safe;
  logic [LB_VALID_LANES-1:0] tm1_valid, tm2_valid;
  logic v_tb;

  temporal_buffer #(.V(V / P), .VALID_LANES(LB_VALID_LANES), .DW(PW),
                    .BANK_HIST(EXTRA_COPIES)) u_tb (.clk(clk), 
                                 .rst_n(rst_n), 
                                 .valid_in(layer_valid_tb_q),
                                 .valid_in_bank(layer_valid_tb_bank_q),
                                 .valid_addr_bank(tbaddr_valid_bank_q),
                                 .frame_start_bank(layer_fs_tb_bank_q),
                                 .frame_start_early_bank(layer_fse_tb_bank_q),
                                 .frame_start(layer_frame_start_q),
                                 .frame_start_early(layer_frame_start_early_q),
                                 .stream_start(layer_stream_start_q),
                                 .stream_start_early(layer_stream_start_early_q),
                                 .stream_start_bank(tb_ss),
                                 .stream_start_early_bank(tb_sse),
                                 .pixel_in(layer_tbpix_q),
                                 .slice_tm1(s_tm1), 
                                 .slice_tm2(s_tm2), 
                                 .slice_tm1_valid(tm1_valid),
                                 .slice_tm2_valid(tm2_valid),
                                 .valid_out(v_tb)
                                );

  delay_line #(.WIDTH(PW), 
               .DELAY(TM1_LAT - 1)) u_live (.clk(clk),
                                  .din(layer_pixel_q),
                                  .dout(s_t_pre)
              );

  // The mask register: the temporal slices with stale rounds zeroed.
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [PW-1:0] temporal_live_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [PW-1:0] temporal_tm1_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [PW-1:0] temporal_tm2_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [WA_VALID_LANES-1:0] temporal_valid_q;

  // tb_valid_g holds one copy of v_tb per group of 4 lanes, loaded from
  // wa_valid_q, a copy of layer_valid_tb_q.
  localparam int NVG = (WA_VALID_LANES + 3) / 4;
  (* DONT_TOUCH = "TRUE" *) logic [NVG-1:0] tb_valid_g;
  always_ff @(posedge clk) begin
    temporal_live_q <= s_t_pre;
    if (!rst_n) begin
      tb_valid_g <= '0;
      temporal_valid_q <= '0;
    end else begin
      tb_valid_g <= {NVG{wa_valid_q}};
      for (int l = 0; l < WA_VALID_LANES; l++) temporal_valid_q[l] <= tb_valid_g[l / 4];
    end
  end

  localparam int TEMPORAL_LANE_W = PW / LB_VALID_LANES;

  for (genvar mask_lane = 0; mask_lane < LB_VALID_LANES; mask_lane++) begin : g_temporal_mask

    localparam int MASK_LO = mask_lane*TEMPORAL_LANE_W;

    always_ff @(posedge clk) begin
      temporal_tm1_q[MASK_LO +: TEMPORAL_LANE_W] <=
        s_tm1[MASK_LO +: TEMPORAL_LANE_W] &
        {TEMPORAL_LANE_W{tm1_valid[mask_lane]}};
      temporal_tm2_q[MASK_LO +: TEMPORAL_LANE_W] <=
        s_tm2[MASK_LO +: TEMPORAL_LANE_W] &
        {TEMPORAL_LANE_W{tm2_valid[mask_lane]}};
    end

  end

  assign s_t = temporal_live_q;
  assign s_tm1_safe = temporal_tm1_q;
  assign s_tm2_safe = temporal_tm2_q;

  // ---- 3x3x3 window assembly ----
  logic [P*H*DWIN_W-1:0] windows;
  logic [LB_VALID_LANES-1:0] v_wa;
  logic [WA_VALID_LANES-1:0] fs_wa_in;
  localparam int STW = $bits(site_type_e);
  logic [STW-1:0] st_wa_in;
  site_type_e st_dw;
  // ST_GROUPS site-type copies per site, one per 16 depthwise channels.
  localparam int ST_CH = 16;
  localparam int ST_GROUPS = (H + ST_CH - 1) / ST_CH;
  logic [P*ST_GROUPS*STW-1:0] st_dw_p;    // per-site copies (line_buffer)
  // With EXTRA_COPIES the copies come one cycle early
  // (line_buffer ST_PRE), hold their site's own type, and each depthwise
  // channel adds a register (depthwise_conv ST_PRE).
  localparam bit ST_PRE = EXTRA_COPIES && (ST_GROUPS > 1);


  // The frame and site markers, delayed by the same TM1_LAT cycles. The
  // frame start reaches each group of 4 line-buffer lanes through its own
  // copy of the last delay stage (fs_wa_g); the stage before it holds one
  // copy per line buffer (fs_wa_lb). With EXTRA_COPIES the tree starts one
  // cycle earlier, at layer_frame_start_early_q, and ends in one copy per
  // lane (fs_wa_l). Without EXTRA_COPIES fs_wa_l is unused.
  logic fs_wa_d;
  (* DONT_TOUCH = "TRUE" *) logic [2:0] fs_wa_lb;
  (* DONT_TOUCH = "TRUE" *) logic [NVG-1:0] fs_wa_g;
  (* DONT_TOUCH = EXTRA_COPIES ? "TRUE" : "FALSE" *) logic [WA_VALID_LANES-1:0] fs_wa_l;
  delay_line #(.WIDTH(1), .DELAY(TM1_LAT - 2)) u_wa_fsd
    (.clk(clk), .din(EXTRA_COPIES ? layer_frame_start_early_q : layer_frame_start_q),
     .dout(fs_wa_d));
  always_ff @(posedge clk) begin
    fs_wa_lb <= {3{fs_wa_d}};
    for (int g = 0; g < NVG; g++) fs_wa_g[g] <= fs_wa_lb[(4 * g) / LB_VALID_LANES];
    if (EXTRA_COPIES)
      for (int l = 0; l < WA_VALID_LANES; l++) fs_wa_l[l] <= fs_wa_g[l / 4];
  end
  for (genvar l = 0; l < WA_VALID_LANES; l++) begin : g_fs_wa
    assign fs_wa_in[l] = EXTRA_COPIES ? fs_wa_l[l] : fs_wa_g[l / 4];
  end
`ifndef SYNTHESIS
  logic lfs_prev;
  always @(posedge clk) begin
    lfs_prev <= layer_frame_start_early_q;
    if (EXTRA_COPIES && rst_n && layer_frame_start_q !== lfs_prev)
      $error("conv_layer: layer_frame_start_early_q does not lead layer_frame_start_q");
  end
`endif
  delay_line #(.WIDTH(STW), .DELAY(TM1_LAT)) u_wa_std
    (.clk(clk), .din(STW'(layer_site_type_q)), .dout(st_wa_in));

  window_assemble #(.GRIDW(GRIDW), .VALID_LANES(LB_VALID_LANES), .P(P), .ST_GROUPS(ST_GROUPS),
                    .ST_PRE(ST_PRE), .EXTRA_COPIES(EXTRA_COPIES)) u_wa (.clk(clk),
                        .rst_n(rst_n), 
                        .valid_in(temporal_valid_q),
                        .frame_start(fs_wa_in),
                        .site_type_in(site_type_e'(st_wa_in)),
                        .slice_t(s_t), 
                        .slice_tm1(s_tm1_safe),
                        .slice_tm2(s_tm2_safe),
                        .windows(windows), 
                        .site_type_out(st_dw),
                        .site_type_out_p(st_dw_p),
                        .valid_out(v_wa)
                      );

  // ---- depthwise convolution ----
  logic [PW-1:0] dw_out;
  logic v_dw;

  logic [ST_GROUPS-1:0] st_g0;
  for (genvar g = 0; g < ST_GROUPS; g++) begin : g_st0
    assign st_g0[g] = logic'(st_dw_p[g*STW +: STW]);
  end
  depthwise_conv #(.BLOCK_IDX(BLOCK_IDX), .VALID_LANES(LB_VALID_LANES),
                   .ST_GROUPS(ST_GROUPS), .ST_CH(ST_CH), .ST_PRE(ST_PRE),
                   .EXTRA_COPIES(EXTRA_COPIES)) u_dw (.clk(clk),
                       .rst_n(rst_n),
                       .valid_in(v_wa),
                       .site_type(st_dw),
                       .site_type_g(st_g0),
                       .windows(windows[0 +: H*DWIN_W]), 
                       .dout(dw_out[0 +: PIX_W]), 
                       .valid_out(v_dw)
                      );
  
  // ---- straddle crossing (STRADDLE > 0) ----
  // dw_x, resid_x and v_dw_x are dw_out, resid_early and v_dw after the
  // crossing; without a straddle they are the same signals. resid_early comes
  // from the skip FIFO below. With SITE_SPLIT S > 0 the sites 0 to S - 1 of
  // dw_x and resid_x do not cross, and their post-norm output (pn_out) crosses
  // to pixel_out instead.
  // SS: the sites whose back stays in the front SLR (0 without a straddle).
  localparam int SS = (STRADDLE != 0) ? SITE_SPLIT : 0;
  logic [PW-1:0] resid_early;
  logic [PW-1:0] dw_x, resid_x;
  logic [PW-1:0] pn_out;                     // post-norm outputs, site p at [p*PIX_W +: PIX_W]
  logic v_dw_x;
  initial if (SITE_SPLIT < 0 || SITE_SPLIT >= P || (SITE_SPLIT > 0 && STRADDLE == 0) ||
              (4 * SITE_SPLIT) % P != 0)
    $error("conv_layer SITE_SPLIT %0d needs STRADDLE > 0, 0 <= SITE_SPLIT < P = %0d and whole residual banks",
           SITE_SPLIT, P);
  if (STRADDLE != 0) begin : g_straddle
    initial if (STRADDLE > 3 || XPIPE < 0)
      $error("conv_layer STRADDLE %0d must be 0 to 3 and XPIPE %0d >= 0", STRADDLE, XPIPE);
    // LO bits (sites 0 to SS - 1) stay; HI bits (sites SS to P - 1) cross.
    localparam int LO = SS * PIX_W;
    localparam int HI = PW - LO;
    localparam int XW = 2 * HI + LO;
    logic [XW-1:0] x_raw, x_in, x_out;
    logic xv_in;
    if (SS == 0) begin : g_x_all
      assign x_raw = {resid_early, dw_out};
    end else begin : g_x_site
      assign x_raw = {pn_out[0 +: LO], resid_early[LO +: HI], dw_out[LO +: HI]};
    end
    // XPIPE stages: no DONT_TOUCH, SRL extraction off (as decoder_top g_ilp).
    if (XPIPE > 0) begin : g_xp
      stream_pipe #(.W(XW), .DEPTH(XPIPE), .KEEP_MASK(0)) u_xp (
        .clk(clk), .rst_n(rst_n), .in_valid(v_dw), .in_data(x_raw), .in_meta(1'b0),
        .out_valid(xv_in), .out_data(x_in), .out_meta(), .stage_valid());
    end else begin : g_no_xp
      assign x_in = x_raw;
      assign xv_in = v_dw;
    end
    if (STRADDLE == 1) begin : g_slr01
      (* keep_hierarchy = "yes" *)
      stream_pipe #(.W(XW), .DEPTH(3), .KEEP_MASK(7)) u_pipe (.clk(clk), .rst_n(rst_n),
        .in_valid(xv_in), .in_data(x_in), .in_meta(1'b0), .out_valid(v_dw_x), .out_data(x_out),
        .out_meta(), .stage_valid());
    end else if (STRADDLE == 2) begin : g_slr12
      (* keep_hierarchy = "yes" *)
      stream_pipe #(.W(XW), .DEPTH(3), .KEEP_MASK(7)) u_pipe (.clk(clk), .rst_n(rst_n),
        .in_valid(xv_in), .in_data(x_in), .in_meta(1'b0), .out_valid(v_dw_x), .out_data(x_out),
        .out_meta(), .stage_valid());
    end else begin : g_slr23
      (* keep_hierarchy = "yes" *)
      stream_pipe #(.W(XW), .DEPTH(3), .KEEP_MASK(7)) u_pipe (.clk(clk), .rst_n(rst_n),
        .in_valid(xv_in), .in_data(x_in), .in_meta(1'b0), .out_valid(v_dw_x), .out_data(x_out),
        .out_meta(), .stage_valid());
    end
    if (SS == 0) begin : g_y_all
      assign {resid_x, dw_x} = x_out;
      assign pixel_out = pn_out;
    end else begin : g_y_site
      assign dw_x = {x_out[0 +: HI], dw_out[0 +: LO]};
      assign resid_x = {x_out[HI +: HI], resid_early[0 +: LO]};
      assign pixel_out = {pn_out[LO +: HI], x_out[2*HI +: LO]};
    end
  end else begin : g_no_straddle
    assign dw_x = dw_out;
    assign resid_x = resid_early;
    assign v_dw_x = v_dw;
    assign pixel_out = pn_out;
  end

  // Valids per site: v_mono_in into the Monarch stage, v_c_p out of it,
  // v_pn_in into the post-norm, v_out_p out of it. A site that stays (p < SS)
  // takes the uncrossed depthwise valid. Without a site split every post-norm
  // takes site 0's Monarch valid and valid_out is site 0's; with
  // one, a crossed site's post-norm takes the valid of site SS and valid_out
  // is site SS's.
  logic [P-1:0] v_mono_in, v_c_p, v_pn_in, v_out_p;
  for (genvar sp = 0; sp < P; sp++) begin : g_site_valid
    assign v_mono_in[sp] = (sp < SS) ? v_dw : v_dw_x;
    assign v_pn_in[sp] = (SS == 0 || sp < SS) ? v_c_p[0] : v_c_p[SS];
  end
  assign valid_out = v_out_p[SS];

  // ---- pointwise: Monarch expand -> leaky requant -> contract ----
  // Two da4ml cores per block (INT4 weights) and fabric shift requants
  // (shift_requant.sv), II=1, 32 INT8 lanes in, 32 accumulators out.

  logic [P*H*MONARCH_ACC_W-1:0] pw_out;
  logic v_c;

  (* keep_hierarchy = "yes" *)
  monarch #(.BLOCK(BLOCK_IDX), .E_LAT(MONO_EC_LAT), .C_LAT(0)) u_mono (.clk(clk),
                                                     .rst_n(rst_n), 
                                                     .valid_in(v_mono_in[0]),
                                                     .din(dw_x[0 +: PIX_W]), 
                                                     .dout(pw_out[0 +: H*MONARCH_ACC_W]), 
                                                     .valid_out(v_c)
                                                    );
  assign v_c_p[0] = v_c;


  // ---- skip path and post-norm residual stage ----
  // temporal_tm1_q holds the same site one round earlier, TM1_LAT cycles
  // after layer_pixel_q. The skip FIFO adds only the compute-path delay.
  // resid_early is declared with the straddle crossing above.

  localparam int RESID_BANKS = 4;
  localparam int RESID_BANK_W = PW / RESID_BANKS;
  // With P > 1 the bank endpoint is two registers deep. The skip FIFO is one
  // cycle shorter, so the residual latency is the same for every P.
  localparam int RESID_STAGES = (P > 1) ? 2 : 1;
  localparam int SKIP_STORAGE_DEPTH = SKIP_DEPTH_FROM_INGRESS - RESID_STAGES - TM1_LAT - XLAT;
  logic [PW-1:0] residual_ingress_q;

  initial begin
    if (MONARCH_REQUANT_LAT != SHIFT_REQUANT_LAT)
      $error("conv_layer: MONARCH_REQUANT_LAT does not match shift_requant");
    if (SKIP_STORAGE_DEPTH < 1)
      $error("conv_layer skip storage must leave room for its endpoint register");
    // The layer's latency without the straddle stages, plus the interlayer
    // pipe of decoder_top, is surface_pkg layer_lat (the marker delays).
    if (GRIDW == GRID_W && P == SITES_PER_CLK &&
        LAT_MAIN - XLAT + POST_NORM_LAT + PARAM_INTERLAYER_PIPE != layer_lat(BLOCK_IDX))
      $error("conv_layer: the layer latency does not match surface_pkg layer_lat");
  end

  // temporal_tm1_q already accounts for the first TM1_LAT+1 cycles of
  // LAT_MAIN; the bank-local endpoint registers below account for the last.
  skip_fifo #(.DEPTH(SKIP_STORAGE_DEPTH), .DW(PW)) u_sk
    (.clk(clk), .din(temporal_tm1_q), .dout(resid_early));

  for (genvar rb = 0; rb < RESID_BANKS; rb++) begin : g_resid_bank

    localparam int RLO = rb * RESID_BANK_W;

    if (PRESERVE_RESID_ENDPOINT) begin : g_preserved
      (* DONT_TOUCH = "TRUE", KEEP = "TRUE", SHREG_EXTRACT = "NO" *)
      logic [RESID_BANK_W-1:0] resid_bank_q;

      if (RESID_STAGES > 1) begin : g_two
        (* DONT_TOUCH = "TRUE", KEEP = "TRUE", SHREG_EXTRACT = "NO" *)
        logic [RESID_BANK_W-1:0] resid_bank_p;
        always_ff @(posedge clk) begin
          resid_bank_p <= resid_x[RLO +: RESID_BANK_W];
          resid_bank_q <= resid_bank_p;
        end
      end else begin : g_one
        always_ff @(posedge clk)
          resid_bank_q <= resid_x[RLO +: RESID_BANK_W];
      end

      assign residual_ingress_q[RLO +: RESID_BANK_W] = resid_bank_q;
    end else begin : g_relaxed

      (* SHREG_EXTRACT = "NO" *)
      
      logic [RESID_BANK_W-1:0] resid_bank_q;

      if (RESID_STAGES > 1) begin : g_two
        (* SHREG_EXTRACT = "NO" *) logic [RESID_BANK_W-1:0] resid_bank_p;
        always_ff @(posedge clk) begin
          resid_bank_p <= resid_x[RLO +: RESID_BANK_W];
          resid_bank_q <= resid_bank_p;
        end
      end else begin : g_one
        always_ff @(posedge clk)
          resid_bank_q <= resid_x[RLO +: RESID_BANK_W];
      end

      assign residual_ingress_q[RLO +: RESID_BANK_W] = resid_bank_q;
    end
  end

  // The temporal buffer addresses by site, but the skip FIFO delays by cycles.
  // The post-norm stage takes v_c alone.

  post_norm #(.BLOCK_IDX(BLOCK_IDX)) u_res (.clk(clk),
                                           .rst_n(rst_n),
                                           .valid_in(v_pn_in[0]),
                                           .acc(pw_out[0 +: H*MONARCH_ACC_W]),
                                           .skip(residual_ingress_q[0 +: PIX_W]),
                                           .dout(pn_out[0 +: PIX_W]),
                                           .valid_out(v_out_p[0]));

  // Sites 1 .. P-1 of the word: their own depthwise conv, Monarch stage, and
  // post-norm, fed by the shared window assembly and skip FIFO. Their
  // depthwise valids match site 0's and are unused.
  for (genvar sp = 1; sp < P; sp++) begin : g_site
    logic v_dw_s, v_c_s, v_out_s;
    assign v_c_p[sp] = v_c_s;
    assign v_out_p[sp] = v_out_s;
    logic [ST_GROUPS-1:0] st_gs;
    for (genvar g = 0; g < ST_GROUPS; g++) begin : g_st
      // With ST_PRE the copies of site sp hold its own type.
      assign st_gs[g] = logic'(st_dw_p[(sp*ST_GROUPS + g)*STW +: STW]) ^
                        (ST_PRE ? 1'b0 : logic'(sp % 2));
    end
    depthwise_conv #(.BLOCK_IDX(BLOCK_IDX), .VALID_LANES(LB_VALID_LANES),
                     .ST_GROUPS(ST_GROUPS), .ST_CH(ST_CH), .ST_PRE(ST_PRE),
                     .EXTRA_COPIES(EXTRA_COPIES)) u_dw (.clk(clk),
                         .rst_n(rst_n),
                         .valid_in(v_wa),
                         .site_type(site_type_e'(st_gs[0])),
                         .site_type_g(st_gs),
                         .windows(windows[sp*H*DWIN_W +: H*DWIN_W]),
                         .dout(dw_out[sp*PIX_W +: PIX_W]),
                         .valid_out(v_dw_s));
    (* keep_hierarchy = "yes" *)
    monarch #(.BLOCK(BLOCK_IDX), .E_LAT(MONO_EC_LAT), .C_LAT(0)) u_mono (.clk(clk),
                         .rst_n(rst_n),
                         .valid_in(v_mono_in[sp]),
                         .din(dw_x[sp*PIX_W +: PIX_W]),
                         .dout(pw_out[sp*H*MONARCH_ACC_W +: H*MONARCH_ACC_W]),
                         .valid_out(v_c_s));
    post_norm #(.BLOCK_IDX(BLOCK_IDX)) u_res (.clk(clk),
                         .rst_n(rst_n),
                         .valid_in(v_pn_in[sp]),
                         .acc(pw_out[sp*H*MONARCH_ACC_W +: H*MONARCH_ACC_W]),
                         .skip(residual_ingress_q[sp*PIX_W +: PIX_W]),
                         .dout(pn_out[sp*PIX_W +: PIX_W]),
                         .valid_out(v_out_s));
  end

`ifndef SYNTHESIS
  // The output stream is the input stream delayed by LAT_MAIN + POST_NORM_LAT
  // (layer_lat(BLOCK_IDX) without the interlayer pipe, plus the straddle
  // stages). A valid that is X before the pipeline fills counts as 0.
  logic valid_expected;
  delay_line #(.WIDTH(1), .DELAY(LAT_MAIN + POST_NORM_LAT)) u_lat_check
    (.clk(clk), .din(valid_in), .dout(valid_expected));
  always @(posedge clk)
    if (rst_n && (valid_expected === 1'b1) != (valid_out === 1'b1))
      $error("conv_layer %0d: valid_out does not follow valid_in by the layer latency", BLOCK_IDX);
`endif

endmodule : conv_layer
