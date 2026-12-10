
// depthwise_conv.sv — the 3x3x3 depthwise convolution of a surface trunk
// layer: one channel per dw_channel (DSP58, weights on the port, X or Z
// kernel by site type) or depthwise_channel_lut (fabric).
(* keep_hierarchy = "yes" *)
module depthwise_conv import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int CH = H,
  parameter int BLOCK_IDX = 0,
  parameter int VALID_LANES = 8,
  parameter int ST_GROUPS = 1,     // site-type copies; channel c reads copy c / ST_CH
  parameter int ST_CH = 16,
  // 1 (needs EXTRA_COPIES): site_type_g arrives one cycle early (line_buffer
  // ST_PRE), and each channel registers it once more (st_pre_ch_q) before
  // sel_ch_q and b0_q.
  parameter bit ST_PRE = 1'b0,
  // 1 (decoder_top EXTRA_COPIES): DSP 0 of each DSP58 channel takes its
  // weights from b0_q.
  parameter bit EXTRA_COPIES = 1'b0
)(
  input  logic                  clk,
  input  logic                  rst_n,
  input  logic [VALID_LANES-1:0] valid_in,
  input  site_type_e            site_type,
  input  logic [ST_GROUPS-1:0]  site_type_g,   // used when ST_GROUPS > 1
  input  logic [CH*DWIN_W-1:0]  windows,   // per-channel 27-tap windows (packed)
  output logic [CH*ACT_W-1:0]   dout,      // INT8 pixel
  output logic                  valid_out
);
  logic vo [CH];

  localparam int CH_PER_VALID = CH / VALID_LANES;

  initial begin
    if (VALID_LANES < 1 || (CH % VALID_LANES) != 0)
      $error("depthwise_conv VALID_LANES must divide CH");
    if (ST_GROUPS > 1 && (CH + ST_CH - 1) / ST_CH > ST_GROUPS)
      $error("depthwise_conv needs ST_GROUPS >= CH / ST_CH");
    if (ST_PRE && ST_GROUPS < 2)
      $error("depthwise_conv: ST_PRE needs ST_GROUPS > 1");
`ifdef ASIC_CONST_WEIGHTS
    if (EXTRA_COPIES)
      $error("depthwise_conv: the constant-weight ASIC port takes no EXTRA_COPIES");
`endif
  end

  // A block in DW_LUT_MASK (surface_pkg) builds channels 0 to CH_LUT - 1
  // in fabric (depthwise_channel_lut, loop ch_lut) and the rest with DSP58s
  // (loop ch). Both forms give the same result with the same latency. Loop
  // ch keeps the channel index in its instance names.
  localparam bit DW_LUT = ((DW_LUT_MASK >> BLOCK_IDX) & 1) != 0;
  localparam int CH_LUT = DW_LUT ? ((DW_LUT_CHANNELS < CH) ? DW_LUT_CHANNELS : CH) : 0;

  genvar c;

  for (c = CH_LUT; c < CH; c++) begin : ch

    // The site type of the channel, registered.
    (* KEEP = "TRUE", MAX_FANOUT = 16 *) logic sel_ch_q;
    // EXTRA_COPIES: b0_q holds {sel_ch_q, !sel_ch_q}; each B bit of DSP 0
    // that differs between W_X and W_Z takes one of them directly. Without
    // EXTRA_COPIES, b0_q and st_in are unused, and sel_ch_q loads in
    // g_st_grp or g_st_one.
    (* DONT_TOUCH = EXTRA_COPIES ? "TRUE" : "FALSE" *) logic [1:0] b0_q;
    logic st_in;

    if (ST_PRE) begin : g_st_pre
      // One more register per channel (st_pre_ch_q) before sel_ch_q and b0_q.
      (* DONT_TOUCH = "TRUE" *) logic st_pre_ch_q;
      always_ff @(posedge clk) st_pre_ch_q <= site_type_g[c / ST_CH];
      assign st_in = st_pre_ch_q;
    end else if (ST_GROUPS > 1 && EXTRA_COPIES) begin : g_st_grp
      assign st_in = site_type_g[c / ST_CH];
    end else if (ST_GROUPS > 1) begin : g_st_grp
      always_ff @(posedge clk) sel_ch_q <= site_type_g[c / ST_CH];
    end else if (EXTRA_COPIES) begin : g_st_one
      assign st_in = logic'(site_type);
    end else begin : g_st_one
      always_ff @(posedge clk) sel_ch_q <= logic'(site_type);
    end
    always_ff @(posedge clk) begin
      if (EXTRA_COPIES) begin
        sel_ch_q <= st_in;
        b0_q <= {st_in, !st_in};
      end
    end

    // The selector skew of this channel: group g is delayed g cycles, as the
    // activation group g inside dw_channel.
    logic [DSP_PER_CH-1:0] site_type_groups;
    systolic_skew #(.N_GROUPS(DSP_PER_CH), .GROUP_W(1)) u_type_skew (
      .clk(clk),
      .ce(1'b1),
      .din({DSP_PER_CH{sel_ch_q}}),
      .dout(site_type_groups)
    );

    logic [DWGT_W-1:0] wsel;
    localparam logic [DWGT_W-1:0] W_X =
      decoder_dw_kernel(BLOCK_IDX, c, int'(SITE_X));
    localparam logic [DWGT_W-1:0] W_Z =
      decoder_dw_kernel(BLOCK_IDX, c, int'(SITE_Z));
    genvar g;
    // EXTRA_COPIES: wsel_b0 holds the weight bits of DSP 0, from b0_q.
    logic [3*W_W-1:0] wsel_b0;
    for (genvar i = 0; i < 3*W_W; i++) begin : g_b0_bit
      assign wsel_b0[i] = (W_Z[i] == W_X[i]) ? W_X[i] : W_Z[i] ? b0_q[1] : b0_q[0];
    end
    for (g = 0; g < DSP_PER_CH; g++) begin : g_weight_select
      assign wsel[g*3*W_W +: 3*W_W] = (EXTRA_COPIES && g == 0) ? wsel_b0 :
        site_type_groups[g] ? W_Z[g*3*W_W +: 3*W_W] : W_X[g*3*W_W +: 3*W_W];
    end
`ifndef SYNTHESIS
    always @(posedge clk)
      if (EXTRA_COPIES && rst_n && (b0_q[1] !== sel_ch_q || b0_q[0] !== !sel_ch_q))
        $error("depthwise_conv: b0_q does not match sel_ch_q");
`endif

    // The X/Z kernels and the requant shift are compile-time constants. The
    // channel takes the weights on its port; PAD gives the latency of a
    // multiplier requant (REQUANT_LAT).
    (* keep_hierarchy = "yes" *)
`ifdef ASIC_CONST_WEIGHTS
    // The ASIC port (asic/port.sh, CONST_WEIGHTS=1): the X and Z kernels are
    // parameters of each stage, and the stage takes the skewed site type.
    asic_dw_channel #(
      .NG(DSP_PER_CH), .ACCW(ACC_W_DW), .W_MODE(0), .A_KEEP(1'b1), .VALID_KEEP(1'b1),
      .SELW(DSP_PER_CH), .W_X(W_X), .W_Z(W_Z),
      .RQ_SHIFTS(8'(decoder_dw_shift(BLOCK_IDX, c))), .PAD(REQUANT_LAT - SHIFT_REQUANT_LAT)
    ) u_dw (
      .clk(clk),
      .rst_n(rst_n),
      .valid_in(valid_in[c/CH_PER_VALID]),
      .x(windows[c*DWIN_W +: DWIN_W]),
      .weights('0),
      .sel(site_type_groups),
`else
    dw_channel #(
      .NG(DSP_PER_CH), .ACCW(ACC_W_DW), .W_MODE(0), .A_KEEP(1'b1), .VALID_KEEP(1'b1),
      .RQ_SHIFTS(8'(decoder_dw_shift(BLOCK_IDX, c))), .PAD(REQUANT_LAT - SHIFT_REQUANT_LAT)
    ) u_dw (
      .clk(clk),
      .rst_n(rst_n),
      .valid_in(valid_in[c/CH_PER_VALID]),
      .x(windows[c*DWIN_W +: DWIN_W]),
      .weights(wsel),
      .sel(1'b0),
`endif
      .slice_late(1'b0),
      .dout(dout[c*ACT_W +: ACT_W]),
      .valid_out(vo[c])
      );
  end

  for (c = 0; c < CH_LUT; c++) begin : ch_lut
    (* KEEP = "TRUE", MAX_FANOUT = 16 *) logic sel_ch_q;

    if (ST_PRE) begin : g_st_pre
      (* DONT_TOUCH = "TRUE" *) logic st_pre_ch_q;
      always_ff @(posedge clk) begin
        st_pre_ch_q <= site_type_g[c / ST_CH];
        sel_ch_q <= st_pre_ch_q;
      end
    end else if (ST_GROUPS > 1) begin : g_st_grp
      always_ff @(posedge clk) sel_ch_q <= site_type_g[c / ST_CH];
    end else begin : g_st_one
      always_ff @(posedge clk) sel_ch_q <= logic'(site_type);
    end

    depthwise_channel_lut #(
      .RQ_SHIFT(decoder_dw_shift(BLOCK_IDX, c)),
      .W_X(decoder_dw_kernel(BLOCK_IDX, c, int'(SITE_X))),
      .W_Z(decoder_dw_kernel(BLOCK_IDX, c, int'(SITE_Z)))
    ) u_dw (
      .clk(clk),
      .rst_n(rst_n),
      .valid_in(valid_in[c/CH_PER_VALID]),
      .window(windows[c*DWIN_W +: DWIN_W]),
      .site_z(sel_ch_q),
      .dout(dout[c*ACT_W +: ACT_W]),
      .valid_out(vo[c])
    );
  end

  assign valid_out = vo[0];

endmodule : depthwise_conv
