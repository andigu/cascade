// asic_dw_slice.sv: channels C0 .. C0+NCH-1 of depthwise_conv
// (cascade/fpga/rtl/surface/depthwise_conv.sv) for the split place and route. The
// body per channel is the code of depthwise_conv.sv without EXTRA_COPIES:
// the site-type copy, its skew, the weight select and one dw_channel. With
// ASIC_CONST_WEIGHTS the channel is an asic_dw_channel: the kernels are its
// parameters and the skewed site type is its select.
`ifndef ASIC_LAYER
`define ASIC_LAYER 8
`endif
`ifndef ASIC_DW_C0
`define ASIC_DW_C0 0
`endif
module asic_dw_slice import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int BLOCK_IDX = `ASIC_LAYER,
  parameter int C0 = `ASIC_DW_C0,
  parameter int NCH = 16,
  parameter int VALID_LANES = 16
)(
  input  logic                   clk,
  input  logic                   rst_n,
  input  logic [VALID_LANES-1:0] valid_in,
  input  logic                   site_type,
  input  logic [NCH*DWIN_W-1:0]  windows,
  output logic [NCH*ACT_W-1:0]   dout,
  output logic                   valid_out
);
  localparam int CH_PER_VALID = H / VALID_LANES;
  logic vo [NCH];

  for (genvar k = 0; k < NCH; k++) begin : ch
    localparam int c = C0 + k;
    (* KEEP = "TRUE", MAX_FANOUT = 16 *) logic sel_ch_q;
    always_ff @(posedge clk) sel_ch_q <= site_type;

    logic [DSP_PER_CH-1:0] site_type_groups;
    systolic_skew #(.N_GROUPS(DSP_PER_CH), .GROUP_W(1)) u_type_skew (
      .clk(clk), .ce(1'b1), .din({DSP_PER_CH{sel_ch_q}}), .dout(site_type_groups));

    localparam logic [DWGT_W-1:0] W_X = decoder_dw_kernel(BLOCK_IDX, c, int'(SITE_X));
    localparam logic [DWGT_W-1:0] W_Z = decoder_dw_kernel(BLOCK_IDX, c, int'(SITE_Z));
`ifdef ASIC_CONST_WEIGHTS
    (* keep_hierarchy = "yes" *)
    asic_dw_channel #(
      .NG(DSP_PER_CH), .ACCW(ACC_W_DW), .W_MODE(0), .A_KEEP(1'b1), .VALID_KEEP(1'b1),
      .SELW(DSP_PER_CH), .W_X(W_X), .W_Z(W_Z),
      .RQ_SHIFTS(8'(decoder_dw_shift(BLOCK_IDX, c))), .PAD(REQUANT_LAT - SHIFT_REQUANT_LAT)
    ) u_dw (
      .clk(clk), .rst_n(rst_n),
      .valid_in(valid_in[c / CH_PER_VALID]),
      .x(windows[k*DWIN_W +: DWIN_W]),
      .weights('0), .sel(site_type_groups), .slice_late(1'b0),
      .dout(dout[k*ACT_W +: ACT_W]),
      .valid_out(vo[k]));
`else
    logic [DWGT_W-1:0] wsel;
    for (genvar g = 0; g < DSP_PER_CH; g++) begin : g_weight_select
      assign wsel[g*3*W_W +: 3*W_W] = site_type_groups[g] ?
        W_Z[g*3*W_W +: 3*W_W] : W_X[g*3*W_W +: 3*W_W];
    end

    (* keep_hierarchy = "yes" *)
    dw_channel #(
      .NG(DSP_PER_CH), .ACCW(ACC_W_DW), .W_MODE(0), .A_KEEP(1'b1), .VALID_KEEP(1'b1),
      .RQ_SHIFTS(8'(decoder_dw_shift(BLOCK_IDX, c))), .PAD(REQUANT_LAT - SHIFT_REQUANT_LAT)
    ) u_dw (
      .clk(clk), .rst_n(rst_n),
      .valid_in(valid_in[c / CH_PER_VALID]),
      .x(windows[k*DWIN_W +: DWIN_W]),
      .weights(wsel), .sel(1'b0), .slice_late(1'b0),
      .dout(dout[k*ACT_W +: ACT_W]),
      .valid_out(vo[k]));
`endif
  end

  assign valid_out = vo[0];
endmodule : asic_dw_slice
