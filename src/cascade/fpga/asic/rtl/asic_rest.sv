// asic_rest.sv: conv_layer_rest of trunk layer ASIC_LAYER with the ports of
// asic_layer plus the split ports, for the split place and route.
`ifndef ASIC_LAYER
`define ASIC_LAYER 8
`endif
module asic_rest import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; (
  input  logic             clk,
  input  logic             rst_n,
  input  logic             valid_in,
  input  logic             site_type,
  input  logic             frame_start,
  input  logic             frame_start_early,
  input  logic             stream_start,
  input  logic             stream_start_early,
  input  logic             pad,
  input  logic             pad_early,
  input  logic [PIX_W-1:0] pixel_in,
  output logic [PIX_W-1:0] pixel_out,
  output logic             valid_out,
  output logic [H*DWIN_W-1:0] windows_o,
  output logic [15:0]      v_wa_o,
  output logic             st_dw_o,
  input  logic [PIX_W-1:0] dw_in,
  input  logic             v_dw_in,
  input  logic [H*MONARCH_ACC_W-1:0] pw_in,
  input  logic             v_c_in
);
  conv_layer_rest #(.BLOCK_IDX(`ASIC_LAYER), .V(V_SITES), .GRIDW(GRID_W),
                    .PRESERVE_RESID_ENDPOINT(1'b1)) u_cv (
    .clk(clk), .rst_n(rst_n), .valid_in(valid_in),
    .fse_tb_in('0), .sse_tb_in('0), .valid_tb_in('0),
    .site_type(site_type_e'(site_type)),
    .frame_start(frame_start), .frame_start_early(frame_start_early),
    .stream_start(stream_start), .stream_start_early(stream_start_early),
    .pad(pad), .pad_early(pad_early),
    .pixel_in(pixel_in), .pixel_out(pixel_out), .valid_out(valid_out),
    .windows_o(windows_o), .v_wa_o(v_wa_o), .st_dw_o(st_dw_o),
    .dw_in(dw_in), .v_dw_in(v_dw_in), .pw_in(pw_in), .v_c_in(v_c_in));
endmodule : asic_rest
