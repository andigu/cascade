// asic_layer.sv: the top of the ASIC layer runs. It instantiates trunk layer
// ASIC_LAYER (default 8) as decoder_top does at d = 19, with plain ports.
`ifndef ASIC_LAYER
`define ASIC_LAYER 8
`endif
module asic_layer import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; (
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
  output logic             valid_out
);
  conv_layer #(.BLOCK_IDX(`ASIC_LAYER), .V(V_SITES), .GRIDW(GRID_W),
               .PRESERVE_RESID_ENDPOINT(1'b1)) u_cv (
    .clk(clk), .rst_n(rst_n), .valid_in(valid_in),
    .fse_tb_in('0), .sse_tb_in('0), .valid_tb_in('0),
    .site_type(site_type_e'(site_type)),
    .frame_start(frame_start), .frame_start_early(frame_start_early),
    .stream_start(stream_start), .stream_start_early(stream_start_early),
    .pad(pad), .pad_early(pad_early),
    .pixel_in(pixel_in), .pixel_out(pixel_out), .valid_out(valid_out));
endmodule : asic_layer
