// conv_layer_stub.sv: an empty conv_layer for the synthesis of the rest of
// the decoder (config_rest.mk). The trunk layers come from the layer runs.
// The parameters and ports are those of cascade/fpga/rtl/surface/conv_layer.sv.
(* blackbox *)
module conv_layer import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int BLOCK_IDX = 0,
  parameter int V = V_SITES,
  parameter int GRIDW = GRID_W,
  parameter bit PRESERVE_RESID_ENDPOINT = 1'b1,
  parameter int ROUND_OFFSET = BLOCK_IDX,
  parameter int P = 1,
  parameter int STRADDLE = 0,
  parameter int XPIPE = 0,
  parameter int SITE_SPLIT = 0,
  parameter bit TB_EARLY_IN = 1'b0,
  parameter bit VALID_TB_IN = 1'b0,
  parameter bit EXTRA_COPIES = 1'b0
)(
  input  logic             clk,
  input  logic             rst_n,
  input  logic             valid_in,
  input  site_type_e       site_type,
  input  logic             frame_start,
  input  logic             frame_start_early,
  input  logic             stream_start,
  input  logic             stream_start_early,
  input  logic             pad,
  input  logic             pad_early,
  input  logic [(P*PIX_W+63)/64-1:0] fse_tb_in,
  input  logic [(P*PIX_W+63)/64-1:0] sse_tb_in,
  input  logic [(P*PIX_W+63)/64:0] valid_tb_in,
  input  logic [P*PIX_W-1:0] pixel_in,
  output logic [P*PIX_W-1:0] pixel_out,
  output logic             valid_out
);
endmodule : conv_layer
