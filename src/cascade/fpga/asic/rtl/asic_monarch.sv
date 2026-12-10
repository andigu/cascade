// asic_monarch.sv: the Monarch stage of trunk layer ASIC_LAYER, as conv_layer
// instantiates it (the stage takes the latency of its own cores), for the
// split place and route.
`ifndef ASIC_LAYER
`define ASIC_LAYER 8
`endif
module asic_monarch import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; (
  input  logic                       clk,
  input  logic                       rst_n,
  input  logic                       valid_in,
  input  logic [PIX_W-1:0]           din,
  output logic [H*MONARCH_ACC_W-1:0] dout,
  output logic                       valid_out
);
  localparam int MONO_EC_LAT = monarch_core_lat(`ASIC_LAYER) - SHIFT_REQUANT_LAT;
  monarch #(.BLOCK(`ASIC_LAYER), .E_LAT(MONO_EC_LAT), .C_LAT(0)) u_mono (
    .clk(clk), .rst_n(rst_n), .valid_in(valid_in), .din(din),
    .dout(dout), .valid_out(valid_out));
endmodule : asic_monarch
