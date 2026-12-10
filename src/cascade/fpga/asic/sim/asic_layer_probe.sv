// asic_layer_probe.sv: records the ports of one conv_layer instance in the
// RTL cosim, one line per clock. ASIC_LAYER selects the layer (default 8).
// The plusarg +LAYER_PROBE=<file> turns the probe on. Each line holds three
// hex fields: the control inputs, pixel_in, and {valid_out, pixel_out}.
// The probe samples at the rising edge, before the edge updates any register.
// tb_layer_gl.sv replays the file into the layer netlist.
`ifndef ASIC_LAYER
`define ASIC_LAYER 8
`endif
module asic_layer_probe import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int BLOCK_IDX = 0
)(
  input logic clk, rst_n, valid_in,
  input site_type_e site_type,
  input logic frame_start, frame_start_early, stream_start, stream_start_early,
  input logic pad, pad_early,
  input logic [PIX_W-1:0] pixel_in,
  input logic [PIX_W-1:0] pixel_out,
  input logic valid_out
);
  if (BLOCK_IDX == `ASIC_LAYER) begin : g_on
    integer fd = 0;
    string fn;
    initial if ($value$plusargs("LAYER_PROBE=%s", fn)) fd = $fopen(fn, "w");
    always @(posedge clk)
      if (fd != 0)
        $fwrite(fd, "%03h %h %h\n",
                {rst_n, valid_in, site_type, frame_start, frame_start_early,
                 stream_start, stream_start_early, pad, pad_early},
                pixel_in, {3'b000, valid_out, pixel_out});
  end
endmodule : asic_layer_probe

bind conv_layer asic_layer_probe #(.BLOCK_IDX(BLOCK_IDX)) u_asic_probe (.*);
