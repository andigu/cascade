// skip_fifo.sv — the residual skip path: a DEPTH-cycle delay of the pixel
// bus. The registers have no reset. keep_hierarchy keeps the instance
// (g_conv[k].u_cv/u_sk) for the floorplan.
(* keep_hierarchy = "yes" *)
module skip_fifo import decoder_pkg::*, decoder_params_pkg::*; #(
  parameter int DEPTH = 1,
  parameter int DW = PIX_W                     // bits per word
)(
  input  logic               clk,
  input  logic [DW-1:0]      din,
  output logic [DW-1:0]      dout
);
  initial if (DEPTH < 1) $error("skip_fifo: DEPTH must be at least 1");

  logic [DW-1:0] sr [DEPTH];
  initial for (int i = 0; i < DEPTH; i++) sr[i] = '0;

  always_ff @(posedge clk) begin
    sr[0] <= din;
    for (int i = 1; i < DEPTH; i++) sr[i] <= sr[i-1];
  end

  assign dout = sr[DEPTH-1];
endmodule : skip_fifo
