// fakeram_model.v: behavioral model of the macro fakeram7_1r1w_400x64 for
// the gate-level simulation. It behaves as ram_1r1w.sv: registered
// read, read-before-write.
module fakeram7_1r1w_400x64 (
  input clk,
  input [8:0] r0_addr_in,
  output reg [63:0] r0_rd_out,
  input w0_we_in,
  input [8:0] w0_addr_in,
  input [63:0] w0_wd_in
);
  reg [63:0] mem [0:399];
  always @(posedge clk) begin
    r0_rd_out <= mem[r0_addr_in];
    if (w0_we_in) mem[w0_addr_in] <= w0_wd_in;
  end
endmodule
