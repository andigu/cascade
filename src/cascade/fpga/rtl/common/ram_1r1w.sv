// ram_1r1w.sv: a memory with one read port and one write port. The read is
// registered and has no enable. A read and a write of the same address in one
// cycle read the old word. The FPGA build infers a block RAM that starts at
// zero.
//
// ASIC builds (asic/port.sh): with ASIC_FAKERAM defined, the module
// instantiates the ASAP7 fakeram macro ASIC_FAKERAM_CELL.
module ram_1r1w #(
  parameter int DEPTH = 400,
  parameter int WIDTH = 64,
  parameter int AW = (DEPTH > 1) ? $clog2(DEPTH) : 1
)(
  input  logic             clk,
  input  logic [AW-1:0]    raddr,
  output logic [WIDTH-1:0] rdata,
  input  logic             we,
  input  logic [AW-1:0]    waddr,
  input  logic [WIDTH-1:0] wdata
);
`ifdef ASIC_FAKERAM
  `ASIC_FAKERAM_CELL u_macro (
    .clk(clk),
    .r0_addr_in(raddr), .r0_rd_out(rdata),
    .w0_we_in(we), .w0_addr_in(waddr), .w0_wd_in(wdata));
`else
  (* ram_style = "block" *) logic [WIDTH-1:0] mem [DEPTH];
  initial
    for (int i = 0; i < DEPTH; i++)
      mem[i] = '0;
  always_ff @(posedge clk) begin
    rdata <= mem[raddr];
    if (we) mem[waddr] <= wdata;
  end
`endif
endmodule : ram_1r1w
