// fp32_dot_chain.sv — FP32 dot product with bias on a chain of N DSPFP32
// cells, as `np_chain_dot` of cascade.model.quant.reference:
//
//   s = bias
//   for i = 0 .. N-1:  s = fl(fl(a[i] * b[i]) + s)
//   result = s
//
// Every operation rounds to nearest even and flushes subnormal results to
// signed zero (fp32_chain_cell). The bias enters cell 0 through its C input.
// Cell i adds its product to the sum of cell i-1. Inside a cascade segment
// of CHAIN_SEG cells, the sum moves over PCOUT -> PCIN. The first cell of a
// later segment takes the sum through a fabric register and its C input.
//
// The chain is systolic. Cell i samples its operands chain_skew(i) cycles
// (decoder_pkg) after cell 0 samples the operands of the same row:
//
//   a[i]   the weight of row k at cell i, on cycle t0 + k + chain_skew(i).
//   b[i]   loads the B register of cell i on a cycle with b_ce[i] set. B
//          holds while the rows go through (fp32_chain_vec makes b and b_ce).
//   bias   the bias of row k, on cycle t0 + k (with the operands of cell 0).
//
// A new row can start every cycle. result holds row k on cycle
// t0 + k + LAT, LAT = chain_lat(N). valid_out is valid_in (set on cycle
// t0 + k) delayed by LAT in fabric.
// The chain costs N DSPFP32: one per multiply-add, none for the bias.

module fp32_dot_chain import decoder_pkg::*; #(
  parameter int N = 32
)(
  input  logic            clk,
  input  logic            rst_n,
  input  logic            valid_in,
  input  logic [N*32-1:0] a,
  input  logic [N*32-1:0] b,
  input  logic [N-1:0]    b_ce,
  input  logic [31:0]     bias,
  output logic [31:0]     result,
  output logic            valid_out
);
  localparam int LAT = chain_lat(N);

  logic [31:0] p [N];
  logic [31:0] pc [N];
  for (genvar i = 0; i < N; i++) begin : g_cell
    // Cell 0 takes the bias; the first cell of a later segment takes the
    // sum of the previous segment, registered in fabric.
    localparam bit USE_C = (i % CHAIN_SEG) == 0;
    logic [31:0] c_in;
    if (i == 0) begin : g_bias
      assign c_in = bias;
    end else if (USE_C) begin : g_seg
      (* SHREG_EXTRACT = "NO" *) logic [31:0] s_q;
      always_ff @(posedge clk) s_q <= p[i-1];
      assign c_in = s_q;
    end else begin : g_none
      assign c_in = '0;
    end
    // Cell 0 aligns the bias with its operands (CREG = CELL_LAT - 1); a
    // later segment's first cell lands the fabric sum in one C register.
    fp32_chain_cell #(.USE_C(USE_C), .CREG(i == 0 ? CELL_LAT - 1 : SEG_HOP - 2)) u_cell (
      .clk(clk), .a(a[i*32 +: 32]), .b(b[i*32 +: 32]), .b_ce(b_ce[i]),
      .c(c_in), .pcin(i == 0 ? 32'b0 : pc[i-1]), .p(p[i]), .pcout(pc[i]));
  end
  assign result = p[N-1];

  logic [LAT-1:0] vsr;
  always_ff @(posedge clk)
    if (!rst_n) vsr <= '0; else vsr <= {vsr[LAT-2:0], valid_in};
  assign valid_out = vsr[LAT-1];

endmodule : fp32_dot_chain
