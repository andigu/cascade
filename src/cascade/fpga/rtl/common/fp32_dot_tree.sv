// fp32_dot_tree.sv — FP32 dot product with bias on a balanced tree of
// DSPFP32 multiply-adds (fp32_macc_hw), as `np_dot` of cascade.model.quant.reference:
//
//   result = bias + sum_k a[k] * b[k]
//
// Level 0 forms the N products, ceil(log2 N) levels add adjacent pairs, and
// the last stage adds the bias. Each stage takes MACC_LATENCY = FP_LAT
// cycles, so the latency is FP_LAT * (ceil(log2 N) + 2). A new input can
// enter every cycle. The tree costs 2 N DSPFP32.

module fp32_dot_tree import fp32_pkg::*; #(
  parameter int N = 64
)(
  input  logic            clk,
  input  logic            rst_n,
  input  logic            valid_in,
  input  logic [N*32-1:0] a,
  input  logic [N*32-1:0] b,
  input  logic [31:0]     bias,
  output logic [31:0]     result,
  output logic            valid_out
);
  localparam logic [31:0] FP_ONE  = 32'h3F80_0000;   // 1.0
  localparam logic [31:0] FP_NEG_ZERO = 32'h8000_0000; // -0.0

  localparam int MACC_LATENCY = FP_LAT;              // cycles per multiply-add
  localparam int LV = (N <= 1) ? 0 : $clog2(N);      // tree depth
  localparam int BIAS_DELAY = MACC_LATENCY * (LV + 1);

  // Level l holds ceil(N / 2^l) terms. Each level adds adjacent pairs; a level
  // of odd width passes its last term on through a matched delay, as
  // np_dot does (an add of +0 would turn -0 into +0).

  logic [31:0] node [LV+1][N];    // node[0]=products, node[LV][0]=tree sum
  logic [LV:0] vrep;              // representative valid entering each level
  logic [31:0] bias_aligned;

  genvar l, k;

  generate

    // level 0: N products, each as a DSPFP32 multiply-add a·b + (-0). Adding
    // -0 leaves every product exact, including a product of -0.

    for (k = 0; k < N; k++) begin : g_prod
      logic vo;

      fp32_macc_hw u_mul (
        .clk(clk), .rst_n(rst_n), .valid_in(valid_in),
        .a(a[k*32 +: 32]), .b(b[k*32 +: 32]), .c(FP_NEG_ZERO),
        .y(node[0][k]), .valid_out(vo));

      if (k == 0) begin : g_v0  assign vrep[0] = vo; end
    end

    // levels 0..LV-1: pairwise adds, each as a DSPFP32 multiply-add 1.0·left + right

    for (l = 0; l < LV; l++) begin : g_lvl

      localparam int LW = (N + (1 << l) - 1) >> l;   // terms entering level l
      localparam int WID = LW / 2;

      for (k = 0; k < WID; k++) begin : g_node

        logic vo;

        fp32_macc_hw u_add (
          .clk(clk), .rst_n(rst_n), .valid_in(vrep[l]),
          .a(FP_ONE), .b(node[l][2*k]), .c(node[l][2*k+1]),
          .y(node[l+1][k]), .valid_out(vo));
        if (k == 0) begin : g_vl  assign vrep[l+1] = vo; end
      end

      if (LW % 2) begin : g_pass
        delay_line #(.WIDTH(32), .DELAY(MACC_LATENCY)) u_pass (
          .clk(clk), .din(node[l][LW-1]), .dout(node[l+1][WID]));
      end
    end
  endgenerate

  // The bias of a row follows the products and the tree levels to the final
  // add, so consecutive rows may have different biases.
  delay_line #(.WIDTH(32), .DELAY(BIAS_DELAY)) u_bias_delay (
    .clk(clk), .din(bias), .dout(bias_aligned)
  );

  // final stage: + bias, as a DSPFP32 multiply-add 1.0·sum + bias.

  fp32_macc_hw u_bias (
    .clk(clk), .rst_n(rst_n), .valid_in(vrep[LV]),
    .a(FP_ONE), .b(node[LV][0]), .c(bias_aligned),
    .y(result), .valid_out(valid_out));

endmodule : fp32_dot_tree
