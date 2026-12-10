// tb_fp32_dot_tree.sv — proves the DSPFP32 dot-product fp32_dot_tree matches a
// golden tree reduction (products via unfused round, pairwise adds up the tree,
// then + bias), II=1. Each result must come FP_LAT * (ceil(log2 N) + 2) cycles
// after its input: the products, the tree levels, the bias. N = 48 has a level
// of odd width (24, 12, 6, 3, 2, 1), whose last term passes on unchanged.
`timescale 1ns/1ps
module tb_fp32_dot_tree;
  import fp32_pkg::*;
  localparam int N  = 48;
  localparam int T  = 500;
  localparam int LAT = FP_LAT * ($clog2(N) + 2);

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, vo;
  logic [N*32-1:0] a, b;
  logic [31:0]     bias, y;

  fp32_dot_tree #(.N(N)) dut (.clk(clk), .rst_n(rst_n), .valid_in(vin),
                             .a(a), .b(b), .bias(bias), .result(y), .valid_out(vo));

  logic [31:0] eq [$];
  int          ec [$];
  logic [31:0] ev;
  int errors = 0, recv = 0, cycle = 0, ecyc;
  always @(posedge clk) cycle <= cycle + 1;
  always @(posedge clk) if (rst_n && vo) begin
    ev = eq.pop_front(); ecyc = ec.pop_front(); recv++;
    if (y !== ev || cycle - ecyc != LAT) begin
      errors++;
      if (errors <= 10)
        $display("  MISMATCH #%0d got %h after %0d cycles, exp %h after %0d", recv, y, cycle - ecyc, ev, LAT);
    end
  end

  localparam logic [31:0] FP_ONE  = 32'h3F80_0000;
  localparam logic [31:0] FP_NEG_ZERO = 32'h8000_0000;

  // the DUT's node primitive: UNFUSED multiply-add (round product, then round add)
  function automatic logic [31:0] gmacc(input logic [31:0] xa, xb, xc);
    logic [31:0] p;
    p = fp32_ftz($shortrealtobits($bitstoshortreal(xa) * $bitstoshortreal(xb)));
    return fp32_ftz($shortrealtobits($bitstoshortreal(p) + $bitstoshortreal(xc)));
  endfunction

  // golden reduction: EXACTLY the DUT's tree — every node is a macc:
  //   leaf a·b+(-0), inner 1.0·left+right, bias 1.0·sum+bias. A level of odd
  //   width passes its last term on unchanged.
  function automatic logic [31:0] gdot(input logic [N*32-1:0] av, bv, input logic [31:0] bv_bias);
    logic [31:0] lvl [N];
    int w, i;
    for (i = 0; i < N; i++)
      lvl[i] = gmacc(av[i*32 +: 32], bv[i*32 +: 32], FP_NEG_ZERO);
    w = N;
    while (w > 1) begin
      for (i = 0; i < w/2; i++) lvl[i] = gmacc(FP_ONE, lvl[2*i], lvl[2*i+1]);
      if (w % 2) lvl[w/2] = lvl[w-1];
      w = (w + 1) / 2;
    end
    return gmacc(FP_ONE, lvl[0], bv_bias);
  endfunction

  // Exponents within 2^-57..2^57: every product and every sum of 48 terms
  // stays finite, so each result is a number that the check compares bit for
  // bit. (Infinite sums of opposite sign give NaN, and the NaN sign of the
  // IP differs from the simulator's.)
  function automatic logic [31:0] randfp();
    logic s; logic [7:0] e; logic [22:0] m;
    s = $random; e = 8'(70 + ({$random} % 115)); m = $random;
    return {s, e, m};
  endfunction

  task automatic drive(input logic [N*32-1:0] av, bv, input logic [31:0] bv_bias);
    a = av; b = bv; bias = bv_bias;
    eq.push_back(gdot(av, bv, bv_bias));
    ec.push_back(cycle);
    vin = 1; @(negedge clk);
  endtask

  initial begin
    int i, k;
    logic [N*32-1:0] av, bv;
    logic [31:0] bb;
    rst_n = 0; vin = 0; a = 0; b = 0; bias = 0;
    repeat (12) @(negedge clk); rst_n = 1; @(negedge clk);   // past the 100 ns xsim global set/reset

    for (i = 0; i < T; i++) begin
      bb = randfp();
      for (k = 0; k < N; k++) begin av[k*32 +: 32] = randfp(); bv[k*32 +: 32] = randfp(); end
      drive(av, bv, bb);
    end
    vin = 0; repeat (60) @(negedge clk);   // > full tree latency, drain

    if (errors == 0 && recv == T) $display("TB tb_fp32_dot_tree: PASS (%0d vectors)", recv);
    else                          $display("TB tb_fp32_dot_tree: FAIL (errors=%0d recv=%0d)", errors, recv);
    $finish;
  end
endmodule
