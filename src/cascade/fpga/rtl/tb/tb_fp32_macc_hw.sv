// tb_fp32_macc_hw.sv — proves that the simulation model of fp32_macc_hw is
// bit-exact to an UNFUSED fp32 multiply-add (round the product, then round
// the add) at II = 1, and that each result comes exactly its latency after
// its input (FP_LAT cycles), with random gaps between valid inputs.
//
// The testbench passes under both simulation models: the free-running IP
// model (the default) and the behavioural model (FP_IP_HOLD). Both then give
// the same word on the same cycle for every valid input.
`timescale 1ns/1ps
module tb_fp32_macc_hw;
  import fp32_pkg::*;
  localparam int T = 2000;
  localparam int NL = 1;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin;
  logic [31:0] a, b, c;
  logic [31:0] y [NL];
  logic        vo [NL];
  int cycle = 0;
  always @(posedge clk) cycle <= cycle + 1;

  genvar gi;
  generate for (gi = 0; gi < NL; gi++) begin : g_dut
    fp32_macc_hw dut (.clk(clk), .rst_n(rst_n), .valid_in(vin),
                                          .a(a), .b(b), .c(c), .y(y[gi]), .valid_out(vo[gi]));
  end endgenerate

  function automatic int expected_latency();
    return FP_LAT;
  endfunction

  // golden: unfused multiply-add with flush-to-zero at each rounding step
  function automatic logic [31:0] gmacc(input logic [31:0] xa, xb, xc);
    logic [31:0] p;
    p = fp32_ftz($shortrealtobits($bitstoshortreal(xa) * $bitstoshortreal(xb)));
    return fp32_ftz($shortrealtobits($bitstoshortreal(p) + $bitstoshortreal(xc)));
  endfunction

  function automatic logic [31:0] randfp();
    logic s; logic [7:0] e; logic [22:0] m;
    s = $random; e = 8'(1 + ({$random} % 254)); m = $random;
    return {s, e, m};
  endfunction

  // Per instance: the expected words and the cycles of their inputs.
  logic [31:0] eq0 [$];
  int          ec0 [$];
  int errors = 0, sent = 0;
  int recv [NL];

  task automatic check(input int i, input logic [31:0] got, input logic [31:0] ev, input int ecyc);
    recv[i]++;
    if (got !== ev || cycle - ecyc != expected_latency()) begin
      errors++;
      if (errors <= 10)
        $display("  MISMATCH #%0d got %h after %0d cycles, exp %h after %0d",
                 recv[i], got, cycle - ecyc, ev, expected_latency());
    end
  endtask

  always @(posedge clk) if (rst_n) begin
    if (vo[0] === 1'b1) begin
      if (eq0.size() == 0) errors++; else check(0, y[0], eq0.pop_front(), ec0.pop_front());
    end
  end

  // Drive at a negedge; the next posedge takes the operands.
  task automatic drive(input logic [31:0] av, bv, cv);
    logic [31:0] g;
    a = av; b = bv; c = cv; vin = 1;
    g = gmacc(av, bv, cv);
    eq0.push_back(g);
    ec0.push_back(cycle);
    sent++;
    @(negedge clk);
  endtask

  // An idle cycle: no valid, random operands (a free-running pipe computes them).
  task automatic idle();
    a = randfp(); b = randfp(); c = randfp(); vin = 0;
    @(negedge clk);
  endtask

  initial begin
    int i;
    for (i = 0; i < NL; i++) recv[i] = 0;
    rst_n = 0; vin = 0; a = 0; b = 0; c = 0;
    repeat (12) @(negedge clk); rst_n = 1; @(negedge clk);   // past the 100 ns xsim global set/reset

    // directed
    drive(32'h3F80_0000, 32'h4000_0000, 32'h3F80_0000); // 1*2 + 1 = 3
    drive(32'h0000_0000, 32'h3F80_0000, 32'h40A0_0000); // 0*1 + 5 = 5
    drive(32'hBF80_0000, 32'h4000_0000, 32'h40000000);  // -1*2 + 2 = 0
    drive(32'h7F00_0000, 32'h7F00_0000, 32'h0000_0000); // big*big -> inf
    drive(32'h0080_0000, 32'h0080_0000, 32'h3F80_0000); // tiny*tiny + 1 -> 1

    // back to back, then with random gaps of 0 to 5 idle cycles
    for (i = 0; i < T; i++) drive(randfp(), randfp(), randfp());
    for (i = 0; i < T; i++) begin
      repeat ({$random} % 6) idle();
      drive(randfp(), randfp(), randfp());
    end
    vin = 0; repeat (20) @(negedge clk);   // > IP latency, drain the pipeline

    for (i = 0; i < NL; i++) if (recv[i] != sent) begin
      errors++; $display("  %0d results for %0d inputs", recv[i], sent);
    end
    if (errors == 0) $display("TB tb_fp32_macc_hw: PASS (%0d vectors, latency %0d)", sent, FP_LAT);
    else             $display("TB tb_fp32_macc_hw: FAIL (errors=%0d)", errors);
    $finish;
  end
endmodule
