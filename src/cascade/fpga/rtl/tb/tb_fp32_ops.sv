// tb_fp32_ops.sv — unit test for the hand-written IEEE-754 single operators.
// Checks fp32_mul / fp32_add / integer conversion against the simulator's own
// float (via $shortrealtobits/$bitstoshortreal) with an fp32-appropriate
// tolerance, plus exact leaky and compare cases.
`timescale 1ns/1ps
module tb_fp32_ops;
  import fp32_pkg::*;
  localparam int N = 2000;

  int errors = 0, checks = 0;

  function automatic shortreal fabs(input shortreal v); return v < 0.0 ? -v : v; endfunction

  task automatic chk_mul(input shortreal ra, input shortreal rb);
    logic [31:0] y; shortreal got, refr, ae;
    y = fp32_mul($shortrealtobits(ra), $shortrealtobits(rb));
    got = $bitstoshortreal(y); refr = ra * rb; ae = fabs(got - refr);
    checks++;
    if (ae > 1e-5*fabs(refr) + 1e-30) begin errors++;
      if (errors <= 10) $display("  MUL %g * %g = %g exp %g (err %g)", ra, rb, got, refr, ae); end
  endtask

  task automatic chk_add(input shortreal ra, input shortreal rb);
    logic [31:0] y; shortreal got, refr, ae;
    y = fp32_add($shortrealtobits(ra), $shortrealtobits(rb));
    got = $bitstoshortreal(y); refr = ra + rb; ae = fabs(got - refr);
    checks++;
    if (ae > 1e-5*(fabs(ra)+fabs(rb)) + 1e-30) begin errors++;
      if (errors <= 10) $display("  ADD %g + %g = %g exp %g (err %g)", ra, rb, got, refr, ae); end
  endtask

  task automatic chk_int(input integer x);
    shortreal got;
    got = $bitstoshortreal(fp32_from_int(32'(x)));
    checks++;
    if (got != shortreal'(x)) begin errors++;
      if (errors <= 10) $display("  INT %0d -> %g", x, got); end
  endtask

  initial begin
    integer i; shortreal ra, rb;
    // exact / corner cases
    chk_mul(1.0, 1.0); chk_mul(2.0, 0.5); chk_mul(-3.0, 4.0); chk_mul(0.0, 5.0);
    chk_mul(-1.5, -2.0);
    chk_add(1.0, 1.0); chk_add(1.5, -0.5); chk_add(-2.0, -3.0); chk_add(100.0, 0.001);
    chk_add(3.0, -3.0); chk_add(0.0, 7.0); chk_add(-5.0, 2.0);
    for (i = -130; i <= 130; i = i + 1) chk_int(i);
    // randomized (varied magnitudes/signs)
    for (i = 0; i < N; i = i + 1) begin
      ra = shortreal'($itor($random % 100000) / 137.0);
      rb = shortreal'($itor($random % 100000) / 911.0);
      chk_mul(ra, rb);
      chk_add(ra, rb);
      chk_add(ra, shortreal'($itor($random % 100000) / 7.0));   // alignment stress
    end
    // Leaky activation: x for x >= 0, x / 8 below, flushed to signed zero under 2^-126
    if ($bitstoshortreal(fp32_leaky($shortrealtobits(shortreal'(-2.0)))) != -0.25) errors++;
    if ($bitstoshortreal(fp32_leaky($shortrealtobits(shortreal'(2.5)))) != 2.5) errors++;
    if (fp32_leaky(32'h8000_0000) !== 32'h8000_0000) errors++;               // -0
    if (fp32_leaky(32'h0000_0000) !== 32'h0000_0000) errors++;               // +0
    if (fp32_leaky(32'h8180_0000) !== 32'h8000_0000) errors++;               // -2^-124 / 8 flushes
    if (fp32_leaky(32'h8200_0000) !== 32'h8080_0000) errors++;               // -2^-123 / 8 = -2^-126
    if (fp32_gt0($shortrealtobits(shortreal'(0.5)))  !== 1'b1) errors++;
    if (fp32_gt0($shortrealtobits(shortreal'(-0.5))) !== 1'b0) errors++;
    if (fp32_gt0(32'h0)                              !== 1'b0) errors++;
    checks += 9;

    if (errors == 0) $display("TB tb_fp32_ops: PASS (%0d checks)", checks);
    else             $display("TB tb_fp32_ops: FAIL (errors=%0d / %0d checks)", errors, checks);
    $finish;
  end
endmodule
