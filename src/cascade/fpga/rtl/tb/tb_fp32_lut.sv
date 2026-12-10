// tb_fp32_lut.sv — proves that fp32_lut gives the table entry of the rounded
// grid index of its input, FP_LAT + 2 + OUT_REGS cycles later:
//
//   y(t) = TABLE[clip(rint(x(t - LAT) * 2^FRAC), -512, 511) + 512]
//
// rint rounds half to even; zero and subnormal inputs give index 512. Four
// instances (sigmoid and tanh, FAST 0, OUT_REGS 1 and 2) take a new
// random input every cycle, near the table range and beyond it. The tables
// come from the generated package (decoder_params_pkg). The testbench prints
// the first mismatches of each instance with their cycle, so two simulators
// (or two simulation models of fp32_macc_hw) can be compared line by line.
`timescale 1ns/1ps
module tb_fp32_lut;
  import decoder_params_pkg::*;
  import fp32_pkg::*;
  localparam int T = 4000;
  localparam int NI = 4;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;
  logic [31:0] x;
  logic [31:0] y [NI];
  int cycle = 0;

  fp32_lut #(.TANH(1'b0)) u0 (.clk(clk), .rst_n(rst_n), .x(x), .y(y[0]));
  fp32_lut #(.TANH(1'b1)) u1 (.clk(clk), .rst_n(rst_n), .x(x), .y(y[1]));
  fp32_lut #(.TANH(1'b0), .OUT_REGS(2)) u2 (.clk(clk), .rst_n(rst_n), .x(x), .y(y[2]));
  fp32_lut #(.TANH(1'b1), .OUT_REGS(2)) u3 (.clk(clk), .rst_n(rst_n), .x(x), .y(y[3]));

  // Instances 0 and 1 have OUT_REGS 1, instances 2 and 3 OUT_REGS 2.
  function automatic int lat(input int i);
    return FP_LAT + 2 + (i < 2 ? 1 : 2);
  endfunction

  function automatic int frac(input int i);
    return (i % 2) ? TANH_FRAC : SIG_FRAC;
  endfunction

  // rint (half to even) of x * 2^f, clipped to -512..511, plus 512
  function automatic int gindex(input logic [31:0] xv, input int f);
    real t, fl, d;
    int k;
    if (xv[30:23] == 8'd0) return 512;                  // zero or subnormal: flush to zero
    t = $bitstoshortreal(xv) * (2.0 ** f);
    if (t > 1.0e6) return 1023;
    if (t < -1.0e6) return 0;
    fl = $floor(t);
    d = t - fl;
    k = int'(fl);
    if (d > 0.5 || (d == 0.5 && (k % 2 != 0))) k = k + 1;
    if (k < -512) k = -512;
    if (k > 511) k = 511;
    return k + 512;
  endfunction

  function automatic logic [31:0] golden(input int i, input logic [31:0] xv);
    int g;
    g = gindex(xv, frac(i));
    return (i % 2) ? tanh_lut(g) : sig_lut(g);
  endfunction

  // inputs near the table range (|x * 2^FRAC| up to about 2^11), and a few
  // far beyond it (saturation on the sign)
  function automatic logic [31:0] randx();
    logic s; logic [7:0] e; logic [22:0] m;
    s = $random; m = $random;
    case ({$random} % 8)
      0:       e = 8'(100 + ({$random} % 40));            // tiny to small
      1:       e = 8'(140 + ({$random} % 20));            // saturating
      default: e = 8'(110 + ({$random} % 25));            // the table range
    endcase
    return {s, e, m};
  endfunction

  logic [31:0] xhist [T + 64];
  int errors [NI];
  int checked = 0;

  always @(posedge clk) if (rst_n) begin
    xhist[cycle] = x;
    for (int i = 0; i < NI; i++)
      if (cycle >= lat(i) + 12 && cycle < T) begin   // inputs from past the 100 ns xsim global set/reset
        logic [31:0] want;
        want = golden(i, xhist[cycle - lat(i)]);
        if (y[i] !== want) begin
          errors[i]++;
          if (errors[i] <= 5)
            $display("  MISMATCH u%0d cycle %0d x(t-%0d)=%h got %h exp %h",
                     i, cycle, lat(i), xhist[cycle - lat(i)], y[i], want);
        end
      end
    if (cycle >= FP_LAT + 15 && cycle < T) checked++;
    cycle <= cycle + 1;
  end

  initial begin
    int total;
    for (int i = 0; i < NI; i++) errors[i] = 0;
    rst_n = 0; x = 32'h0;
    repeat (3) @(negedge clk); rst_n = 1;
    while (cycle < T + 10) begin
      x = randx();
      @(negedge clk);
    end
    total = 0;
    for (int i = 0; i < NI; i++) begin
      $display("  u%0d (%s, latency %0d): %0d mismatches", i, (i % 2) ? "tanh" : "sigmoid",
               lat(i), errors[i]);
      total += errors[i];
    end
    if (total == 0) $display("TB tb_fp32_lut: PASS (%0d cycles x %0d instances)", checked, NI);
    else            $display("TB tb_fp32_lut: FAIL (%0d mismatches)", total);
    $finish;
  end
endmodule
