// tb_dsp58_dot3.sv — one DSP58 three-term dot product with its cascade input.
//
// The a/b path has latency 3 (AREG/BREG, MREG, PREG), and pcin enters the
// PREG adder (latency 1). The testbench compares the DUT with an independent
// model of that pipeline, cycle for cycle, on an II = 1 random stream. A
// second phase checks that a low CE freezes the pipeline.
//
// golden (per stage): a,b --AREG/BREG--> products --MREG--> (+ pcin live) --PREG.
`timescale 1ns/1ps
module tb_dsp58_dot3;
  import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*;
  localparam int ACCW = 58;
  localparam int T    = 500;       // streamed vectors

  logic clk = 0; always #5 clk = ~clk;
  logic ce;
  logic [3*ACT_W-1:0]     a;
  logic [3*W_W-1:0]       b;
  logic signed [ACCW-1:0] pcin, pcout, pcout_first;

  dsp58_dot3 dut (.clk(clk), .ce(ce), .a(a), .b(b), .pcin(pcin), .pcout(pcout));
  dsp58_dot3 #(.USE_PCIN(1'b0)) dut_first (
    .clk(clk), .ce(ce), .a(a), .b(b), .pcin(pcin), .pcout(pcout_first)
  );

  // ---- independent SHADOW of the DSP58 internal pipeline (the spec) ----
  // a/b latency 3 (AREG+MREG+PREG), pcin latency 1 (live into PREG ALU).
  logic [3*ACT_W-1:0]     a_rm;
  logic [3*W_W-1:0]       b_rm;
  logic signed [ACCW-1:0] m_rm, pout_m, pout_first_m;

  function automatic logic signed [ACCW-1:0] dotp(input logic [3*ACT_W-1:0] av,
                                                  input logic [3*W_W-1:0]   bv);
    dotp = $signed(av[0*ACT_W +: ACT_W]) * $signed(bv[0*W_W +: W_W])
         + $signed(av[1*ACT_W +: ACT_W]) * $signed(bv[1*W_W +: W_W])
         + $signed(av[2*ACT_W +: ACT_W]) * $signed(bv[2*W_W +: W_W]);
  endfunction

  always_ff @(posedge clk) if (ce) begin
    a_rm <= a;  b_rm <= b;                  // AREG / BREG
    m_rm <= dotp(a_rm, b_rm);               // MREG
    pout_m <= pcin + m_rm;                  // PREG (pcin live), ACCW two's-complement wrap
    pout_first_m <= m_rm;                    // first-stage PREG (Z mux selects zero)
  end

  int errors = 0, checks = 0, cyc = 0;
  logic sampling = 0;
  always @(negedge clk) if (sampling) begin
    cyc++;
    if (cyc > 4) begin                      // warmup: let the 3-stage pipe fill
      checks++;
      if (pcout !== pout_m) begin
        errors++;
        if (errors <= 5)
          $display("  MISMATCH @cyc %0d: dut=%0d model=%0d", cyc, $signed(pcout), $signed(pout_m));
      end
      if (pcout_first !== pout_first_m) begin
        errors++;
        if (errors <= 5)
          $display("  FIRST-STAGE MISMATCH @cyc %0d: dut=%0d model=%0d", cyc,
                   $signed(pcout_first), $signed(pout_first_m));
      end
    end
  end

  initial begin
    logic signed [ACCW-1:0] held, held_first;
    a = 0; b = 0; pcin = 0; ce = 1;
    repeat (3) @(negedge clk);

    // ---- Phase 1: II=1 stream, distinct vector every cycle, vs shadow ----
    sampling = 1;
    repeat (T) begin
      a = $random; b = $random; pcin = {$random, $random};
      @(negedge clk);
    end
    sampling = 0;
    if (checks > T/2 && errors == 0)
      $display("  asymmetric pipeline (a/b lat 3, pcin lat 1) + II=1 + correctness verified over %0d cycles", checks);
    else if (errors)
      $display("  FAIL: %0d/%0d cycles mismatched the spec pipeline model", errors, checks);

    // ---- Phase 2: CE freezes the pipeline ----
    a = {8'sd5,8'sd5,8'sd5}; b = {8'sd3,8'sd3,8'sd3}; pcin = 100; ce = 1;
    repeat (6) @(negedge clk);
    held = pcout;
    held_first = pcout_first;
    ce = 0; a = '1; b = '1; pcin = -777;    // scramble inputs while stalled
    repeat (5) begin
      @(negedge clk);
      if (pcout !== held || pcout_first !== held_first) errors++;
    end
    if (pcout !== held || pcout_first !== held_first)
      $display("  FAIL: output moved while ce=0 (CE-stall broken)");
    ce = 1;

    if (errors == 0) $display("TB tb_dsp58_dot3: PASS");
    else             $display("TB tb_dsp58_dot3: FAIL (errors=%0d)", errors);
    $finish;
  end
endmodule
