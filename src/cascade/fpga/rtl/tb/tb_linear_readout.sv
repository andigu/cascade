// tb_linear_readout.sv — linear_readout against a golden tree with the same
// reduction order and weights, bit for bit. The testbench drives an II = 1
// stream and checks each logit and decision on valid_out against a
// scoreboard.
`timescale 1ns/1ps
module tb_linear_readout;
  import decoder_pkg::*;
  import fp32_pkg::*;
  localparam int IN = decoder_params_pkg::PARAM_GRU_HIDDEN;
  localparam int N  = 50;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, vo, dec;
  logic [IN*32-1:0] h;
  logic [31:0]      lg;

  linear_readout #(.IN(IN)) dut
    (.clk(clk), .rst_n(rst_n), .valid_in(vin), .h(h),
     .logit(lg), .decision(dec), .valid_out(vo));

  // IEEE-754 single operators, round to nearest even, flush to zero (DSPFP32).
  function automatic logic [31:0] gmul(input logic [31:0] xa, input logic [31:0] xb);
    return fp32_ftz($shortrealtobits($bitstoshortreal(xa) * $bitstoshortreal(xb)));
  endfunction
  function automatic logic [31:0] gadd(input logic [31:0] xa, input logic [31:0] xb);
    return fp32_ftz($shortrealtobits($bitstoshortreal(xa) + $bitstoshortreal(xb)));
  endfunction

  function automatic logic [31:0] tree_sum(input logic [64*32-1:0] p, input int n);
    logic [31:0] lvl [64];
    int cnt, k;
    for (k = 0; k < 64; k++) lvl[k] = (k < n) ? p[k*32 +: 32] : 32'h0;
    cnt = n;
    while (cnt > 1) begin
      for (k = 0; k < cnt/2; k++) lvl[k] = gadd(lvl[2*k], lvl[2*k+1]);
      if (cnt % 2) lvl[cnt/2] = lvl[cnt-1];   // an odd level passes its last term on
      cnt = (cnt + 1) / 2;
    end
    tree_sum = lvl[0];
  endfunction

  // scoreboard: push golden on drive, pop on valid_out (latency-agnostic)
  logic [31:0] elg [$];
  logic        edec [$];
  logic [31:0] xl;
  logic        xd;
  int errors = 0, recv = 0;
  always @(posedge clk) if (rst_n && vo) begin
    xl = elg.pop_front(); xd = edec.pop_front(); recv++;
    if (lg  !== xl) begin errors++; if (errors <= 5) $display("  logit MISMATCH #%0d got %h exp %h", recv, lg, xl); end
    if (dec !== xd) begin errors++; if (errors <= 5) $display("  decision MISMATCH #%0d got %b exp %b", recv, dec, xd); end
  end

  initial begin
    integer step, i;
    logic [64*32-1:0] prods;
    logic [31:0]      ts, acc;
    logic             gdec;

    rst_n = 0; vin = 0; for (i = 0; i < IN; i++) h[i*32 +: 32] = 32'h0;
    repeat (12) @(negedge clk); rst_n = 1; @(negedge clk);   // past the 100 ns xsim global set/reset

    for (step = 0; step < N; step++) begin
      for (i = 0; i < IN; i++)
        h[i*32 +: 32] = $shortrealtobits(shortreal'($itor($random % 100) / 50.0));
      for (i = 0; i < IN; i++) prods[i*32 +: 32] = gmul(dut.Wr[i], h[i*32 +: 32]);
      ts   = tree_sum(prods, IN);
      acc  = gadd(ts, dut.br);
      gdec = fp32_gt0(acc);
      elg.push_back(acc); edec.push_back(gdec);
      vin = 1; @(negedge clk);
    end
    vin = 0;
    repeat (8 * $clog2(IN) + 32) @(negedge clk);    // drain the pipeline

    if (errors == 0 && recv == N) $display("TB tb_linear_readout: PASS (%0d steps)", recv);
    else                          $display("TB tb_linear_readout: FAIL (errors=%0d recv=%0d)", errors, recv);
    $finish;
  end
endmodule
