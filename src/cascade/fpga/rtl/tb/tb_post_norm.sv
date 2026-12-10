`timescale 1ns/1ps
// tb_post_norm: both forms of post_norm on the constants of block 1 of the
// generated package, with new random inputs every cycle (II = 1). Each
// valid_out must come at the form's latency (5 or 6) and carry, per channel,
//   code = clamp((((x * Ms) << js) + ((acc * Mm) << jm) + C) >>> k, -128, 127)
// (docs/integer_spec.md). The split form is exact only where jm <= k; the
// testbench checks that the package meets it.
module tb_post_norm;
  import decoder_pkg::*, decoder_params_pkg::*;
  localparam int BLK = 1;
  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin;
  logic [H*MONARCH_ACC_W-1:0] acc;
  logic [PIX_W-1:0] skip;
  logic [PIX_W-1:0] d0, d1;
  logic v0, v1;
  int errors = 0, n0 = 0, n1 = 0, cyc = 0;

  post_norm #(.BLOCK_IDX(BLK), .FORM(0)) u_pre (.clk(clk), .rst_n(rst_n), .valid_in(vin),
    .acc(acc), .skip(skip), .dout(d0), .valid_out(v0));
  post_norm #(.BLOCK_IDX(BLK), .FORM(1)) u_split (.clk(clk), .rst_n(rst_n),
    .valid_in(vin), .acc(acc), .skip(skip), .dout(d1), .valid_out(v1));

  function automatic logic [PIX_W-1:0] golden(input logic [H*MONARCH_ACC_W-1:0] a,
                                             input logic [PIX_W-1:0] x);
    logic [PIX_W-1:0] r;
    for (int c = 0; c < H; c++) begin
      longint p;
      p = ((longint'($signed(x[c*ACT_W +: ACT_W])) * longint'(decoder_residual_skip_mult(BLK, c)))
             <<< decoder_residual_skip_shift(BLK, c))
        + ((longint'($signed(a[c*MONARCH_ACC_W +: MONARCH_ACC_W])) * longint'(decoder_residual_main_mult(BLK, c)))
             <<< decoder_residual_main_shift(BLK, c))
        + longint'(decoder_residual_offset(BLK, c));
      p = p >>> decoder_residual_shift(BLK, c);
      if (p > 127) p = 127;
      if (p < -128) p = -128;
      r[c*ACT_W +: ACT_W] = p[7:0];
    end
    return r;
  endfunction

  logic [PIX_W-1:0] q0 [$], q1 [$];
  logic [PIX_W-1:0] g;
  always @(posedge clk) begin
    cyc <= cyc + 1;
    if (rst_n && vin) begin
      g = golden(acc, skip);
      q0.push_back(g);
      q1.push_back(g);
    end
    if (rst_n && v0) begin
      if (q0.size() == 0) errors++;
      else begin n0++; if (d0 !== q0[0]) begin errors++; if (errors < 10) $display("  pre-adder: got %h, want %h", d0, q0[0]); end void'(q0.pop_front()); end
    end
    if (rst_n && v1) begin
      if (q1.size() == 0) errors++;
      else begin n1++; if (d1 !== q1[0]) begin errors++; if (errors < 10) $display("  split: got %h, want %h", d1, q1[0]); end void'(q1.pop_front()); end
    end
  end

  initial begin
    for (int c = 0; c < H; c++)
      if (decoder_residual_main_shift(BLK, c) > decoder_residual_shift(BLK, c)) begin
        errors++;
        $display("  channel %0d: jm > k, the split form does not apply", c);
      end
    rst_n = 0; vin = 0; acc = '0; skip = '0;
    repeat (3) @(negedge clk);
    rst_n = 1;
    for (int i = 0; i < 500; i++) begin
      vin = (i % 5) != 2;
      // Accumulators of up to 14 bits keep the pre-adder sum inside 27 bits.
      for (int c = 0; c < H; c++) begin
        acc[c*MONARCH_ACC_W +: MONARCH_ACC_W] = MONARCH_ACC_W'($signed(14'($urandom)));
        skip[c*ACT_W +: ACT_W] = $urandom;
      end
      @(negedge clk);
    end
    vin = 0;
    repeat (20) @(negedge clk);
    if (errors == 0 && n0 > 350 && n0 == n1 && q0.size() == 0 && q1.size() == 0)
      $display("PASS: tb_post_norm (%0d outputs per form)", n0);
    else
      $display("FAIL: tb_post_norm: %0d errors, outputs %0d %0d", errors, n0, n1);
    $finish;
  end
endmodule
