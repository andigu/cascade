// tb_skip_fifo.sv — the skip path delays every input by exactly DEPTH cycles.
`timescale 1ns/1ps
module tb_skip_fifo;
  import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*;
  localparam int DEPTH = 5, NVEC = 200;

  logic clk = 0; always #5 clk = ~clk;
  logic [PIX_W-1:0] din, dout;

  skip_fifo #(.DEPTH(DEPTH)) dut (.clk(clk), .din(din), .dout(dout));

  logic [PIX_W-1:0] sent [NVEC];
  int errors = 0;

  initial begin
    din = '0;
    for (int i = 0; i < NVEC + DEPTH; i++) begin
      if (i < NVEC) begin
        sent[i] = '0;
        sent[i][31:0] = $random;
        sent[i][PIX_W-1 -: 8] = i[7:0];
        din = sent[i];
      end
      @(posedge clk); #1;
      if (i + 1 >= DEPTH && i + 1 - DEPTH < NVEC && dout !== sent[i + 1 - DEPTH]) errors++;
    end
    if (errors == 0) $display("TB tb_skip_fifo: PASS (%0d vectors, delay %0d)", NVEC, DEPTH);
    else             $display("TB tb_skip_fifo: FAIL (errors=%0d)", errors);
    $finish;
  end
endmodule
