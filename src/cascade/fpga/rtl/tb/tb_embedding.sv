// tb_embedding.sv - numerical check against decoder_params_pkg, in both forms:
// the direct lookup (GROUP_CH 0, latency 1) and the code copies (GROUP_CH 8,
// CODE_KEEP, latency 2). Each output valid must follow its input valid by
// the form's latency.
`timescale 1ns/1ps
module tb_embedding;
  import decoder_pkg::*;
  import decoder_params_pkg::*;
  localparam int NVEC = 64;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin;
  logic [1:0] syn;
  logic vo0, vo1;
  logic [PIX_W-1:0] pix0, pix1;

  embedding #(.CODE_W(2)) dut_direct
    (.clk(clk), .rst_n(rst_n), .valid_in(vin), .code(syn), .pixel_out(pix0), .valid_out(vo0));
  embedding #(.CODE_W(2), .GROUP_CH(8), .CODE_KEEP(1'b1)) dut_copies
    (.clk(clk), .rst_n(rst_n), .valid_in(vin), .code(syn), .pixel_out(pix1), .valid_out(vo1));

  // The input valid delayed 1 and 2 cycles.
  logic v1, v2;
  always @(posedge clk) begin
    v1 <= rst_n && vin;
    v2 <= v1;
  end

  logic [PIX_W-1:0] expected_q0 [$], expected_q1 [$];
  int errors = 0;
  int recv [2] = '{0, 0};

  function automatic logic [PIX_W-1:0] expected_pixel(input logic [1:0] code);
    logic [PIX_W-1:0] value;
    for (int c = 0; c < H; c++)
      value[c*ACT_W +: ACT_W] = decoder_embedding(int'(code), c);
    return value;
  endfunction

  always @(negedge clk) if (rst_n) begin
    if (vo0 !== v1 || vo1 !== v2) begin
      errors++;
      if (errors <= 5) $display("  valid timing: direct %b (expect %b), copies %b (expect %b)", vo0, v1, vo1, v2);
    end
    if (vo0) begin
      recv[0]++;
      if (pix0 !== expected_q0.pop_front()) begin
        errors++;
        if (errors <= 5) $display("  direct mismatch got=%h", pix0);
      end
    end
    if (vo1) begin
      recv[1]++;
      if (pix1 !== expected_q1.pop_front()) begin
        errors++;
        if (errors <= 5) $display("  copies mismatch got=%h", pix1);
      end
    end
  end

  initial begin
    rst_n = 0; vin = 0; syn = 0;
    repeat (3) @(negedge clk); rst_n = 1;
    for (int i = 0; i < NVEC; i++) begin
      syn = i[1:0]; vin = (i % 5) != 3;
      if (vin) begin
        expected_q0.push_back(expected_pixel(syn));
        expected_q1.push_back(expected_pixel(syn));
      end
      @(negedge clk);
    end
    vin = 0; repeat (4) @(negedge clk);
    if (errors == 0 && recv[0] > 0 && recv[0] == recv[1])
      $display("TB tb_embedding: PASS (%0d table lookups per form)", recv[0]);
    else
      $display("TB tb_embedding: FAIL (errors=%0d recv=%0d/%0d)", errors, recv[0], recv[1]);
    $finish;
  end
endmodule
