// tb_delay_line.sv — exhaustive TB for the matched-latency delay helper.
// Coverage: DELAY=0 passthrough, DELAY=N, directed patterns (zeros/ones/ramp/
// alternating) + random, every-cycle compare against a reference shift model.
`timescale 1ns/1ps
module tb_delay_line;
  localparam int WIDTH = 8;
  localparam int D     = 4;
  localparam int NVEC  = 400;

  logic clk = 0; always #5 clk = ~clk;
  logic [WIDTH-1:0] din, dout0, doutD, doutP;

  delay_line #(.WIDTH(WIDTH), .DELAY(0)) dut0 (.clk(clk), .din(din), .dout(dout0));
  delay_line #(.WIDTH(WIDTH), .DELAY(D)) dutD (.clk(clk), .din(din), .dout(doutD));
  delay_line #(.WIDTH(WIDTH), .DELAY(D), .PRESERVE(1'b1)) dutP
    (.clk(clk), .din(din), .dout(doutP));

  logic [WIDTH-1:0] ref_q [$];
  int errors = 0, checks = 0;
  logic dut0_check_en = 0;

  always @(posedge clk) begin
    // DELAY=0 must equal din combinationally (pre-edge value)
    // DELAY=D: dout == din from D cycles ago
    if (dut0_check_en) begin
      checks++;
      if (dout0 !== din) errors++;       // passthrough
    end
    ref_q.push_back(din);
    if (ref_q.size() > D) begin
      logic [WIDTH-1:0] exp; exp = ref_q[0]; void'(ref_q.delete(0));
      checks++;
      if (doutD !== exp) errors++;
      checks++;
      if (doutP !== exp) errors++;
    end
  end

  task drive(input [WIDTH-1:0] v); din = v; @(negedge clk); endtask

  initial begin
    int i;
    din = '0; @(negedge clk); @(negedge clk);
    dut0_check_en = 1;
    // directed
    drive(8'h00); drive(8'hFF); drive(8'h7F); drive(8'h80);
    for (i = 0; i < 16; i++) drive(i[7:0]);                 // ramp
    for (i = 0; i < 16; i++) drive(i[0] ? 8'hAA : 8'h55);   // alternating
    // random
    for (i = 0; i < NVEC; i++) drive($random);
    repeat (D+2) @(negedge clk);
    if (errors == 0 && checks > NVEC)
      $display("TB tb_delay_line: PASS (%0d checks)", checks);
    else
      $display("TB tb_delay_line: FAIL (errors=%0d checks=%0d)", errors, checks);
    $finish;
  end
endmodule
