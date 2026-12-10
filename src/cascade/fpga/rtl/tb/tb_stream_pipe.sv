`timescale 1ns/1ps
// tb_stream_pipe: three parameter sets of stream_pipe against a shift-register
// model. Each output (out_valid, out_data, out_meta, stage_valid)
// must equal the input delayed by its stage count; valids are 0 in reset.
//   A: W 16, META_W 4, DEPTH 4, KEEP_MASK 0000 (the BB stream pipes)
//   B: W 8, no meta, DEPTH 3, KEEP_MASK 011 (a link RX)
//   C: W 8, no meta, DEPTH 1, KEEP_MASK 1 (a link TX)
module tb_stream_pipe;
  localparam int N = 8;  // model depth, more than every DEPTH + 1
  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, in_valid;
  logic [15:0] in_data;
  logic [3:0] in_meta;
  int errors = 0;

  logic        a_v; logic [15:0] a_d; logic [3:0] a_m; logic [3:0] a_sv;
  logic        b_v; logic [7:0]  b_d; logic       b_m; logic [2:0] b_sv;
  logic        c_v; logic [7:0]  c_d; logic       c_m; logic [0:0] c_sv;

  stream_pipe #(.W(16), .META_W(4), .DEPTH(4), .KEEP_MASK(0)) u_a (
    .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_data(in_data), .in_meta(in_meta),
    .out_valid(a_v), .out_data(a_d), .out_meta(a_m), .stage_valid(a_sv));
  stream_pipe #(.W(8), .DEPTH(3), .KEEP_MASK(3)) u_b (
    .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_data(in_data[7:0]), .in_meta(1'b0),
    .out_valid(b_v), .out_data(b_d), .out_meta(b_m), .stage_valid(b_sv));
  stream_pipe #(.W(8), .DEPTH(1), .KEEP_MASK(1)) u_c (
    .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_data(in_data[7:0]), .in_meta(1'b0),
    .out_valid(c_v), .out_data(c_d), .out_meta(c_m), .stage_valid(c_sv));

  // Model: mv[k], md[k], mm[k] = the input k cycles ago (valid 0 in reset).
  logic        mv [N];
  logic [15:0] md [N];
  logic [3:0]  mm [N];

  task automatic check(input string what, input logic [15:0] got, input logic [15:0] want);
    if (got !== want) begin
      errors++;
      if (errors < 10) $display("  %s: got %h, want %h at %0t", what, got, want, $time);
    end
  endtask

  always @(posedge clk) begin
    for (int k = N - 1; k > 1; k--) begin
      mv[k] = mv[k-1]; md[k] = md[k-1]; mm[k] = mm[k-1];
    end
    mv[1] = rst_n && in_valid; md[1] = in_data; mm[1] = in_meta;
    // The model valid of k >= 2 stages also clears in reset.
    if (!rst_n) for (int k = 2; k < N; k++) mv[k] = 1'b0;
    #1;
    check("A valid", a_v, mv[4]);
    if (mv[4]) begin check("A data", a_d, md[4]); check("A meta", a_m, mm[4]); end
    for (int k = 0; k < 4; k++) check($sformatf("A stage_valid[%0d]", k), a_sv[k], mv[k+1]);
    check("B valid", b_v, mv[3]);
    if (mv[3]) check("B data", b_d, md[3][7:0]);
    check("B meta", b_m, 1'b0);
    for (int k = 0; k < 3; k++) check($sformatf("B stage_valid[%0d]", k), b_sv[k], mv[k+1]);
    check("C valid", c_v, mv[1]);
    if (mv[1]) check("C data", c_d, md[1][7:0]);
    check("C stage_valid", c_sv, mv[1]);
  end

  initial begin
    rst_n = 0; in_valid = 0; in_data = 0; in_meta = 0;
    for (int k = 0; k < N; k++) begin mv[k] = 0; md[k] = 0; mm[k] = 0; end
    repeat (3) @(negedge clk);
    in_valid = 1;  // valid during reset must not pass
    repeat (2) @(negedge clk);
    rst_n = 1;
    for (int i = 0; i < 200; i++) begin
      in_valid = $random;
      in_data = $random;
      in_meta = $random;
      if (i == 120) rst_n = 0;  // a reset in the middle of a stream
      if (i == 123) rst_n = 1;
      @(negedge clk);
    end
    in_valid = 0;
    repeat (6) @(negedge clk);
    if (errors == 0) $display("TB tb_stream_pipe: PASS");
    else $display("TB tb_stream_pipe: FAIL (errors=%0d)", errors);
    $finish;
  end
endmodule
