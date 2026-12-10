// tb_monarch.sv — proves that the valid_out of monarch (SERIAL 0, the parallel
// form) is aligned with its data output. The cores have no valid port, so monarch_core_lat() must
// equal the true register latency of the expand and contract cores and the
// expand requant. Method: settle the real stage to capture monarch(X), then drive a
// single-cycle impulse and check the lone valid_out pulse lands on the exact
// cycle dout == monarch(X). A wrong latency makes the pulse land on a
// neighbouring (monarch(0)) cycle -> FAIL.
`timescale 1ns/1ps
module tb_monarch;
  import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*;
  localparam int BLK = 1;
  localparam int CL  = monarch_core_lat(BLK);  // this block's true core latency

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, vo;
  logic [PIX_W-1:0] din;
  logic [H*MONARCH_ACC_W-1:0] dout;

  monarch #(.BLOCK(BLK), .E_LAT(CL - SHIFT_REQUANT_LAT), .C_LAT(0)) dut
    (.clk(clk), .rst_n(rst_n), .valid_in(vin), .din(din), .dout(dout), .valid_out(vo));

  logic [PIX_W-1:0] X;
  logic [H*MONARCH_ACC_W-1:0] golden_mon;
  int errors = 0, pulse_cnt = 0, i;

  initial begin
    // a nonzero test vector so monarch(X) != monarch(0)
    for (i = 0; i < H; i++) X[i*ACT_W +: ACT_W] = ACT_W'(3*i - 17);

    rst_n = 0; vin = 0; din = '0;
    repeat (3) @(negedge clk); rst_n = 1;

    // Phase 1: stream X constant, let the core settle -> monarch(X)
    din = X; vin = 1;
    repeat (100) @(negedge clk);
    golden_mon = dout;

    // flush the pipeline back to monarch(0)
    din = '0; vin = 0;
    repeat (100) @(negedge clk);

    // Phase 2: single-cycle impulse of X
    @(negedge clk); din = X; vin = 1;
    @(negedge clk); din = '0; vin = 0;

    // watch the lone valid_out pulse; dout there must equal monarch(X)
    for (i = 0; i < 100; i++) begin
      @(negedge clk);
      if (vo) begin
        pulse_cnt++;
        if (dout !== golden_mon) begin
          errors++;
          $display("  MISALIGNED: valid_out pulse but dout=%h != monarch(X)=%h", dout, golden_mon);
        end
      end
    end

    if (pulse_cnt != 1) begin errors++; $display("  BAD PULSE COUNT: got %0d, expected 1", pulse_cnt); end

    if (errors == 0) $display("TB tb_monarch: PASS (valid_out aligned with dout at latency %0d)", CL);
    else             $display("TB tb_monarch: FAIL (errors=%0d)", errors);
    $finish;
  end
endmodule
