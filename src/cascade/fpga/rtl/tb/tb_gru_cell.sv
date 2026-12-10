// tb_gru_cell.sv — gru_cell with the parameters of the generated package
// against the GRU input and state of the NumPy oracle tail (np_tail), which
// tests/fpga/test_cosim.py writes to x.mem and h.mem.
// The tail form (fold, engines, lanes, fast loop, IH fold, control copies)
// is that of decoder_top on the same surface package.
//
// The testbench sends one round every PERIOD cycles; the first round clears
// the state. It checks that valid_out rises once per round, at the same
// latency in every round, and that h equals the reference state of that
// round, bit for bit. It prints the latency. +vectors=<dir> names the
// directory of x.mem and h.mem (default gru_vectors).
`timescale 1ns/1ps
module tb_gru_cell;
  import decoder_pkg::*;
  import decoder_params_pkg::*;
  import surface_pkg::*;
  localparam int IN = H;
  localparam int HID = PARAM_GRU_HIDDEN;
  localparam int R = 6;            // rounds in x.mem and h.mem
  localparam int PERIOD = 400;     // cycles between rounds

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, clr, vo;
  logic [IN*32-1:0] x;
  logic [HID*32-1:0] h;
  logic [IN*32-1:0] xv [R];
  logic [HID*32-1:0] hv [R];

  gru_cell #(.IN(IN), .HID(HID), .FOLD_GATES(GRU_FOLD_GATES),
             .P_ENGINES(PARAM_TAIL_P_ENGINES), .H_LANES(PARAM_TAIL_H_LANES),
             .ELEM_FUSE(PARAM_TAIL_FAST_LOOP != 0), .LUT_FAST(PARAM_TAIL_FAST_LOOP != 0),
             .ROUND_CYCLES(ROUND_CYCLES), .CTRL_COPIES(1'b1),
             .IH_FOLD(PARAM_TAIL_IH_FOLD != 0), .IH_ON_P(PARAM_TAIL_IH_ON_P != 0),
             .OPND_REG(PARAM_TAIL_OPND_REG != 0))
    dut (.clk(clk), .rst_n(rst_n), .valid_in(vin), .clear(clr), .x(x), .h(h), .valid_out(vo));

  int cycle = 0, sent_at = 0, lat = -1, recv = 0, errors = 0;
  always @(posedge clk) begin
    cycle <= cycle + 1;
    if (rst_n && vo) begin
      if (recv < R) begin
        if (lat < 0) lat = cycle - sent_at;
        else if (cycle - sent_at != lat) begin
          errors++; $display("  round %0d: latency %0d, round 0 had %0d", recv, cycle - sent_at, lat);
        end
        if (h !== hv[recv]) begin
          errors++; if (errors <= 5) $display("  round %0d: h MISMATCH", recv);
        end
      end
      recv++;
    end
  end

  initial begin
    string dir;
    if (!$value$plusargs("vectors=%s", dir)) dir = "gru_vectors";
    $readmemh({dir, "/x.mem"}, xv);
    $readmemh({dir, "/h.mem"}, hv);
    rst_n = 0; vin = 0; clr = 0; x = '0;
    repeat (12) @(negedge clk);   // past the 100 ns xsim global set/reset
    rst_n = 1;
    repeat (2) @(negedge clk);
    for (int t = 0; t < R; t++) begin
      x = xv[t]; vin = 1; clr = (t == 0); sent_at = cycle;
      @(negedge clk);
      vin = 0; clr = 0;
      repeat (PERIOD - 1) @(negedge clk);
    end
    if (errors == 0 && recv == R) $display("TB tb_gru_cell: PASS (%0d rounds, latency %0d)", recv, lat);
    else $display("TB tb_gru_cell: FAIL (errors=%0d recv=%0d latency=%0d)", errors, recv, lat);
    $finish;
  end
endmodule
