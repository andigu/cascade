// latency_probe.svh — the decision latency of the co-simulation testbenches
// (tb_decoder_cosim, tb_color_cosim, tb_bb_cosim): one definition for every code.
//
// The including module declares clk and rst_n and defines two expressions
// before the `include:
//   LP_IN   high before the rising edge at which the DUT registers the
//           shot's last input word;
//   LP_OUT  high before a rising edge at which a register can capture a
//           decision with its valid high (the DUT's decision valid output).
// The probe numbers the rising edges of clk from 1. lp_in_edge holds the
// last edge at which LP_IN was high, lp_out_edge the last edge at which
// LP_OUT was high. lp_start clears both, and lp_report writes them as one
// trace line
//
//   #edges <in-edge> <out-edge>
//
// and the cosim harness (cascade/fpga/cosim/harness.py) takes the decision latency
// as out-edge - in-edge clock cycles. Both expressions are read before the
// edge's nonblocking updates, so they see the values that the edge samples.
integer lp_edge = 0;
integer lp_in_edge = 0;
integer lp_out_edge = 0;

always @(posedge clk) begin
  lp_edge = lp_edge + 1;
  if (rst_n && (`LP_IN) === 1'b1) lp_in_edge = lp_edge;
  if (rst_n && (`LP_OUT) === 1'b1) lp_out_edge = lp_edge;
end

// Forget the edges of earlier shots: call it before a shot's first input word.
task automatic lp_start;
  lp_in_edge = 0;
  lp_out_edge = 0;
endtask

// Write the edges of the last shot to the trace `fd`. The shot must have an
// input edge, and a decision must follow it.
task automatic lp_report(input integer fd);
  if (lp_in_edge == 0 || lp_out_edge <= lp_in_edge)
    $fatal(1, "no decision after the last input word (edges %0d, %0d)", lp_in_edge, lp_out_edge);
  $fwrite(fd, "#edges %0d %0d\n", lp_in_edge, lp_out_edge);
endtask
