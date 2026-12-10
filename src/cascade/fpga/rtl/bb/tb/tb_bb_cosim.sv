// tb_bb_cosim.sv — the trace of the BB decoder for the co-simulation
// (`python -m cascade.fpga.cosim bb`).
//
// Plusargs: +stim=<hex file of syndrome codes> +trace=<output> +shots=N
// +frames=T, +link=N for a split build, and +gaps=1 to pause the stream
// between frames at random (seeded), for 0 to 3 frames' worth of cycles. The
// stimulus holds N shots of T frames of BB_S codes. The shots run back to
// back: each starts as soon as the flush of the previous one
// ends. Each probe writes one line per valid transaction:
//
//   <probe> <meta, hex> <data, hex>
//
// The comparator drops pad frames by the meta word and aligns the rest by
// order. The per-logical probes (pool, x0, m, h, logit) print
// {logical, first} as their meta word: the pool sends the logicals in
// completion order, and the comparator keys their rows by (frame, logical).
// A last line `#edges <in> <out>` (tb/latency_probe.svh) gives the edge that
// takes the last shot's last syndrome code and the last edge at which
// out_valid is high. Without +gaps, the flush frames follow at ROUND_CYCLES
// spacing, as on the hardware.
//
// With the define SPLIT=<stream index>, the decoder runs as two FPGAs:
// dut_a holds the half-steps before the split and dut_b the rest. A link of
// +link=N clock cycles (1 to MAX_LINK, default 1) carries the cut stream from
// dut_a to dut_b. The link is a fixed delay on one clock.
`timescale 1ns/1ps
module tb_bb_cosim;
  import decoder_pkg::*, decoder_params_pkg::*, bb_pkg::*;

  localparam int SUM_W = 16;
  localparam int MAX_CODES = 1 << 22;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic rst_n, run, pause, take;
  integer gaps, seed, gap_left;
  logic [1:0] syndrome;
  logic out_valid, out_first, out_decision;
  logic [3:0] out_logical;
  logic [31:0] out_logit;

  // Fewest cycles between frame starts, a build-time define (default 144).
`ifndef ROUND
`define ROUND 144
`endif
`ifdef SPLIT
  localparam int CUT = `SPLIT;
`define HEAD dut_b
`else
  localparam int CUT = PARAM_NUM_LAYERS;
`define HEAD dut_a
`endif
  localparam int MAX_LINK = 256;
  integer link_cycles = 1;
  logic              link_valid;
  logic [PIX_W-1:0]  link_data;
  logic [META_W-1:0] link_meta;

`ifdef SPLIT
  logic a_valid, a_first, a_decision;
  logic [3:0] a_logical;
  logic [31:0] a_logit;
  bb_top #(.SUM_W(SUM_W), .ROUND_CYCLES(`ROUND), .STEP_HI(CUT)) dut_a (
    .clk(clk), .rst_n(rst_n), .run(run), .pause(pause), .syndrome(syndrome), .take(take),
    .out_valid(a_valid), .out_first(a_first), .out_logical(a_logical),
    .out_logit(a_logit), .out_decision(a_decision),
    .link_in_valid(1'b0), .link_in_data('0), .link_in_meta('0),
    .link_out_valid(link_valid), .link_out_data(link_data), .link_out_meta(link_meta)
  );

`define LINK_W (PIX_W+META_W + 1)
`define LINK_TX {link_valid, link_meta, link_data}
`include "link_delay.svh"

  logic b_take;
  bb_top #(.SUM_W(SUM_W), .ROUND_CYCLES(`ROUND), .STEP_LO(CUT)) dut_b (
    .clk(clk), .rst_n(rst_n), .run(1'b0), .pause(1'b0), .syndrome(2'b0), .take(b_take),
    .out_valid(out_valid), .out_first(out_first), .out_logical(out_logical),
    .out_logit(out_logit), .out_decision(out_decision),
    .link_in_valid(link_rx[PIX_W+META_W]), .link_in_meta(link_rx[PIX_W+:META_W]),
    .link_in_data(link_rx[PIX_W-1:0]),
    .link_out_valid(), .link_out_data(), .link_out_meta()
  );
`else
  bb_top #(.SUM_W(SUM_W), .ROUND_CYCLES(`ROUND)) dut_a (
    .clk(clk), .rst_n(rst_n), .run(run), .pause(pause), .syndrome(syndrome), .take(take),
    .out_valid(out_valid), .out_first(out_first), .out_logical(out_logical),
    .out_logit(out_logit), .out_decision(out_decision),
    .link_in_valid(1'b0), .link_in_data('0), .link_in_meta('0),
    .link_out_valid(link_valid), .link_out_data(link_data), .link_out_meta(link_meta)
  );
`endif

  logic [1:0] stim [MAX_CODES];
  string stim_path, trace_path;
  integer shots, frames, fd, ptr, cycle;

  assign syndrome = stim[ptr];

  always @(posedge clk) begin
    cycle <= cycle + 1;
    if (rst_n && take) ptr <= ptr + 1;
  end

  // The decision latency of the last shot (tb/latency_probe.svh): the pad
  // frames of the flush take no code, so the last edge with take high takes
  // the last code.
`define LP_IN take
`define LP_OUT out_valid
`include "latency_probe.svh"

  // Random gaps: pause is high for gap_left cycles after a frame end.
  always @(posedge clk)
    if (!rst_n || gaps == 0) begin
      pause <= 1'b0;
      gap_left <= 0;
    end else if (gap_left > 0) begin
      gap_left <= gap_left - 1;
      pause <= gap_left > 1;
    end else if (dut_a.g_ctrl.u_ctrl.u_rc.frame_end && !dut_a.g_ctrl.u_ctrl.u_rc.flush && $urandom(seed) % 2 == 0) begin
      gap_left <= 1 + $urandom(seed) % (3 * BB_S);
      pause <= 1'b1;
    end

  // The probes of half-step i, in part D.
`define STEP_PROBES(D) \
    always @(posedge clk) if (rst_n) begin \
      if (D.g_step[i].u_hs.dbg_dw_v === 1'b1) \
        $fwrite(fd, "s%0d_dw %h %h\n", i, D.g_step[i].u_hs.dbg_dw_meta, D.g_step[i].u_hs.dw_out); \
      if (D.g_step[i].u_hs.dbg_exp_v === 1'b1) \
        $fwrite(fd, "s%0d_exp %h %h\n", i, D.g_step[i].u_hs.dbg_exp_meta, D.g_step[i].u_hs.dbg_exp); \
      if (D2C && D.g_step[i].u_hs.dbg_acc_v === 1'b1) \
        $fwrite(fd, "s%0d_acc %h %h\n", i, D.g_step[i].u_hs.dbg_acc_meta, D.g_step[i].u_hs.dbg_acc); \
      if (D.sv[i+1] === 1'b1) \
        $fwrite(fd, "s%0d_out %h %h\n", i, D.sm[i+1], D.sd[i+1]); \
    end
  for (genvar i = 0; i < PARAM_NUM_LAYERS; i++) begin : g_probe
    localparam bit D2C = (i % 2 == 1) && (i < 2 * BB_DEPTH);
    if (i < CUT) begin : g_a
      `STEP_PROBES(dut_a)
    end else begin : g_b
      `STEP_PROBES(`HEAD)
    end
  end

  always @(posedge clk) if (rst_n) begin
    if (`HEAD.pool_valid === 1'b1)
      $fwrite(fd, "pool %h %h\n", {`HEAD.pool_logical, `HEAD.pool_first}, `HEAD.pool_sum);
    if (`HEAD.g_head.u_tail.ctl[`HEAD.g_head.u_tail.T_X][0] === 1'b1)
      $fwrite(fd, "x0 %h %h\n", `HEAD.g_head.u_tail.ctl[`HEAD.g_head.u_tail.T_X][5:1], `HEAD.g_head.u_tail.x0);
    if (`HEAD.g_head.u_tail.ctl[`HEAD.g_head.u_tail.T_M][0] === 1'b1)
      $fwrite(fd, "m %h %h\n", `HEAD.g_head.u_tail.ctl[`HEAD.g_head.u_tail.T_M][5:1], `HEAD.g_head.u_tail.m);
    if (`HEAD.g_head.u_tail.ctl[`HEAD.g_head.u_tail.T_HV][0] === 1'b1)
      $fwrite(fd, "h %h %h\n", `HEAD.g_head.u_tail.ctl[`HEAD.g_head.u_tail.T_HV][5:1], `HEAD.g_head.u_tail.hv);
    if (out_valid === 1'b1)
      $fwrite(fd, "logit %h %h\n", {out_logical, out_first}, out_logit);
  end

  initial begin
    if (!$value$plusargs("stim=%s", stim_path)) $fatal(1, "missing +stim");
    if (!$value$plusargs("trace=%s", trace_path)) $fatal(1, "missing +trace");
    if (!$value$plusargs("shots=%d", shots)) $fatal(1, "missing +shots");
    if (!$value$plusargs("frames=%d", frames)) $fatal(1, "missing +frames");
    if (!$value$plusargs("gaps=%d", gaps)) gaps = 0;
    if ($value$plusargs("link=%d", link_cycles) && (link_cycles < 1 || link_cycles > MAX_LINK))
      $fatal(1, "+link must be 1 to %0d", MAX_LINK);
    seed = 7;
    if (shots * frames * BB_S > MAX_CODES) $fatal(1, "stimulus too long");
    $readmemh(stim_path, stim, 0, shots * frames * BB_S - 1);
    fd = $fopen(trace_path, "w");
    ptr = 0;
    cycle = 0;
    rst_n = 1'b0;
    run = 1'b0;
    repeat (8) @(posedge clk);
    rst_n <= 1'b1;
    repeat (4) @(posedge clk);
    for (int shot = 0; shot < shots; shot++) begin
      // Start the shot when the stream is idle.
      while (dut_a.g_ctrl.u_ctrl.u_rc.v !== 1'b0) @(posedge clk);
      run <= 1'b1;
      // Hold run until the last frame of the shot starts.
      while (ptr < (shot * frames + frames - 1) * BB_S + 1) @(posedge clk);
      run <= 1'b0;
      while (ptr < (shot + 1) * frames * BB_S) @(posedge clk);
      @(posedge clk);
    end
    // Drain: the flush frames, at ROUND_CYCLES spacing, and the pipeline of
    // every step.
    repeat ((PARAM_NUM_LAYERS + BB_DEPTH + 4) * (`ROUND + 200) + link_cycles) @(posedge clk);
    if (lp_edge - lp_out_edge < `ROUND) $fatal(1, "the drain ended too soon after a decision");
    lp_report(fd);
    $fclose(fd);
    $display("DONE cycles=%0d codes=%0d", cycle, ptr);
    $finish;
  end

endmodule : tb_bb_cosim
