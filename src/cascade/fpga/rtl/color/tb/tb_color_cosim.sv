// tb_color_cosim.sv — the trace of the color decoder for the co-simulation
// (`python -m cascade.fpga.cosim color`).
//
// Plusargs: +stim=<hex file of tile codes> +trace=<output> +shots=N +frames=T.
// The stimulus holds N shots of T frames of COLOR_N codes, each frame in the
// generator's order. Each shot streams its frames and then the flush; the
// next shot starts after the drain. Each probe writes one line per valid
// transaction:
//
//   <probe> <data, hex>
//
// The comparator keeps the real rounds of each trunk probe by position in
// the stream. After each shot, tb/latency_probe.svh writes the line
// `#edges <in> <out>`: the edge that takes the shot's last tile code and the
// last edge at which decision_valid is high (the shot's last decision).
//
// With the define SPLIT=<layer> (the generator's --split), the decoder runs
// as two FPGAs (+link=N): dut_a holds the controller, the embedding and the
// layers before SPLIT; dut_b the rest, the head and the tail. A link of +link=N
// clock cycles (1 to MAX_LINK, default 1) carries the words of dut_a's
// link_out to dut_b's link_in. The link is a fixed delay on one clock.
`timescale 1ns/1ps
module tb_color_cosim;
  import decoder_pkg::*, decoder_params_pkg::*, color_pkg::*;

  localparam int L = PARAM_NUM_LAYERS;
  localparam int V = COLOR_N;
  localparam int R = PARAM_ROUND_CYCLES;
  localparam int MAX_CODES = 1 << 20;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic rst_n, run, shot_start, shot_start_accepted, decision, decision_valid;
  logic [3:0] code;

  localparam int MAX_LINK = 256;
  integer link_cycles = 1;
  logic link_valid;
  logic [PIX_W-1:0] link_data;
  logic [2:0] link_mark;

`ifdef SPLIT
  localparam int CUT = `SPLIT;
  initial if (CUT != PARAM_SPLIT_LAYER)
    $fatal(1, "SPLIT %0d differs from PARAM_SPLIT_LAYER %0d", CUT, PARAM_SPLIT_LAYER);
`define HEAD dut_b
  color_top #(.LAYER_HI(CUT)) dut_a (
    .clk(clk), .rst_n(rst_n), .run(run), .shot_start(shot_start), .code(code),
    .decision(), .decision_valid(), .shot_start_accepted(shot_start_accepted),
    .link_in_valid(1'b0), .link_in_data('0), .link_in_mark('0),
    .link_out_valid(link_valid), .link_out_data(link_data), .link_out_mark(link_mark));

`define LINK_W (PIX_W+3 + 1)
`define LINK_TX {link_valid, link_mark, link_data}
`include "link_delay.svh"

  color_top #(.LAYER_LO(CUT)) dut_b (
    .clk(clk), .rst_n(rst_n), .run(1'b0), .shot_start(1'b0), .code(4'd0),
    .decision(decision), .decision_valid(decision_valid), .shot_start_accepted(),
    .link_in_valid(link_rx[PIX_W+3]), .link_in_mark(link_rx[PIX_W +: 3]),
    .link_in_data(link_rx[PIX_W-1:0]),
    .link_out_valid(), .link_out_data(), .link_out_mark());
`else
  localparam int CUT = L;
`define HEAD dut_a
  color_top dut_a (
    .clk(clk), .rst_n(rst_n), .run(run), .shot_start(shot_start), .code(code),
    .decision(decision), .decision_valid(decision_valid),
    .shot_start_accepted(shot_start_accepted),
    .link_in_valid(1'b0), .link_in_data('0), .link_in_mark('0),
    .link_out_valid(link_valid), .link_out_data(link_data), .link_out_mark(link_mark));
`endif

  // L flush rounds, the trunk pipeline, the head, the FP32 tail, and the link.
  localparam int DRAIN = (L + 2) * R + trunk_lat(L) + 2000 + MAX_LINK;

  logic [3:0] stim [MAX_CODES];
  string stim_path, trace_path;
  integer shots, frames, fd, cycle;
  // The decision latency (tb/latency_probe.svh): lp_last marks the cycle whose
  // edge takes the shot's last tile code.
  logic lp_last = 1'b0;
`define LP_IN (lp_last && dut_a.v_ctrl)
`define LP_OUT decision_valid
`include "latency_probe.svh"

  // The probes of layer k, in part D.
`define LAYER_PROBES(D) \
    always @(posedge clk) if (rst_n) begin \
      if (D.g_layer[k].u_layer.v_dw === 1'b1) \
        $fwrite(fd, "l%0d_dw %h\n", k, D.g_layer[k].u_layer.dw_out); \
      if (D.g_layer[k].u_layer.v_c === 1'b1) \
        $fwrite(fd, "l%0d_main %h\n", k, D.g_layer[k].u_layer.pw_out); \
      if (D.layer_v[k] === 1'b1) \
        $fwrite(fd, "l%0d_out %h\n", k, D.layer_pix[k]); \
    end
  for (genvar k = 0; k < L; k++) begin : g_probe
    if (k < CUT) begin : g_a
      `LAYER_PROBES(dut_a)
    end else begin : g_b
      `LAYER_PROBES(`HEAD)
    end
  end

  always @(posedge clk) begin
    cycle = cycle + 1;
    if (rst_n) begin
      if (dut_a.emb_v === 1'b1) $fwrite(fd, "emb %h\n", dut_a.emb_pix);
      if (`HEAD.g_head.u_head.dw_v === 1'b1) $fwrite(fd, "head_dw %h\n", `HEAD.g_head.u_head.dw_out);
      if (`HEAD.g_head.u_head.main_v === 1'b1) $fwrite(fd, "head_main %h\n", `HEAD.g_head.u_head.main_acc);
      if (`HEAD.g_head.u_head.out_v === 1'b1) $fwrite(fd, "head_out %h\n", `HEAD.g_head.u_head.head_out);
    end
  end
`define TAIL `HEAD
`define TAIL_LINE(KEY, VALUE) $fwrite(fd, "%s %h\n", KEY, VALUE);
`include "tail_probes.svh"

  task automatic stream_shot(input integer shot);
    integer index, base;
    begin
      base = shot * frames * V;
      lp_start();
      shot_start = 1'b1;
      @(negedge clk);
      shot_start = 1'b0;
      run = 1'b1;
      code = stim[base];
      index = 0;
      while (index < frames * V) begin
        @(negedge clk);
        if (dut_a.v_ctrl) begin
          code = stim[base + index];
          if (index == frames * V - 1) begin
            run = 1'b0;
            lp_last = 1'b1;
          end
          index = index + 1;
        end
      end
      // The next posedge takes the last tile code. Cross it, then drain.
      @(negedge clk);
      lp_last = 1'b0;
      repeat (DRAIN - 1) @(negedge clk);
      lp_report(fd);
    end
  endtask

  initial begin
    if (!$value$plusargs("stim=%s", stim_path)) $fatal(1, "missing +stim");
    if (!$value$plusargs("trace=%s", trace_path)) $fatal(1, "missing +trace");
    if (!$value$plusargs("shots=%d", shots)) $fatal(1, "missing +shots");
    if (!$value$plusargs("frames=%d", frames)) $fatal(1, "missing +frames");
    if ($value$plusargs("link=%d", link_cycles) && (link_cycles < 1 || link_cycles > MAX_LINK))
      $fatal(1, "+link must be 1 to %0d", MAX_LINK);
    if (shots * frames * V > MAX_CODES) $fatal(1, "stimulus too long");
    if (frames < 3) $fatal(1, "a shot needs at least 3 frames");
    $readmemh(stim_path, stim, 0, shots * frames * V - 1);
    fd = $fopen(trace_path, "w");
    cycle = 0;
    rst_n = 1'b0;
    run = 1'b0;
    shot_start = 1'b0;
    code = '0;
    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    repeat (4) @(negedge clk);
    for (int shot = 0; shot < shots; shot++) stream_shot(shot);
    $fclose(fd);
    $display("DONE cycles=%0d", cycle);
    $finish;
  end

endmodule : tb_color_cosim
