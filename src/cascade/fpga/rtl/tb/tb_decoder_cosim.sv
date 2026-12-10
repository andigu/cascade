// tb_decoder_cosim.sv — the trace of the surface decoder for the
// co-simulation (cascade.fpga.cosim).
//
// Plusargs: +stim=<readmemh file of syndrome values> +trace=<output>
// +shots=N +frames=T (+link=N for a split build). Every probe is written in
// valid order; cycle numbers are for diagnosis only. The Python comparator
// aligns by order and checks every packed word exactly.
// After each shot, tb/latency_probe.svh writes the line `#edges <in> <out>`:
// the edge that registers the shot's last syndrome bit and the last edge at
// which decision_valid is high (the shot's last decision).
//
// A split build (cascade.fpga.gen.surface --split K, PARAM_SPLIT_LAYER = K) compiles
// with the define SPLIT=K (cascade/fpga/rtl/Makefile). The decoder then runs as two FPGAs,
// two decoder_tops: dut_a (LAYER_HI = K) holds the controller, the embedding
// and layers 0 to K - 1; dut_b (LAYER_LO = K) holds the rest, the head and the tail. A link
// of +link=N clock cycles (1 to MAX_LINK, default 1) carries the words of
// dut_a's link_out to dut_b's link_in. The link is a fixed delay on one
// clock.
`timescale 1ns/1ps
module tb_decoder_cosim;
  import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*;

  localparam int L = PARAM_NUM_LAYERS;
  localparam int GW = GRID_W;
  localparam int V = GW * GW;
  // Sites per valid cycle. The trace writes one line per site, in raster order.
  localparam int P = SITES_PER_CLK;
  localparam int MW = H * MONARCH_ACC_W;
  localparam int MAX_SAMPLES = 65536;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic rst_n;
  logic run;
  logic shot_start;
  logic shot_start_accepted;
  logic [2*P-1:0] syndrome;
  logic decision;
  logic decision_valid;

  localparam int MAX_LINK = 256;
  integer link_cycles = 1;
`ifdef SPLIT
  // A split package (PARAM_SPLIT_LAYER): the Makefile defines SPLIT.
  localparam int CUT = `SPLIT;
  initial if (CUT != PARAM_SPLIT_LAYER)
    $fatal(1, "SPLIT %0d differs from PARAM_SPLIT_LAYER %0d", CUT, PARAM_SPLIT_LAYER);
`define TB_A dut_a
`define TB_B dut_b
  logic link_valid;
  logic [P*PIX_W-1:0] link_data;
  logic [3:0] link_mark;

  decoder_top #(.L(L), .V(V), .GRIDW(GW), .LAYER_HI(CUT)) dut_a (
    .clk(clk), .rst_n(rst_n), .run(run), .shot_start(shot_start), .syndrome(syndrome),
    .decision(), .decision_valid(), .shot_start_accepted(shot_start_accepted),
    .link_in_valid(1'b0), .link_in_data('0), .link_in_mark('0),
    .link_out_valid(link_valid), .link_out_data(link_data), .link_out_mark(link_mark));

`define LINK_W (P*PIX_W+4 + 1)
`define LINK_TX {link_valid, link_mark, link_data}
`include "link_delay.svh"

  localparam int LINKS = 1;

  decoder_top #(.L(L), .V(V), .GRIDW(GW), .LAYER_LO(CUT)) dut_b (
    .clk(clk), .rst_n(rst_n), .run(1'b0), .shot_start(1'b0), .syndrome('0),
    .decision(decision), .decision_valid(decision_valid), .shot_start_accepted(),
    .link_in_valid(link_rx[P*PIX_W+4]), .link_in_mark(link_rx[P*PIX_W +: 4]),
    .link_in_data(link_rx[P*PIX_W-1:0]),
    .link_out_valid(), .link_out_data(), .link_out_mark());
`else
  localparam int CUT = L;
  localparam int LINKS = 0;
`define TB_A dut
`define TB_B dut
  decoder_top #(
    .L(L),
    .V(V),
    .GRIDW(GW)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .run(run),
    .shot_start(shot_start),
    .syndrome(syndrome),
    .decision(decision),
    .decision_valid(decision_valid),
    .shot_start_accepted(shot_start_accepted),
    .link_in_valid(1'b0),
    .link_in_data('0),
    .link_in_mark('0),
    .link_out_valid(),
    .link_out_data(),
    .link_out_mark()
  );
`endif
  // L flush rounds of ROUND_CYCLES, the trunk, the head, the FP32 tail, and the link.
  localparam int DRAIN = L * ROUND_CYCLES + trunk_lat(L) + ROUND_CYCLES + folded_layer_lat(HEAD_DW_TAPS, HEAD_FOLD) + HEAD_EXPAND_LAT
                   + HEAD_CONTRACT_LAT + 2*SHIFT_REQUANT_LAT + 400 + LINKS * MAX_LINK;

  logic [1:0] stimulus [0:MAX_SAMPLES-1];
  string stimulus_path;
  string trace_path;
  integer shots;
  integer rounds;
  integer sample_count;
  integer trace_fd;
  integer cycle;
  integer embedding_count;
  integer depthwise_count [0:L-1];
  integer main_count [0:L-1];
  integer block_count [0:L-1];
  integer head_depthwise_count;
  integer head_main_count;
  integer head_out_count;
  integer tail_count [string];
  integer shot_ack_count;
  integer layer;
  // The decision latency (tb/latency_probe.svh): lp_last marks the cycle whose
  // edge registers the shot's last syndrome bit.
  logic lp_last = 1'b0;
`define LP_IN (lp_last && `TB_A.v_ctrl)
`define LP_OUT decision_valid
`include "latency_probe.svh"

  // The probes of layer k, in part D. In a site-straddled layer
  // (SITE_STRADDLE_MASK) site 0's Monarch output leads site 1's by the
  // crossing (INTERLAYER_PIPE + 3 cycles): the main probe takes the words at
  // site 1's valid and site 0's from acc0_h, as many cycles back.
`define LAYER_PROBES(D) \
      localparam bit SITE_X = ((SITE_STRADDLE_MASK >> k) & 1) != 0; \
      localparam int XL = PARAM_INTERLAYER_PIPE + 3; \
      logic [MW-1:0] acc0_h [XL]; \
      always @(posedge clk) begin \
        acc0_h[0] <= D.g_conv[k].u_cv.pw_out[0 +: MW]; \
        for (int i = 1; i < XL; i++) acc0_h[i] <= acc0_h[i-1]; \
      end \
      always @(posedge clk) begin \
        if (rst_n && D.g_conv[k].u_cv.v_dw) \
          for (int p = 0; p < P; p++) begin \
            $fwrite(trace_fd, "block%0d_depthwise\t%0d\t%h\t-\n", \
                    k, cycle, \
                    D.g_conv[k].u_cv.dw_out[p*PIX_W +: PIX_W]); \
            depthwise_count[k] = depthwise_count[k] + 1; \
          end \
        if (rst_n && (SITE_X ? D.g_conv[k].u_cv.v_c_p[P-1] : D.g_conv[k].u_cv.v_c)) \
          for (int p = 0; p < P; p++) begin \
            $fwrite(trace_fd, "block%0d_main\t%0d\t%h\t-\n", \
                    k, cycle, \
                    (SITE_X && p == 0) ? acc0_h[XL-1] : D.g_conv[k].u_cv.pw_out[p*MW +: MW]); \
            main_count[k] = main_count[k] + 1; \
          end \
        if (rst_n && D.conv_v[k]) \
          for (int p = 0; p < P; p++) begin \
            $fwrite(trace_fd, "block%0d\t%0d\t%h\t-\n", \
                    k, cycle, D.conv_pix[k][p*PIX_W +: PIX_W]); \
            block_count[k] = block_count[k] + 1; \
          end \
      end
  generate
    for (genvar k = 0; k < L; k++) begin : g_trace_layer
      if (k < CUT) begin : g_a
        `LAYER_PROBES(`TB_A)
      end else begin : g_b
        `LAYER_PROBES(`TB_B)
      end
    end
  endgenerate

  always @(posedge clk) begin
    cycle = cycle + 1;
    if (rst_n) begin
      if (shot_start_accepted)
        shot_ack_count = shot_ack_count + 1;
      if (`TB_A.emb_v)
        for (int p = 0; p < P; p++) begin
          $fwrite(trace_fd, "embedding\t%0d\t%h\t-\n",
                  cycle, `TB_A.emb_pix[p*PIX_W +: PIX_W]);
          embedding_count = embedding_count + 1;
        end
      if (`TB_B.g_head.u_head.dw_v) begin
        $fwrite(trace_fd, "head_depthwise\t%0d\t%h\t-\n",
                cycle, `TB_B.g_head.u_head.dw_out);
        head_depthwise_count = head_depthwise_count + 1;
      end
      if (`TB_B.g_head.u_head.main_v) begin
        $fwrite(trace_fd, "head_main\t%0d\t%h\t-\n",
                cycle, `TB_B.g_head.u_head.main_acc);
        head_main_count = head_main_count + 1;
      end
      if (`TB_B.g_head.u_head.out_v) begin
        $fwrite(trace_fd, "head_out\t%0d\t%h\t-\n",
                cycle, `TB_B.g_head.u_head.head_out);
        head_out_count = head_out_count + 1;
      end
    end
  end

  // The tail lines carry the decision bit as their auxiliary field; the
  // harness reads it on the logit lines.
`define TAIL `TB_B
`define TAIL_LINE(KEY, VALUE) begin \
    $fwrite(trace_fd, "%s\t%0d\t%h\t%0d\n", KEY, cycle, VALUE, `TB_B.dec); \
    tail_count[KEY] = tail_count[KEY] + 1; \
  end
`include "tail_probes.svh"

  task automatic stream_shot(input integer shot_index);
    integer index;
    integer base;
    begin
      base = shot_index * rounds * V;
      lp_start();
      shot_start = 1'b1;
      @(negedge clk);
      shot_start = 1'b0;
      run = 1'b1;
      for (int p = 0; p < P; p++) syndrome[2*p +: 2] = stimulus[base + p];
      index = 0;
      while (index < rounds * V) begin
        @(negedge clk);
        if (`TB_A.v_ctrl) begin
          for (int p = 0; p < P; p++) syndrome[2*p +: 2] = stimulus[base + index + p];
          if (index == rounds * V - P) begin
            run = 1'b0;
            lp_last = 1'b1;
          end
          index = index + P;
        end
      end
      // The next posedge captures the last syndrome bit. Cross it, then
      // drain all stage pipelines.
      @(negedge clk);
      lp_last = 1'b0;
      repeat (DRAIN - 1) @(negedge clk);
      lp_report(trace_fd);
    end
  endtask

  initial begin
    integer shot;
    integer expected_sites;
    integer expected_rounds;

    shots = 2;
    rounds = 4;
    if (!$value$plusargs("shots=%d", shots))
      shots = 2;
    if (!$value$plusargs("frames=%d", rounds))
      rounds = 4;
    if (!$value$plusargs("stim=%s", stimulus_path))
      $fatal(1, "tb_decoder_cosim requires +stim=<path>");
    if (!$value$plusargs("trace=%s", trace_path))
      $fatal(1, "tb_decoder_cosim requires +trace=<path>");
    if ($value$plusargs("link=%d", link_cycles) && (link_cycles < 1 || link_cycles > MAX_LINK))
      $fatal(1, "+link must be 1 to %0d", MAX_LINK);
    if (shots < 2 || rounds < 3)
      $fatal(1, "tb_decoder_cosim requires >=2 shots and >=3 rounds");

    sample_count = shots * rounds * V;
    if (sample_count > MAX_SAMPLES)
      $fatal(1, "stimulus exceeds MAX_SAMPLES");
    $readmemh(stimulus_path, stimulus, 0, sample_count - 1);
    trace_fd = $fopen(trace_path, "w");
    if (trace_fd == 0)
      $fatal(1, "cannot open trace file %s", trace_path);
    $fwrite(trace_fd, "#stage\tcycle\tvalue_hex\tauxiliary\n");

    cycle = 0;
    embedding_count = 0;
    head_depthwise_count = 0;
    head_main_count = 0;
    head_out_count = 0;
    shot_ack_count = 0;
    for (layer = 0; layer < L; layer = layer + 1)
      begin
        depthwise_count[layer] = 0;
        main_count[layer] = 0;
        block_count[layer] = 0;
      end

    rst_n = 1'b0;
    run = 1'b0;
    shot_start = 1'b0;
    syndrome = '0;
    repeat (4) @(negedge clk);
    rst_n = 1'b1;

    for (shot = 0; shot < shots; shot = shot + 1)
      stream_shot(shot);

    // The trunk streams L flush rounds per shot; the head emits rounds-1.
    expected_sites = shots * (rounds + L) * V;
    expected_rounds = shots * (rounds - 1);
    if (embedding_count != expected_sites)
      $fatal(1, "embedding count %0d != %0d",
             embedding_count, expected_sites);
    for (layer = 0; layer < L; layer = layer + 1)
      begin
        if (depthwise_count[layer] != expected_sites)
          $fatal(1, "block%0d depthwise count %0d != %0d",
                 layer, depthwise_count[layer], expected_sites);
        if (main_count[layer] != expected_sites)
          $fatal(1, "block%0d main count %0d != %0d",
                 layer, main_count[layer], expected_sites);
        if (block_count[layer] != expected_sites)
          $fatal(1, "block%0d count %0d != %0d",
                 layer, block_count[layer], expected_sites);
      end
    if (tail_count["pool"] != expected_rounds ||
        tail_count["x0"] != expected_rounds ||
        tail_count["h"] != expected_rounds ||
        tail_count["logit"] != expected_rounds)
      $fatal(1,
             "round count pool/x0/h/logit %0d/%0d/%0d/%0d != %0d",
             tail_count["pool"], tail_count["x0"], tail_count["h"], tail_count["logit"],
             expected_rounds);
    if (shot_ack_count != shots)
      $fatal(1, "shot acknowledgment count %0d != %0d",
             shot_ack_count, shots);

    $fclose(trace_fd);
    $display("TB tb_decoder_cosim: PASS (%0d site traces/stage, %0d rounds)",
             expected_sites, expected_rounds);
    $finish;
  end
endmodule
