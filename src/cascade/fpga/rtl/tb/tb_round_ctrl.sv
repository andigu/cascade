// tb_round_ctrl.sv — round_ctrl in the forms of the finals: surface (P 1 and
// 2, site type, with and without idle cycles) and color (II 4 and II 1, idle
// cycles). For each form it checks the spacing of the site groups (II), the
// round period (ROUND_CYCLES) while a shot streams, site_index, frame_start
// and frame_end, one shot_start per shot, the flush rounds (pad), and the
// checkerboard site type. The BB form (SHOT_IDLE) runs under random
// run and pause against bb_ref, the reference BB frame generator (its
// since/early counter): valid, flush and first must agree on every cycle.
`timescale 1ns/1ps

// bb_ref, the reference BB frame generator: frames of S sites, FLUSH pad frames
// after run falls at a frame end, a gap while pause is high, and frame starts
// at least MIN_FRAME + 1 cycles apart (the `since` counter).
module bb_ref #(parameter int S = 6, FLUSH = 2, MIN_FRAME = 6)(
  input logic clk, input logic rst_n, input logic run, input logic pause,
  output logic v, output logic p, output logic first
);
  localparam int FW = $clog2(FLUSH + 2);
  localparam int SW = $clog2(S);
  logic gap;
  logic [SW-1:0] s;
  logic [FW-1:0] flush_left;
  logic last_site;
  assign last_site = v && s == SW'(S - 1);
  localparam int NW = $clog2(MIN_FRAME + 1);
  logic [NW-1:0] since;
  logic early, starting;
  assign early = since < NW'(MIN_FRAME - 1);
  assign starting = v && s == '0;
  always_ff @(posedge clk)
    if (!rst_n) since <= '0;
    else if (starting) since <= '0;
    else if (since != NW'(MIN_FRAME)) since <= since + 1'b1;
  always_ff @(posedge clk)
    if (!rst_n) begin
      v <= 1'b0; p <= 1'b0; first <= 1'b0; gap <= 1'b0; s <= '0; flush_left <= '0;
    end else begin
      if (gap) begin
        if (!p && !run) begin
          if (!early) begin
            gap <= 1'b0; v <= FLUSH != 0; p <= FLUSH != 0; flush_left <= FW'(FLUSH);
          end
        end else if ((p || !pause) && !early) begin
          gap <= 1'b0; v <= 1'b1;
        end
      end else if (!v) begin
        if (run) begin v <= 1'b1; p <= 1'b0; first <= 1'b1; s <= '0; end
      end else begin
        s <= last_site ? '0 : s + 1'b1;
        if (last_site) begin
          first <= 1'b0;
          if (!p && run) begin
            if (pause || early) begin v <= 1'b0; gap <= 1'b1; end
          end else if (!p) begin
            p <= FLUSH != 0; v <= FLUSH != 0; flush_left <= FW'(FLUSH);
            if (early && FLUSH != 0) begin v <= 1'b0; gap <= 1'b1; end
          end else if (flush_left == FW'(1)) begin
            v <= 1'b0; p <= 1'b0;
          end else begin
            flush_left <= flush_left - 1'b1;
            if (early) begin v <= 1'b0; gap <= 1'b1; end
          end
        end
      end
    end
endmodule

// round_ctrl in the BB form against bb_ref, cycle by cycle.
module bb_check import decoder_pkg::*; #(parameter int S = 6, FLUSH = 2, MIN_FRAME = 6)(
  input logic clk, input logic rst_n, input logic run, input logic pause,
  output int errors, output int frames, output int pads, output int shots
);
  logic rv, rp, rf, valid, flush, first, shot_start;
  bb_ref #(.S(S), .FLUSH(FLUSH), .MIN_FRAME(MIN_FRAME)) ref_ctrl (
    .clk(clk), .rst_n(rst_n), .run(run), .pause(pause), .v(rv), .p(rp), .first(rf));
  round_ctrl #(.V(S), .P(1), .II(1), .FLUSH_ROUNDS(FLUSH), .ROUND_CYCLES(MIN_FRAME + 1),
               .SHOT_IDLE(1'b1)) dut (
    .clk(clk), .rst_n(rst_n), .run(run), .shot_start_req(1'b0), .pause(pause), .valid(valid),
    .pad(), .site_type(), .shot_start(shot_start), .frame_start(), .frame_end(), .site_index(),
    .first(first), .flush(flush));
  int cycle = 0, sidx = 0;
  initial begin errors = 0; frames = 0; pads = 0; shots = 0; end
  always @(posedge clk) if (rst_n) begin
    cycle++;
    if (valid !== rv || flush !== rp || first !== rf) begin
      errors++;
      if (errors <= 5)
        $display("  bb S %0d FLUSH %0d MIN_FRAME %0d cycle %0d: ref v %b p %b first %b, dut %b %b %b",
                 S, FLUSH, MIN_FRAME, cycle, rv, rp, rf, valid, flush, first);
    end
    if (rv) begin
      if (sidx == 0) frames++;
      if (rp) pads++;
      sidx = (sidx == S - 1) ? 0 : sidx + 1;
    end
    if (shot_start) shots++;
  end
endmodule

module rc_check import decoder_pkg::*; #(
  parameter int V = 16, P = 1, II = 1, FLUSH = 1, RC = 16, bit ST = 1'b0, int GW = 4
)(
  input logic clk, input logic rst_n, input logic run, input logic shot_req,
  input logic streaming,          // the TB holds run high: rounds go back to back
  output int errors, output int frames, output int shots, output int pads
);
  localparam int VS = V / P;
  logic valid, pad, site_type, shot_start, frame_start, frame_end;
  logic [clog2c(V)-1:0] idx;
  round_ctrl #(.V(V), .P(P), .II(II), .FLUSH_ROUNDS(FLUSH), .ROUND_CYCLES(RC), .SITE_TYPE(ST),
               .GRIDW(GW)) dut (
    .clk(clk), .rst_n(rst_n), .run(run), .shot_start_req(shot_req), .valid(valid), .pad(pad),
    .site_type(site_type), .shot_start(shot_start), .frame_start(frame_start),
    .frame_end(frame_end), .site_index(idx));

  int cycle = 0, last_v = -1, last_fs = -1, expidx = 0;
  initial begin errors = 0; frames = 0; shots = 0; pads = 0; end
  always @(posedge clk) if (rst_n) begin
    cycle++;
    if ((shot_start || frame_start || frame_end || pad) && !valid) errors++;
    if (valid) begin
      if (idx !== expidx[clog2c(V)-1:0]) errors++;
      if (frame_start !== (expidx == 0) || frame_end !== (expidx == VS - 1)) errors++;
      if (expidx != 0 && cycle - last_v != II) errors++;
      if (frame_start && !shot_start && last_fs >= 0 && streaming && cycle - last_fs != RC) errors++;
      if (frame_start && last_fs >= 0 && cycle - last_fs < RC) errors++;
      if (ST) begin
        int x, y; logic t;
        x = (expidx % (GW / P)) * P; y = expidx / (GW / P); t = x[0] ^ y[0];
        if (site_type !== t) errors++;
      end
      if (frame_start) begin frames++; last_fs = cycle; end
      if (shot_start) begin
        shots++;
        if (!frame_start || pad) errors++;
      end
      if (pad) pads++;
      last_v = cycle;
      expidx = (expidx == VS - 1) ? 0 : expidx + 1;
    end
  end
endmodule

module tb_round_ctrl;
  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, run, shot_req, streaming;
  localparam int N = 6;
  int errors [N], frames [N], shots [N], pads [N];
  // surface P 1 without idle cycles; surface P 1 and P 2 with idle cycles;
  // color II 4 and II 1 with idle cycles; color II 4 without idle cycles.
  rc_check #(.V(16), .P(1), .II(1), .FLUSH(2), .RC(16), .ST(1), .GW(4)) c0
    (clk, rst_n, run, shot_req, streaming, errors[0], frames[0], shots[0], pads[0]);
  rc_check #(.V(16), .P(1), .II(1), .FLUSH(2), .RC(23), .ST(1), .GW(4)) c1
    (clk, rst_n, run, shot_req, streaming, errors[1], frames[1], shots[1], pads[1]);
  rc_check #(.V(16), .P(2), .II(1), .FLUSH(2), .RC(13), .ST(1), .GW(4)) c2
    (clk, rst_n, run, shot_req, streaming, errors[2], frames[2], shots[2], pads[2]);
  rc_check #(.V(5), .P(1), .II(4), .FLUSH(2), .RC(27), .ST(0)) c3
    (clk, rst_n, run, shot_req, streaming, errors[3], frames[3], shots[3], pads[3]);
  rc_check #(.V(5), .P(1), .II(1), .FLUSH(2), .RC(9), .ST(0)) c4
    (clk, rst_n, run, shot_req, streaming, errors[4], frames[4], shots[4], pads[4]);
  rc_check #(.V(5), .P(1), .II(4), .FLUSH(2), .RC(20), .ST(0)) c5
    (clk, rst_n, run, shot_req, streaming, errors[5], frames[5], shots[5], pads[5]);

  // BB forms: frames of 6 sites; rounds of 6 (no idle cycle), 7 and 10
  // cycles; 2, 1 and 0 flush frames. bb_ref with MIN_FRAME m makes rounds of
  // m + 1 cycles.
  localparam int NB = 5;
  logic brun, bpause;
  int berr [NB], bframes [NB], bpads [NB], bshots [NB];
  bb_check #(.S(6), .FLUSH(2), .MIN_FRAME(6)) b0 (clk, rst_n, brun, bpause, berr[0], bframes[0], bpads[0], bshots[0]);
  bb_check #(.S(6), .FLUSH(2), .MIN_FRAME(9)) b1 (clk, rst_n, brun, bpause, berr[1], bframes[1], bpads[1], bshots[1]);
  bb_check #(.S(6), .FLUSH(1), .MIN_FRAME(6)) b2 (clk, rst_n, brun, bpause, berr[2], bframes[2], bpads[2], bshots[2]);
  bb_check #(.S(6), .FLUSH(0), .MIN_FRAME(7)) b3 (clk, rst_n, brun, bpause, berr[3], bframes[3], bpads[3], bshots[3]);
  bb_check #(.S(6), .FLUSH(2), .MIN_FRAME(5)) b4 (clk, rst_n, brun, bpause, berr[4], bframes[4], bpads[4], bshots[4]);

  // Random run and pause: run holds for random stretches (shots of a few
  // frames, and drops in the middle of frames and gaps); pause is high on
  // about a third of the cycles, in bursts.
  task automatic bb_random(input int cycles);
    int run_left = 0, pause_left = 0;
    repeat (cycles) begin
      if (run_left == 0) begin
        brun = !brun;
        run_left = brun ? 1 + {$random} % 60 : 1 + {$random} % 25;
      end
      run_left--;
      if (pause_left == 0) begin
        bpause = ({$random} % 3) == 0;
        pause_left = 1 + {$random} % 12;
      end
      pause_left--;
      @(negedge clk);
    end
  endtask

  task automatic shot(input int cycles);
    shot_req = 1; @(negedge clk); shot_req = 0;
    run = 1; streaming = 1;
    repeat (cycles) @(negedge clk);
    run = 0;
    @(negedge clk); streaming = 0;
    repeat (200) @(negedge clk);   // the flush of every form ends
  endtask

  initial begin
    int bad = 0;
    rst_n = 0; run = 0; shot_req = 0; streaming = 0; brun = 0; bpause = 0;
    repeat (3) @(negedge clk); rst_n = 1;
    repeat (2) @(negedge clk);
    shot(100);
    shot(57);
    bb_random(20000);
    for (int i = 0; i < NB; i++)
      if (berr[i] != 0 || bframes[i] < 100 || bshots[i] < 20 || (i != 3 && bpads[i] == 0)) begin
        bad++;
        $display("  BB form %0d: errors %0d, frames %0d, shots %0d, pad sites %0d", i, berr[i],
                 bframes[i], bshots[i], bpads[i]);
      end
    for (int i = 0; i < N; i++)
      if (errors[i] != 0 || shots[i] != 2 || frames[i] < 6 || pads[i] == 0) begin
        bad++;
        $display("  form %0d: errors %0d, shots %0d, frames %0d, pad sites %0d", i, errors[i], shots[i],
                 frames[i], pads[i]);
      end
    if (bad == 0) $display("TB tb_round_ctrl: PASS (%0d forms, %0d BB forms)", N, NB);
    else $display("TB tb_round_ctrl: FAIL (%0d forms)", bad);
    $finish;
  end
endmodule
