// tb_temporal_buffer.sv — exhaustive TB for per-layer temporal state.
// slice_tm1/tm2 = same site one/two rounds ago; zero-init at t=0. Scoreboard
// by valid order (II=1: n-th valid_out == n-th valid_in). Real golden.
`timescale 1ns/1ps
module tb_temporal_buffer;
  import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*;
  localparam int V = 8, SHOTS = 2, ROUNDS = 4;
  localparam int VALID_LANES = 8;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, vo, fstart, fstart_early, sstart, sstart_early;
  logic [VALID_LANES-1:0] t1_valid, t2_valid;
  logic [PIX_W-1:0] pin, t1, t2;

  temporal_buffer #(.V(V)) dut
    (.clk(clk), .rst_n(rst_n), .valid_in(vin),
     .valid_in_bank({((PIX_W + 63) / 64){vin}}), .valid_addr_bank({((PIX_W + 63) / 64){vin}}), .frame_start(fstart),
     .frame_start_bank({((PIX_W + 63) / 64){fstart}}),
     .frame_start_early_bank({((PIX_W + 63) / 64){fstart_early}}),
     .frame_start_early(fstart_early),
     .stream_start(sstart), .stream_start_early(sstart_early),
     .stream_start_bank({((PIX_W + 63) / 64){sstart}}),
     .stream_start_early_bank({((PIX_W + 63) / 64){sstart_early}}),
     .pixel_in(pin), .slice_tm1(t1), .slice_tm2(t2),
     .slice_tm1_valid(t1_valid), .slice_tm2_valid(t2_valid), .valid_out(vo));

  logic [PIX_W-1:0] e1_q[$], e2_q[$];
  logic [PIX_W-1:0] prev1 [V], prev2 [V];
  int errors = 0, recv = 0;

  always @(posedge clk) if (rst_n && vo) begin
    logic [PIX_W-1:0] e1, e2, got1, got2;
    e1 = e1_q.pop_front(); e2 = e2_q.pop_front(); recv++;
    if (t1_valid !== {VALID_LANES{t1_valid[0]}}) errors++;
    if (t2_valid !== {VALID_LANES{t2_valid[0]}}) errors++;
    got1 = t1 & {PIX_W{t1_valid[0]}};
    got2 = t2 & {PIX_W{t2_valid[0]}};
    if (got1 !== e1) errors++;
    if (got2 !== e2) errors++;
  end

  function automatic logic [PIX_W-1:0] mk(input int v);
    logic [PIX_W-1:0] p; int c; for (c=0;c<H;c++) p[c*ACT_W +: ACT_W] = v[ACT_W-1:0]; return p;
  endfunction

  initial begin
    int shot, r, s; logic [PIX_W-1:0] cur;
    rst_n = 0; vin = 0; fstart = 0; fstart_early = 0;
    sstart = 0; sstart_early = 0; pin = 0;
    for (s=0;s<V;s++) begin prev1[s]='0; prev2[s]='0; end
    repeat (3) @(negedge clk); rst_n = 1;
    for (shot=0; shot<SHOTS; shot++) begin
      for (s=0;s<V;s++) begin prev1[s]='0; prev2[s]='0; end
      vin = 0; fstart = 0; sstart = 0;
      fstart_early = 1; sstart_early = 1; @(negedge clk);
      fstart_early = 0; sstart_early = 0;

      for (r=0;r<ROUNDS;r++) for (s=0;s<V;s++) begin
        cur = mk((shot+1)*64 + r*V + s + 1);
        e1_q.push_back(prev1[s]); e2_q.push_back(prev2[s]);
        prev2[s] = prev1[s]; prev1[s] = cur;
        pin = cur; fstart = (s==0); sstart = (r==0 && s==0);
        fstart_early = (s==V-1); vin = 1; @(negedge clk);
      end
      vin = 0; fstart = 0; fstart_early = 0; sstart = 0;
      repeat (4) @(negedge clk);
    end
    sstart_early = 0; repeat (V+6) @(negedge clk);
    if (errors == 0 && recv == SHOTS*ROUNDS*V)
      $display("TB tb_temporal_buffer: PASS (%0d sites)", recv);
    else
      $display("TB tb_temporal_buffer: FAIL (errors=%0d recv=%0d)", errors, recv);
    $finish;
  end
endmodule
