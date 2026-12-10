// tb_decoder_top.sv — the per-site to per-round dataflow of decoder_top. The
// testbench feeds ROUNDS rounds of V sites (II = 1), then drains, and expects
// ROUNDS defined decisions: the pool, the GRU step and the readout each fire
// once per round.
// cascade/fpga/cosim checks the values bit-exactly; this testbench checks the dataflow.
`timescale 1ns/1ps
module tb_decoder_top;
  import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*;
  localparam int L      = PARAM_NUM_LAYERS;        // complete decoder depth; exercises SLR01
  localparam int GW     = GRID_W;
  localparam int V      = GW*GW;    // > one GRU step (about 110 cycles)
  localparam int SHOTS  = 2;
  localparam int ROUNDS = 4;
  // L flush rounds, then the trunk, the head, and the tail.
  localparam int DRAIN  = L*V + trunk_lat(L) + 2 + V + folded_layer_lat(HEAD_DW_TAPS, HEAD_FOLD) + HEAD_EXPAND_LAT
                   + HEAD_CONTRACT_LAT + 2*SHIFT_REQUANT_LAT + 320;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, run, shot_start, shot_start_accepted;
  logic [1:0] syn;
  logic decision, dvalid;

  decoder_top #(.L(L), .V(V), .GRIDW(GW)) dut
    (.clk(clk), .rst_n(rst_n), .run(run), .shot_start(shot_start), .syndrome(syn),
     .decision(decision), .decision_valid(dvalid),
     .shot_start_accepted(shot_start_accepted),
     .link_in_valid(1'b0), .link_in_data('0), .link_in_mark('0),
     .link_out_valid(), .link_out_data(), .link_out_mark());

  int recv = 0, errors = 0, shot_acks = 0, tail_clears = 0;
  always @(posedge clk) if (rst_n && dvalid) begin
    recv++;
    if (decision === 1'bx) errors++;
  end
  always @(posedge clk) if (rst_n && shot_start_accepted) shot_acks++;
  always @(posedge clk) if (rst_n && dut.g_head.u_tail.fp_stream_start) begin
    tail_clears++;
    if (!dut.fv) errors++;
  end

  initial begin
    int shot, i;
    rst_n = 0; run = 0; shot_start = 0; syn = 0;
    repeat (3) @(negedge clk); rst_n = 1;
    for (shot = 0; shot < SHOTS; shot++) begin
      shot_start = 1; @(negedge clk); shot_start = 0;
      run = 1;
      for (i = 0; i < ROUNDS*V; i++) begin syn = $random; @(negedge clk); end
      run = 0;
      repeat (DRAIN) @(negedge clk);
    end

    if (errors == 0 && recv == SHOTS*(ROUNDS-1) && shot_acks == SHOTS && tail_clears == SHOTS)
      $display("TB tb_decoder_top: PASS (%0d decisions, one per round after the first)", recv);
    else
      $display("TB tb_decoder_top: FAIL (errors=%0d recv=%0d expected=%0d shot_acks=%0d tail_clears=%0d)",
               errors, recv, SHOTS*(ROUNDS-1), shot_acks, tail_clears);
    $finish;
  end
endmodule
