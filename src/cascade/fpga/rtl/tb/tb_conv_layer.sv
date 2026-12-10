// tb_conv_layer.sv — the residual alignment of conv_layer. The output for
// input site s_N is
//
//   out[N] = post_norm(monarch(window(s_N)), s_(N-V))
//
// The window holds rounds t+1, t, t-1 when round t+1 arrives, and the output
// is the value for round t, so the residual is the same site one round
// earlier, whatever the latency. A reference copy of the compute chain (no
// residual) gives monarch(window(s_N)) in order; the testbench pairs it with
// s_N from the input stream and checks the DUT against the pair. A wrong
// LAT_MAIN adds the wrong site. The testbench prints the compute latency.
`timescale 1ns/1ps
module tb_conv_layer #(
  parameter int GW = 4
);
  import decoder_pkg::*, surface_pkg::*;
  import decoder_params_pkg::*;
  localparam int BLK    = 1;
  localparam int V      = GW*GW;
  localparam int ROUNDS = 6;
  localparam int NS     = ROUNDS*V;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, fstart, fstart_early, sstart, sstart_early;
  site_type_e stype;
  logic [PIX_W-1:0] pin;

  // ---- DUT: full conv_layer ----
  logic [PIX_W-1:0] dut_out; logic dut_vo;
  // ROUND_OFFSET 0 and no pad rounds: the layer masks no input round.
  conv_layer #(.BLOCK_IDX(BLK), .V(V), .GRIDW(GW), .ROUND_OFFSET(0)) dut (
    .clk(clk), .rst_n(rst_n), .valid_in(vin), .site_type(stype), .frame_start(fstart),
    .frame_start_early(fstart_early),
    .stream_start(sstart), .stream_start_early(sstart_early), .pad(1'b0), .pad_early(1'b0),
    .fse_tb_in('0), .sse_tb_in('0), .valid_tb_in('0),
    .pixel_in(pin), .pixel_out(dut_out), .valid_out(dut_vo));

  // ---- REFERENCE compute chain (identical to conv_layer, NO residual) ----
  logic [PIX_W-1:0]    r_tm1, r_tm2, r_tm1_safe, r_tm2_safe;
  logic [PIX_W-1:0]    r_st_pre, r_st, r_dwout;
  logic [H*MONARCH_ACC_W-1:0] r_pw;
  logic [H*DWIN_W-1:0] r_win;
  logic                r_vtb, r_vtb_pipe, r_vdw, r_vc, r_fs_wa;
  site_type_e           r_st_dw;
  logic [PIX_W-1:0]    r_pin_q;
  logic                r_vin_q, r_fstart_q, r_fstart_early_q;
  logic                r_sstart_q, r_sstart_early_q;
  site_type_e           r_stype_q;
  localparam int LB_VALID_LANES = 8;
  logic [LB_VALID_LANES-1:0] r_vwa, r_tm1_v, r_tm2_v;

  // Mirror conv_layer's registered ingress before the reference temporal and
  // residual paths diverge.
  always_ff @(posedge clk) begin
    r_pin_q <= pin;
    r_fstart_q <= fstart;
    r_fstart_early_q <= fstart_early;
    r_sstart_q <= sstart;
    r_sstart_early_q <= sstart_early;
    r_stype_q <= stype;
    if (!rst_n) r_vin_q <= 1'b0;
    else r_vin_q <= vin;
  end

  temporal_buffer #(.V(V)) r_tb (.clk(clk), .rst_n(rst_n), .valid_in(r_vin_q),
      .valid_in_bank({((PIX_W + 63) / 64){r_vin_q}}), .valid_addr_bank({((PIX_W + 63) / 64){r_vin_q}}), .frame_start(r_fstart_q),
      .frame_start_bank({((PIX_W + 63) / 64){r_fstart_q}}),
      .frame_start_early_bank({((PIX_W + 63) / 64){r_fstart_early_q}}),
      .frame_start_early(r_fstart_early_q),
      .stream_start(r_sstart_q), .stream_start_early(r_sstart_early_q),
      .stream_start_bank({((PIX_W + 63) / 64){r_sstart_q}}),
      .stream_start_early_bank({((PIX_W + 63) / 64){r_sstart_early_q}}),
      .pixel_in(r_pin_q), .slice_tm1(r_tm1), .slice_tm2(r_tm2),
      .slice_tm1_valid(r_tm1_v), .slice_tm2_valid(r_tm2_v), .valid_out(r_vtb));
  delay_line #(.WIDTH(PIX_W), .DELAY(1)) r_live (.clk(clk), .din(r_pin_q), .dout(r_st_pre));

  // Mirror conv_layer's explicit temporal handoff timing cut.
  always_ff @(posedge clk) begin
    r_st <= r_st_pre;
    r_tm1_safe <= r_tm1 & {PIX_W{r_tm1_v[0]}};
    r_tm2_safe <= r_tm2 & {PIX_W{r_tm2_v[0]}};
    if (!rst_n) r_vtb_pipe <= 1'b0;
    else r_vtb_pipe <= r_vtb;
  end

  // Match temporal_buffer plus the explicit handoff before entering the
  // centered spatial lookahead pipeline.
  localparam int STW = $bits(site_type_e);
  logic [STW-1:0] r_st_wa;
  delay_line #(.WIDTH(1), .DELAY(2)) r_fs_dl
    (.clk(clk), .din(r_fstart_q), .dout(r_fs_wa));
  delay_line #(.WIDTH(STW), .DELAY(2)) r_std_dl
    (.clk(clk), .din(STW'(r_stype_q)), .dout(r_st_wa));
  window_assemble #(.GRIDW(GW)) r_wa (
      .clk(clk), .rst_n(rst_n), .valid_in({3*LB_VALID_LANES{r_vtb_pipe}}),
      .frame_start({3*LB_VALID_LANES{r_fs_wa}}), .site_type_in(site_type_e'(r_st_wa)),
      .slice_t(r_st), .slice_tm1(r_tm1_safe), .slice_tm2(r_tm2_safe),
      .windows(r_win), .site_type_out(r_st_dw), .valid_out(r_vwa));
  depthwise_conv #(.BLOCK_IDX(BLK)) r_dw (.clk(clk), .rst_n(rst_n), .valid_in(r_vwa), .site_type(r_st_dw),
      .windows(r_win), .dout(r_dwout), .valid_out(r_vdw));
  monarch #(.BLOCK(BLK), .E_LAT(monarch_core_lat(BLK) - SHIFT_REQUANT_LAT), .C_LAT(0)) r_mono (.clk(clk), .rst_n(rst_n),
      .valid_in(r_vdw), .din(r_dwout), .dout(r_pw), .valid_out(r_vc));

  // ---- residual golden (the post-norm stage, docs/integer_spec.md) ----
  function automatic logic [PIX_W-1:0] resid_golden(input logic [H*MONARCH_ACC_W-1:0] acc,
                                                    input logic [PIX_W-1:0] skip);
    int c; longint t, p; logic [PIX_W-1:0] o;
    for (c = 0; c < H; c++) begin
      t = (longint'($signed(skip[c*ACT_W +: ACT_W])) <<< decoder_residual_skip_shift(BLK, c)) +
          (longint'($signed(acc[c*MONARCH_ACC_W +: MONARCH_ACC_W])) <<< decoder_residual_main_shift(BLK, c));
      p = t * longint'(decoder_residual_main_mult(BLK, c)) + longint'(decoder_residual_offset(BLK, c));
      p = p >>> decoder_residual_shift(BLK, c);
      o[c*ACT_W +: ACT_W] = (p > 127) ? 8'sd127 : (p < -128) ? -8'sd128 : p[ACT_W-1:0];
    end
    return o;
  endfunction

  // ---- stream capture + golden build + scoreboard ----
  logic [PIX_W-1:0] sarr [NS];
  int in_cnt = 0, ref_cnt = 0, recv = 0, errors = 0;
  logic [PIX_W-1:0] exp_q [$];

  always @(posedge clk) if (rst_n && vin) begin sarr[in_cnt] = pin; in_cnt = in_cnt + 1; end

  always @(posedge clk) if (rst_n && r_vc) begin
    logic [PIX_W-1:0] skip_n;
    // The residual is one round back.
    skip_n = (ref_cnt >= V) ? sarr[ref_cnt - V] : '0;
    exp_q.push_back(resid_golden(r_pw, skip_n));
    ref_cnt = ref_cnt + 1;
  end

  // Outputs of the first round are the pre-roll: their residual predates the
  // stream, so the TB counts them without checking them.
  always @(posedge clk) if (rst_n && dut_vo) begin
    logic [PIX_W-1:0] e; e = exp_q.pop_front(); recv = recv + 1;
    if (recv > V && dut_out !== e) begin errors++;
      if (errors <= 5) $display("  MISMATCH out#%0d got %h exp %h", recv, dut_out, e); end
  end

  // ---- measure stage latencies: v_wa (site_type align), v_dw, v_c (=LAT_MAIN) ----
  int cyc = 0, first_vin = -1, first_vwa = -1, first_vdw = -1;
  int first_vc = -1, first_dut_vo = -1;
  always @(posedge clk) begin
    cyc = cyc + 1;
    if (rst_n && vin   && first_vin < 0) first_vin = cyc;
    if (rst_n && r_vwa && first_vwa < 0) first_vwa = cyc;
    if (rst_n && r_vdw && first_vdw < 0) first_vdw = cyc;
    if (rst_n && r_vc  && first_vc  < 0) first_vc  = cyc;
    if (rst_n && dut_vo && first_dut_vo < 0) first_dut_vo = cyc;
  end

  initial begin
    int r, s, c; logic [PIX_W-1:0] p;
    rst_n = 0; vin = 0; fstart = 0; fstart_early = 0;
    sstart = 0; sstart_early = 0; stype = SITE_X; pin = '0;
    repeat (3) @(negedge clk); rst_n = 1;
    fstart_early = 1; sstart_early = 1; @(negedge clk);
    fstart_early = 0; sstart_early = 0;

    for (r = 0; r < ROUNDS; r++) begin
      for (s = 0; s < V; s++) begin
        for (c = 0; c < H; c++) p[c*ACT_W +: ACT_W] = ACT_W'($random);
        pin    = p;
        fstart = (s == 0);
        sstart = (r == 0 && s == 0);
        fstart_early = (s == V-1);
        if ($random & 1) stype = SITE_Z; else stype = SITE_X;
        vin = 1; @(negedge clk);
      end
    end
    vin = 0; fstart = 0; fstart_early = 0; sstart = 0; sstart_early = 0;
    repeat (160) @(negedge clk);   // drain

    $display("  latencies: valid_in->v_wa=%0d  ->v_dw=%0d  ->v_c=%0d (LAT_MAIN)  ->valid_out=%0d",
             first_vwa - first_vin, first_vdw - first_vin,
             first_vc - first_vin, first_dut_vo - first_vin);
    if ((first_vwa-first_vin != GW+6) || (first_vdw-first_vin != GW+22) ||
        (first_vc-first_vin != GW+22+monarch_core_lat(BLK)) ||
        (first_dut_vo-first_vin != GW+22+POST_NORM_LAT+monarch_core_lat(BLK))) begin
      errors++;
      $display("  LATENCY MISMATCH expected v_wa/v_dw/v_c/out = %0d/%0d/%0d/%0d",
               GW+6, GW+22, GW+22+monarch_core_lat(BLK), GW+22+POST_NORM_LAT+monarch_core_lat(BLK));
    end
    if (errors == 0 && recv == NS)
      $display("TB tb_conv_layer: PASS (%0d outputs, residual aligned)", recv);
    else
      $display("TB tb_conv_layer: FAIL (errors=%0d recv=%0d expected=%0d)", errors, recv, NS);
    $finish;
  end
endmodule
