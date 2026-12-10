// tb_conv_layer_site.sv — site straddle (conv_layer SITE_SPLIT) against the
// unsplit layer, bit for bit.
//
// Three conv layers of block BLK with P = 2 sites per clock take the same
// stream from a round_ctrl (flush rounds, three shots):
//   ua  STRADDLE 0 (the reference),
//   ub  STRADDLE 2, XPIPE 3, SITE_SPLIT 1 (site straddle),
//   uc  STRADDLE 2, XPIPE 3, SITE_SPLIT 0 (straddle of both sites).
// ub and uc must match on every cycle. ub must match ua delayed by the
// XPIPE + 3 crossing cycles, on the valid and on every valid output word.
`timescale 1ns/1ps
module tb_conv_layer_site #(
  parameter int GW = 4,
  parameter int BLK = 1
);
  import decoder_pkg::*, surface_pkg::*;
  import decoder_params_pkg::*;
  localparam int P = 2;
  localparam int PW = P * PIX_W;
  localparam int V = GW * GW;
  localparam int RC = V / P + 7;              // cycles per round
  localparam int XPIPE = 3;
  localparam int XLAT = XPIPE + 3;
  localparam int D = 2;                       // marker history depth

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n = 0, run = 0, req = 0;
  logic v, pd, ss, fs, fe;
  site_type_e st;
  logic st_bit;
  round_ctrl #(.V(V), .P(P), .II(1), .FLUSH_ROUNDS(2), .ROUND_CYCLES(RC), .SITE_TYPE(1'b1),
               .GRIDW(GW)) u_ctrl (
    .clk(clk), .rst_n(rst_n), .run(run), .shot_start_req(req), .valid(v), .pad(pd),
    .site_type(st_bit), .shot_start(ss), .frame_start(fs), .frame_end(fe), .site_index());
  assign st = site_type_e'(st_bit);

  // h[i]: the markers, valid and word i cycles ago. Index D - 1 gives the
  // one-cycle-early markers of index D.
  logic [3:0] mh [0:D];
  logic vh [0:D];
  logic [PW-1:0] ph [0:D];
  always_ff @(posedge clk) begin
    mh[0] <= {pd, ss, fs, logic'(st)};
    vh[0] <= rst_n && v;
    for (int w = 0; w < PW; w += 32) ph[0][w +: 32] <= $urandom;
    for (int i = 1; i <= D; i++) begin mh[i] <= mh[i-1]; vh[i] <= vh[i-1]; ph[i] <= ph[i-1]; end
  end

  logic [PW-1:0] oa, ob, oc;
  logic va, vb, vc;
  conv_layer #(.BLOCK_IDX(BLK), .V(V), .GRIDW(GW), .ROUND_OFFSET(0), .P(P)) ua (
    .clk(clk), .rst_n(rst_n), .valid_in(vh[D]), .site_type(site_type_e'(mh[D][0])),
    .frame_start(mh[D][1]), .frame_start_early(mh[D-1][1]),
    .stream_start(mh[D][2]), .stream_start_early(mh[D-1][2]), .pad(mh[D][3]), .pad_early(mh[D-1][3]),
    .fse_tb_in('0), .sse_tb_in('0), .valid_tb_in('0), .pixel_in(ph[D]), .pixel_out(oa), .valid_out(va));
  conv_layer #(.BLOCK_IDX(BLK), .V(V), .GRIDW(GW), .ROUND_OFFSET(0), .P(P),
               .STRADDLE(2), .XPIPE(XPIPE), .SITE_SPLIT(1)) ub (
    .clk(clk), .rst_n(rst_n), .valid_in(vh[D]), .site_type(site_type_e'(mh[D][0])),
    .frame_start(mh[D][1]), .frame_start_early(mh[D-1][1]),
    .stream_start(mh[D][2]), .stream_start_early(mh[D-1][2]), .pad(mh[D][3]), .pad_early(mh[D-1][3]),
    .fse_tb_in('0), .sse_tb_in('0), .valid_tb_in('0), .pixel_in(ph[D]), .pixel_out(ob), .valid_out(vb));
  conv_layer #(.BLOCK_IDX(BLK), .V(V), .GRIDW(GW), .ROUND_OFFSET(0), .P(P),
               .STRADDLE(2), .XPIPE(XPIPE), .SITE_SPLIT(0)) uc (
    .clk(clk), .rst_n(rst_n), .valid_in(vh[D]), .site_type(site_type_e'(mh[D][0])),
    .frame_start(mh[D][1]), .frame_start_early(mh[D-1][1]),
    .stream_start(mh[D][2]), .stream_start_early(mh[D-1][2]), .pad(mh[D][3]), .pad_early(mh[D-1][3]),
    .fse_tb_in('0), .sse_tb_in('0), .valid_tb_in('0), .pixel_in(ph[D]), .pixel_out(oc), .valid_out(vc));

  // ua delayed by XLAT cycles.
  logic [PW-1:0] oa_d [XLAT];
  logic va_d [XLAT];
  always_ff @(posedge clk) begin
    oa_d[0] <= oa;
    va_d[0] <= va;
    for (int i = 1; i < XLAT; i++) begin oa_d[i] <= oa_d[i-1]; va_d[i] <= va_d[i-1]; end
  end

  int errs = 0, nv = 0, nz = 0, cyc = 0;
  always @(posedge clk) begin
    cyc++;
    if (cyc > 40) begin
      if (vb !== vc || vb !== va_d[XLAT-1]) begin
        errs++;
        if (errs < 10) $display("valid mismatch at %0d: site %b both %b ref %b", cyc, vb, vc, va_d[XLAT-1]);
      end
      if (vb === 1'b1) begin
        nv++;
        if (ob != '0) nz++;
        if (ob !== oc || ob !== oa_d[XLAT-1]) begin
          errs++;
          if (errs < 10) $display("data mismatch at %0d", cyc);
        end
      end
    end
  end

  initial begin
    repeat (20) @(posedge clk);
    rst_n = 1;
    repeat (10) @(posedge clk);
    for (int shot = 0; shot < 3; shot++) begin
      req = 1; @(posedge clk); req = 0;
      run = 1;
      repeat ((4 + shot) * RC) @(posedge clk);
      run = 0;
      repeat (5 * RC) @(posedge clk);
    end
    repeat (400) @(posedge clk);
    $display("conv_layer_site: %0d valid outputs compared (%0d nonzero), %0d errors -> %s",
             nv, nz, errs, (errs == 0 && nz > 0) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
