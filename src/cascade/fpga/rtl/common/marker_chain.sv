// marker_chain.sv — the control markers of one trunk layer (surface and color).
//
// The markers (surface {pad, shot_start, frame_start, site_type}, color
// {pad, shot_start, frame_start}) travel with the data from layer to layer.
// Each bit passes its own delay line of DELAY cycles (g_mk[b].u_dly,
// delay_line PRESERVE with DONT_TOUCH and KEEP_HIERARCHY).
//
// CROSS 1, 2 or 3: the markers then cross an SLR boundary (SLR0 -> SLR1,
// SLR1 -> SLR2, SLR2 -> SLR3) through a TX, an RX and a distribution
// register, each DONT_TOUCH + KEEP (ctrl_slr_*, ctrl2_slr_*, ctrl3_slr_*):
// 3 cycles more. CROSS 0: no crossing.
//
// TAPS > 0 adds TAPS copies of bits FS_BIT and SS_BIT (fse_tb_dist,
// sse_tb_dist, DONT_TOUCH), one cycle after the RX register of the crossing
// (TAP_FROM_IN 0), or one cycle after the input (TAP_FROM_IN 1).
// TAPS = 0 builds no copies (the outputs are 0).
//
// dout is one cycle ahead of the layer input; the caller's sink registers
// restore that cycle. Latency: DELAY, plus 3 with a crossing.

module marker_chain #(
  parameter int W = 4,
  parameter int DELAY = 0,
  parameter int CROSS = 0,                   // 0 none; 1, 2, 3: the boundary
  parameter int TAPS = 0,
  parameter bit TAP_FROM_IN = 1'b0,
  parameter int FS_BIT = 1,
  parameter int SS_BIT = 2
)(
  input  logic                          clk,
  input  logic [W-1:0]                  din,
  output logic [W-1:0]                  dout,
  output logic [(TAPS > 0 ? TAPS : 1)-1:0] fse_tap,
  output logic [(TAPS > 0 ? TAPS : 1)-1:0] sse_tap
);
  initial if (DELAY < 0 || CROSS < 0 || CROSS > 3 || (TAPS > 0 && CROSS == 0 && !TAP_FROM_IN))
    $error("marker_chain: DELAY %0d, CROSS %0d, TAPS %0d", DELAY, CROSS, TAPS);

  logic [W-1:0] chain, rx;
  for (genvar b = 0; b < W; b++) begin : g_mk
    (* DONT_TOUCH = "TRUE", KEEP_HIERARCHY = "TRUE" *)
    delay_line #(.WIDTH(1), .DELAY(DELAY), .PRESERVE(1'b1)) u_dly
      (.clk(clk), .din(din[b]), .dout(chain[b]));
  end

  if (CROSS == 1) begin : g_cross1
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] ctrl_slr_tx;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] ctrl_slr_rx;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] ctrl_slr_dist;
    always_ff @(posedge clk) begin
      ctrl_slr_tx <= chain;
      ctrl_slr_rx <= ctrl_slr_tx;
      ctrl_slr_dist <= ctrl_slr_rx;
    end
    assign rx = ctrl_slr_rx;
    assign dout = ctrl_slr_dist;
  end else if (CROSS == 2) begin : g_cross2
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] ctrl2_slr_tx;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] ctrl2_slr_rx;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] ctrl2_slr_dist;
    always_ff @(posedge clk) begin
      ctrl2_slr_tx <= chain;
      ctrl2_slr_rx <= ctrl2_slr_tx;
      ctrl2_slr_dist <= ctrl2_slr_rx;
    end
    assign rx = ctrl2_slr_rx;
    assign dout = ctrl2_slr_dist;
  end else if (CROSS == 3) begin : g_cross3
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] ctrl3_slr_tx;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] ctrl3_slr_rx;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] ctrl3_slr_dist;
    always_ff @(posedge clk) begin
      ctrl3_slr_tx <= chain;
      ctrl3_slr_rx <= ctrl3_slr_tx;
      ctrl3_slr_dist <= ctrl3_slr_rx;
    end
    assign rx = ctrl3_slr_rx;
    assign dout = ctrl3_slr_dist;
  end else begin : g_local
    assign rx = '0;
    assign dout = chain;
  end

  if (TAPS > 0) begin : g_tap
    logic [W-1:0] tsrc;
    assign tsrc = TAP_FROM_IN ? din : rx;
    (* DONT_TOUCH = "TRUE" *) logic [TAPS-1:0] fse_tb_dist, sse_tb_dist;
    always_ff @(posedge clk) begin
      fse_tb_dist <= {TAPS{tsrc[FS_BIT]}};
      sse_tb_dist <= {TAPS{tsrc[SS_BIT]}};
    end
    assign fse_tap = fse_tb_dist;
    assign sse_tap = sse_tb_dist;
  end else begin : g_no_tap
    assign fse_tap = '0;
    assign sse_tap = '0;
  end

endmodule : marker_chain
