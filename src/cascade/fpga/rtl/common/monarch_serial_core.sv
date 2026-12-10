// monarch_serial_core.sv — one serial core of the serial Monarch stage
// (monarch SERIAL 1): the slices of din into the core, and the accumulator of
// its output. The core sits outside (its select module names it by layer).
// Latency CORE_LAT + II + 3 from valid_in to valid_out: the input
// register, the capture, II slice registers, the core, and the
// accumulator. The input register gives the capture enable a copy per bank
// of 8 lanes. At II = 1 a site is one slice, so the slice register takes din
// directly: latency CORE_LAT + 2 (CORE_OVH of color_pkg).
module monarch_serial_core import decoder_pkg::*, decoder_params_pkg::*; #(
  parameter int N_IN = 32,
  parameter int N_OUT = 64,
  parameter int CORE_LAT = 1,
  parameter int II = 4,
  parameter int LANE_BITS = 2
)(
  input  logic                              clk,
  input  logic                              rst_n,
  input  logic                              valid_in,
  input  logic [N_IN*ACT_W-1:0]             din,
  output logic [N_IN*LANE_BITS-1:0]   lanes,
  input  logic [N_OUT*MONARCH_ACC_W-1:0]    core_out,
  output logic [N_OUT*MONARCH_ACC_W-1:0]    acc,
  output logic                              valid_out
);
  localparam int B = LANE_BITS;
  localparam int AW = MONARCH_ACC_W;
  localparam int SLW = (II > 1) ? $clog2(II) : 1;

  // {valid, first, last} of the slice entering the slice register.
  logic [2:0] side_in;
  if (II == 1) begin : g_direct
    always_ff @(posedge clk) lanes <= din;
    assign side_in = {valid_in, 2'b11};
  end else begin : g_slices
  // The input register, with one copy of its valid per bank of 8 lanes.
  localparam int NBK = (N_IN + 7) / 8;
  logic [N_IN*ACT_W-1:0] din_q;
  (* DONT_TOUCH = "TRUE" *) logic [NBK-1:0] vin_q;
  always_ff @(posedge clk) begin
    din_q <= din;
    if (!rst_n) vin_q <= '0;
    else vin_q <= {NBK{valid_in}};
  end

  // The input, held for the slices; k counts the slice, most significant first.
  logic [N_IN*ACT_W-1:0] x_q;
  (* max_fanout = 64 *) logic [SLW-1:0] k;
  (* max_fanout = 64 *) logic active;
  for (genvar bk = 0; bk < NBK; bk++) begin : g_cap
    localparam int LO = bk * 8 * ACT_W;
    localparam int W = ((N_IN - bk * 8 < 8) ? N_IN - bk * 8 : 8) * ACT_W;
    always_ff @(posedge clk) if (vin_q[bk]) x_q[LO +: W] <= din_q[LO +: W];
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      active <= 1'b0;
      k <= '0;
    end else if (vin_q[0]) begin
      active <= 1'b1;
      k <= '0;
    end else if (active) begin
      active <= k != SLW'(II - 1);
      k <= (k == SLW'(II - 1)) ? '0 : k + 1'b1;
    end
  end

  // The slice register: lane i of slice k is bits [8 - B (k+1) +: B] of x_i,
  // with the top bit inverted below the top slice.
  always_ff @(posedge clk)
    for (int i = 0; i < N_IN; i++) begin
      logic [B-1:0] s;
      s = x_q[i*ACT_W + ACT_W - B*(int'(k) + 1) +: B];
      lanes[i*B +: B] <= (k == '0) ? s : {~s[B-1], s[B-2:0]};
    end
  assign side_in = {active, k == '0, k == SLW'(II - 1)};
  end

  // {valid, first, last} of the slice, beside the core.
  localparam int SIDE = CORE_LAT + 1;
  (* shreg_extract = "no", max_fanout = 64 *) logic [2:0] side [SIDE];
  always_ff @(posedge clk) begin
    side[0] <= side_in;
    for (int j = 1; j < SIDE; j++) side[j] <= side[j-1];
    if (!rst_n) for (int j = 0; j < SIDE; j++) side[j][2] <= 1'b0;
  end

  // acc = 2^B acc + out, starting at the top slice.
  logic [2:0] s_out;
  assign s_out = side[SIDE-1];
  always_ff @(posedge clk) begin
    if (s_out[2])
      for (int j = 0; j < N_OUT; j++)
        acc[j*AW +: AW] <= (s_out[1] ? '0 : (acc[j*AW +: AW] << B)) + core_out[j*AW +: AW];
    if (!rst_n) valid_out <= 1'b0;
    else valid_out <= s_out[2] && s_out[0];
  end

endmodule : monarch_serial_core
