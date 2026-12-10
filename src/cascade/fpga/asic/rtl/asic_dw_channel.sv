// asic_dw_channel.sv: the constant-weight form of rtl/common/dw_channel.sv,
// which depthwise_conv instantiates under ASIC_CONST_WEIGHTS. The DSP stages
// are asic_dot3_const with the X and Z kernels as parameters (W_X, W_Z), and
// `sel` carries the skewed site type of each stage (one bit per stage). The
// ports, the latency and every result equal those of dw_channel with W_MODE 0,
// IN_REG 0 and NRQ 1, the form of the surface decoder. ASIC_PIPE adds one
// clock (DOT_EXTRA).
module asic_dw_channel import decoder_pkg::*; #(
  parameter int NG = 9,
  parameter int ACCW = 21,
  parameter int W_MODE = 0,
  parameter int SELW = 1,
  parameter bit A_KEEP = 1'b0,      // unused: dsp_a_q is always DONT_TOUCH + KEEP
  parameter bit VALID_KEEP = 1'b0,  // unused: the valid registers are always DONT_TOUCH + KEEP
  parameter int SLW = 1,
  parameter logic [7:0] RQ_SHIFTS = '0,
  parameter int PAD = 0,
  parameter logic [NG*24-1:0] W_X = '0,   // NG groups of 3 INT8 weights, X sites
  parameter logic [NG*24-1:0] W_Z = '0    // NG groups of 3 INT8 weights, Z sites
)(
  input  logic                clk,
  input  logic                rst_n,
  input  logic                valid_in,
  input  logic [NG*24-1:0]    x,
  input  logic [NG*24-1:0]    weights,    // unused: the kernels are W_X, W_Z
  input  logic [SELW-1:0]     sel,        // bit g: 1 = Z kernel at stage g (skewed)
  input  logic [SLW-1:0]      slice_late, // unused
  output logic [ACT_W-1:0]    dout,
  output logic                valid_out
);
  localparam int GW = 3 * ACT_W;
`ifdef ASIC_PIPE
  localparam int DOT_EXTRA = 1;
`else
  localparam int DOT_EXTRA = 0;
`endif

  initial begin
    if (W_MODE != 0)
      $error("asic_dw_channel: only W_MODE 0");
    if (SELW != NG)
      $error("asic_dw_channel: SELW must equal NG (one select per stage)");
  end

  // ---- skew and the operand register ---------------------------------------------
  logic [NG*GW-1:0] skewed;
  systolic_skew #(.N_GROUPS(NG), .GROUP_W(GW)) u_skew (
    .clk(clk), .ce(1'b1), .din(x), .dout(skewed));

  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [NG*GW-1:0] dsp_a_q;
  always_ff @(posedge clk) dsp_a_q <= skewed;

  // ---- cascade -------------------------------------------------------------------
  logic signed [57:0] pc [NG+1];
  assign pc[0] = '0;
  for (genvar i = 0; i < NG; i++) begin : g_casc
    asic_dot3_const #(.USE_PCIN(i != 0), .WX(W_X[i*GW +: GW]), .WZ(W_Z[i*GW +: GW])) u_dsp (
      .clk(clk), .ce(1'b1),
      .a(dsp_a_q[i*GW +: GW]), .sel(sel[i]),
      .pcin(pc[i]), .pcout(pc[i+1]));
  end

  // The valid: the operand register, NG cascade hops + 2 + DOT_EXTRA, and
  // the accumulator register.
  localparam int VS = NG + 2 + DOT_EXTRA;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic dsp_valid_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [VS-1:0] vsr;
  always_ff @(posedge clk)
    if (!rst_n) begin dsp_valid_q <= 1'b0; vsr <= '0; end
    else begin dsp_valid_q <= valid_in; vsr <= {vsr[VS-2:0], dsp_valid_q}; end

  logic signed [ACCW-1:0] acc_q;
  logic acc_v;
  always_ff @(posedge clk) begin
    acc_q <= pc[NG][ACCW-1:0];
    if (!rst_n) acc_v <= 1'b0; else acc_v <= vsr[VS-1];
  end

  // ---- requant ----------------------------------------------------------------------
  localparam int SHIFT = int'(RQ_SHIFTS);
  localparam logic signed [31:0] ADD = (SHIFT > 0) ? (32'sd1 <<< (SHIFT - 1)) : 32'sd0;
  logic [ACT_W-1:0] q;
  shift_requant #(.ACCW(ACCW), .ADD(ADD), .SHIFT(SHIFT), .RELU(1'b0)) u_rq (
    .clk(clk), .acc(acc_q), .q(q));
  delay_line #(.WIDTH(ACT_W), .DELAY(PAD)) u_pad (.clk(clk), .din(q), .dout(dout));

  localparam int RQ_LAT = SHIFT_REQUANT_LAT + PAD;
  logic [RQ_LAT-1:0] rq_vsr;
  always_ff @(posedge clk)
    if (!rst_n) rq_vsr <= '0; else rq_vsr <= {rq_vsr, acc_v};
  assign valid_out = rq_vsr[RQ_LAT-1];

endmodule : asic_dw_channel
