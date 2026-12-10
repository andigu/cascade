// dw_channel.sv — one depthwise channel on a cascade of NG DSP58 INT8 dot3
// stages, then a rounding-shift requant to INT8.
//
//   x -> [IN_REG] -> systolic_skew -> dsp_a_q -> NG x dsp58_dot3 -> acc
//     -> shift_requant (one per slice, NRQ) -> [slice select] -> PAD registers
//
// x holds NG groups of three INT8 taps; group g is delayed g cycles to meet
// the partial sum on its PCIN.
//
// Weights. W_MODE 0 (port): `weights` drives the B ports; the caller selects
// and skews them. W_MODE 1 (table): `sel` indexes a constant table of NSEL
// weight sets. The index is skewed like x, and each group reads its three
// weights into a register beside its B port. TABLE holds set s of group g at
// [(g*NSEL + s)*24 +: 24]. IN_REG registers x only; a caller with IN_REG
// registers the index itself.
//
// Requant. q = clamp((acc + 2^(n-1)) >>> n). With NRQ > 1 the channel serves
// NRQ slices, each with its own shift n = RQ_SHIFTS[8k +: 8]; slice_late (the
// slice index of the accumulator, from the caller) picks one into a register.
//
// Attributes: A_KEEP puts DONT_TOUCH + KEEP on dsp_a_q, VALID_KEEP on
// dsp_valid_q and vsr. The caller sets keep_hierarchy on the instance.
//
// Latency from valid_in to valid_out: IN_REG + 1 + NG + 2 + 1 +
// SHIFT_REQUANT_LAT (+ 1 with NRQ > 1) + PAD.
module dw_channel import decoder_pkg::*; #(
  parameter int NG = 9,
  parameter int ACCW = 21,
  parameter int W_MODE = 0,
  parameter int NSEL = 1,
  parameter int SELW = 1,
  parameter logic [NG*NSEL*24-1:0] TABLE = '0,
  parameter bit IN_REG = 1'b0,
  parameter bit A_KEEP = 1'b0,
  parameter bit VALID_KEEP = 1'b0,
  parameter int NRQ = 1,
  parameter int SLW = 1,
  parameter logic [NRQ*8-1:0] RQ_SHIFTS = '0,
  parameter int PAD = 0
)(
  input  logic                clk,
  input  logic                rst_n,
  input  logic                valid_in,
  input  logic [NG*24-1:0]    x,
  input  logic [NG*24-1:0]    weights,
  input  logic [SELW-1:0]     sel,
  input  logic [SLW-1:0]      slice_late,
  output logic [ACT_W-1:0]    dout,
  output logic                valid_out
);
  localparam int GW = 3 * ACT_W;

  // ---- input register --------------------------------------------------------
  logic [NG*GW-1:0] x_in;
  if (IN_REG) begin : g_in
    always_ff @(posedge clk) x_in <= x;
  end else begin : g_no_in
    assign x_in = x;
  end

  // ---- skew and the DSP column operands ------------------------------------------
  logic [NG*GW-1:0] skewed;
  systolic_skew #(.N_GROUPS(NG), .GROUP_W(GW)) u_skew (
    .clk(clk), .ce(1'b1), .din(x_in), .dout(skewed));

  logic [NG*GW-1:0] a_op, b_op;
  if (A_KEEP) begin : g_a_keep
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [NG*GW-1:0] dsp_a_q;
    always_ff @(posedge clk) dsp_a_q <= skewed;
    assign a_op = dsp_a_q;
  end else begin : g_a
    logic [NG*GW-1:0] dsp_a_q;
    always_ff @(posedge clk) dsp_a_q <= skewed;
    assign a_op = dsp_a_q;
  end

  if (W_MODE == 0) begin : g_wport
    assign b_op = weights;
  end else begin : g_wtable
    logic [NG*SELW-1:0] sel_groups;
    systolic_skew #(.N_GROUPS(NG), .GROUP_W(SELW)) u_sel_skew (
      .clk(clk), .ce(1'b1), .din({NG{sel}}), .dout(sel_groups));
    for (genvar g = 0; g < NG; g++) begin : g_w
      localparam logic [NSEL*GW-1:0] ROM = TABLE[g*NSEL*GW +: NSEL*GW];
      // The table read has its own register beside the DSP58 B port.
      logic [GW-1:0] w_q;
      always_ff @(posedge clk) w_q <= ROM[sel_groups[g*SELW +: SELW]*GW +: GW];
      assign b_op[g*GW +: GW] = w_q;
    end
  end

  // ---- cascade -------------------------------------------------------------------
  logic signed [57:0] pc [NG+1];
  assign pc[0] = '0;
  for (genvar i = 0; i < NG; i++) begin : g_casc
    dsp58_dot3 #(.USE_PCIN(i != 0), .USE_PCOUT(i != NG-1)) u_dsp (
      .clk(clk), .ce(1'b1),
      .a(a_op[i*GW +: GW]), .b(b_op[i*GW +: GW]),
      .pcin(pc[i]), .pcout(pc[i+1]));
  end

  // The input register delays the valid by one cycle.
  logic valid_in_r;
  if (IN_REG) begin : g_v_in
    always_ff @(posedge clk) if (!rst_n) valid_in_r <= 1'b0; else valid_in_r <= valid_in;
  end else begin : g_v_direct
    assign valid_in_r = valid_in;
  end

  // The valid: the operand register, NG PREG hops + 2 (the DSP58 AREG and
  // MREG), and the accumulator register.
  logic v_dsp;
  logic [NG+1:0] v_casc;
  if (VALID_KEEP) begin : g_v_keep
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic dsp_valid_q;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [NG+1:0] vsr;
    always_ff @(posedge clk)
      if (!rst_n) begin dsp_valid_q <= 1'b0; vsr <= '0; end
      else begin dsp_valid_q <= valid_in_r; vsr <= {vsr[NG:0], dsp_valid_q}; end
    assign v_casc = vsr;
  end else begin : g_v
    logic dsp_valid_q;
    logic [NG+1:0] vsr;
    always_ff @(posedge clk)
      if (!rst_n) begin dsp_valid_q <= 1'b0; vsr <= '0; end
      else begin dsp_valid_q <= valid_in_r; vsr <= {vsr[NG:0], dsp_valid_q}; end
    assign v_casc = vsr;
  end

  // The P output of the last DSP58, registered before the requant.
  logic signed [ACCW-1:0] acc_q;
  logic acc_v;
  always_ff @(posedge clk) begin
    acc_q <= pc[NG][ACCW-1:0];
    if (!rst_n) acc_v <= 1'b0; else acc_v <= v_casc[NG+1];
  end

  // ---- requant ----------------------------------------------------------------------
  logic [NRQ*ACT_W-1:0] q_sl;
  for (genvar k = 0; k < NRQ; k++) begin : g_rq
    localparam int SHIFT = int'(RQ_SHIFTS[k*8 +: 8]);
    localparam logic signed [31:0] ADD = (SHIFT > 0) ? (32'sd1 <<< (SHIFT - 1)) : 32'sd0;
    shift_requant #(.ACCW(ACCW), .ADD(ADD), .SHIFT(SHIFT), .RELU(1'b0)) u_rq (
      .clk(clk), .acc(acc_q), .q(q_sl[k*ACT_W +: ACT_W]));
  end
  logic [ACT_W-1:0] q;
  if (NRQ > 1) begin : g_slice
    // The slice select register: the requant of slice slice_late.
    always_ff @(posedge clk) q <= q_sl[slice_late*ACT_W +: ACT_W];
  end else begin : g_one
    assign q = q_sl[ACT_W-1:0];
  end
  delay_line #(.WIDTH(ACT_W), .DELAY(PAD)) u_pad (.clk(clk), .din(q), .dout(dout));

  localparam int RQ_LAT = SHIFT_REQUANT_LAT + (NRQ > 1 ? 1 : 0) + PAD;
  logic [RQ_LAT-1:0] rq_vsr;
  always_ff @(posedge clk)
    if (!rst_n) rq_vsr <= '0; else rq_vsr <= {rq_vsr, acc_v};
  assign valid_out = rq_vsr[RQ_LAT-1];

endmodule : dw_channel
