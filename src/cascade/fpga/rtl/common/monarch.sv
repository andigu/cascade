// monarch.sv — the Monarch pointwise stage of one layer.
//
//   din -> expand core -> leaky requant -> contract core -> dout
//
// The generated da4ml cores monarch_e{BLOCK} and monarch_c{BLOCK} (picked by
// the generated monarch_e_sel and monarch_c_sel) hold the INT4 weights and
// output MONARCH_ACC_W-bit accumulators. The expand requant is a power of
// two, so shift_requant adds the bias and the rounding half, shifts, and
// clamps (leaky for a negative code, EXPAND_LEAK_SHIFT). dout is the contract
// accumulators.
//
// SERIAL 0: the cores take INT8 lanes. Latency E_LAT + SHIFT_REQUANT_LAT +
// C_LAT; a valid shift register of that length (vsr) gives valid_out.
//
// SERIAL 1: a site takes II cycles. Each core sees one LANE_BITS slice of
// every lane per cycle, most significant first, and monarch_serial_core
// accumulates its output over the slices. The accumulators lack k M(1)
// (cascade.fpga.gen.color, "Cycles per site"); the generator folds it into the
// expand requant add and the post-norm offset. din must hold for one cycle
// at valid_in; dout holds from valid_out until the next site. Latency
// E_LAT + C_LAT + 2 CORE_OVH + SHIFT_REQUANT_LAT, CORE_OVH = II + 3 (2 at
// II = 1).
//
// SERIAL 0 puts DONT_TOUCH + KEEP on the valid shift register (vsr); SERIAL 1
// puts SHREG_EXTRACT = "no" on the requant valid (e_vsr). EXP is the
// expanded width. The caller sets keep_hierarchy on the instance.
module monarch import decoder_pkg::*, decoder_params_pkg::*; #(
  parameter int BLOCK = 0,
  parameter int EXP = 2 * H,
  parameter int E_LAT = 1,          // expand core latency
  parameter int C_LAT = 1,          // contract core latency
  parameter bit SERIAL = 1'b0,
  parameter int II = 1,
  parameter int LANE_BITS = 8
)(
  input  logic                       clk,
  input  logic                       rst_n,
  input  logic                       valid_in,
  input  logic [PIX_W-1:0]           din,
  output logic [H*MONARCH_ACC_W-1:0] dout,
  output logic                       valid_out
);
  localparam int AW = MONARCH_ACC_W;

  logic [EXP*AW-1:0] e_acc;
  logic [EXP*ACT_W-1:0] e_q;

  // One leaky requant per expanded channel. The constants are bound to
  // localparams first; Icarus rejects a genvar in a function call in a port
  // expression.
  for (genvar ch = 0; ch < EXP; ch++) begin : g_rq_e
    localparam logic signed [31:0] ADD = decoder_expand_rq_add(BLOCK, ch);
    localparam int SHIFT = decoder_expand_rq_shift(BLOCK, ch);
    logic [ACT_W-1:0] q;
    assign e_q[ch*ACT_W +: ACT_W] = q;
    shift_requant #(.ACCW(AW), .ADD(ADD), .SHIFT(SHIFT), .RELU(1'b1),
                    .LEAK_SHIFT(EXPAND_LEAK_SHIFT)) u_rq
      (.clk(clk), .acc(e_acc[ch*AW +: AW]), .q(q));
  end

  if (!SERIAL) begin : g_par
    monarch_e_sel #(.BLOCK_IDX(BLOCK)) u_sel_e (.clk(clk), .model_inp(din), .model_out(e_acc));
    monarch_c_sel #(.BLOCK_IDX(BLOCK)) u_sel_c (.clk(clk), .model_inp(e_q), .model_out(dout));

    localparam int LAT = E_LAT + SHIFT_REQUANT_LAT + C_LAT;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [LAT-1:0] vsr;
    always_ff @(posedge clk)
      if (!rst_n) vsr <= '0;
      else vsr <= {vsr, valid_in};
    assign valid_out = vsr[LAT-1];
  end else begin : g_ser
    logic e_v;
    logic [EXP*LANE_BITS-1:0] e_lanes;
    logic [H*LANE_BITS-1:0] x_lanes;
    logic [EXP*AW-1:0] e_out;
    logic [H*AW-1:0] c_out;

    monarch_e_sel #(.BLOCK_IDX(BLOCK)) u_sel_e (.clk(clk), .model_inp(x_lanes), .model_out(e_out));
    monarch_c_sel #(.BLOCK_IDX(BLOCK)) u_sel_c (.clk(clk), .model_inp(e_lanes), .model_out(c_out));

    monarch_serial_core #(.N_IN(H), .N_OUT(EXP), .CORE_LAT(E_LAT), .II(II), .LANE_BITS(LANE_BITS)) u_e (
      .clk(clk), .rst_n(rst_n), .valid_in(valid_in), .din(din),
      .lanes(x_lanes), .core_out(e_out), .acc(e_acc), .valid_out(e_v));

    (* shreg_extract = "no" *) logic [SHIFT_REQUANT_LAT-1:0] e_vsr;
    always_ff @(posedge clk)
      if (!rst_n) e_vsr <= '0; else e_vsr <= {e_vsr, e_v};

    monarch_serial_core #(.N_IN(EXP), .N_OUT(H), .CORE_LAT(C_LAT), .II(II), .LANE_BITS(LANE_BITS)) u_c (
      .clk(clk), .rst_n(rst_n), .valid_in(e_vsr[SHIFT_REQUANT_LAT-1]), .din(e_q),
      .lanes(e_lanes), .core_out(c_out), .acc(dout), .valid_out(valid_out));
  end

endmodule : monarch
