// fp32_tail.sv — the FP32 tail of surface and color: the per-round integer
// head sum -> int_to_fp32 (u_deq) -> optional input register -> gru_cell
// (u_gru) -> linear_readout (u_ro) -> decision.
//
// IN_REG = 1 puts one register stage between the dequant and the GRU
// (fv_q, xf_q, fp_stream_start_q; color); fv_q has max_fanout 64. IN_REG = 0
// connects the dequant straight to the GRU (surface).
// DEQ_LANES and RO_LANES set the DSPFP32 lanes of the dequant and the
// readout (0: one per channel or product). The other parameters pass to
// gru_cell. The outputs xf/fv (dequant), h/h_valid (GRU) and logit stay
// visible for the co-simulation probes of the tops.
// Latency: int_to_fp32 + IN_REG + gru_cell + linear_readout.

module fp32_tail import decoder_pkg::*, decoder_params_pkg::*, fp32_pkg::*; #(
  parameter int IN = H,
  parameter int SUM_W = 16,
  parameter int HID = PARAM_GRU_HIDDEN,
  parameter bit IN_REG = 1'b0,
  parameter int DEQ_LANES = 0,
  parameter int RO_LANES = 0,
  // gru_cell
  parameter bit FOLD_GATES = 1'b0,
  parameter int P_ENGINES = 1,
  parameter bit CTRL_COPIES = 1'b0,
  parameter int H_LANES = 0,
  parameter bit IH_ON_P = 1'b0,
  parameter int ROUND_CYCLES = 0,
  parameter bit ELEM_FUSE = 1'b0,
  parameter bit LUT_FAST = 1'b0,
  parameter bit IH_FOLD = 1'b0,
  parameter bit OPND_REG = 1'b0
)(
  input  logic              clk,
  input  logic              rst_n,
  input  logic              valid_in,
  input  logic              stream_start,
  input  logic [IN*SUM_W-1:0] din,
  input  logic [31:0]       scale,
  output logic [IN*32-1:0]  xf,
  output logic              fv,
  output logic [HID*32-1:0] h,
  output logic              h_valid,
  output logic [31:0]       logit,
  output logic              decision,
  output logic              valid_out
);
  logic fp_stream_start;
  int_to_fp32 #(.CH(IN), .IN_W(SUM_W), .LANES(DEQ_LANES)) u_deq (
    .clk(clk), .rst_n(rst_n), .valid_in(valid_in), .stream_start(stream_start),
    .din(din), .scale(scale), .dout(xf), .stream_start_out(fp_stream_start),
    .valid_out(fv));

  logic gv, gclear;
  logic [IN*32-1:0] gx;
  if (IN_REG) begin : g_in_reg
    (* max_fanout = 64 *) logic fv_q;
    logic fp_stream_start_q;
    logic [IN*32-1:0] xf_q;
    always_ff @(posedge clk) begin
      xf_q <= xf;
      fp_stream_start_q <= fp_stream_start;
      if (!rst_n) fv_q <= 1'b0; else fv_q <= fv;
    end
    assign gv = fv_q;
    assign gclear = fp_stream_start_q;
    assign gx = xf_q;
  end else begin : g_in_direct
    assign gv = fv;
    assign gclear = fp_stream_start;
    assign gx = xf;
  end

  gru_cell #(.IN(IN), .HID(HID), .FOLD_GATES(FOLD_GATES), .P_ENGINES(P_ENGINES),
             .CTRL_COPIES(CTRL_COPIES), .H_LANES(H_LANES), .IH_ON_P(IH_ON_P),
             .ROUND_CYCLES(ROUND_CYCLES), .ELEM_FUSE(ELEM_FUSE), .LUT_FAST(LUT_FAST),
             .IH_FOLD(IH_FOLD), .OPND_REG(OPND_REG)) u_gru (
    .clk(clk), .rst_n(rst_n), .valid_in(gv), .clear(gclear), .x(gx),
    .h(h), .valid_out(h_valid));

  linear_readout #(.IN(HID), .LANES(RO_LANES)) u_ro (
    .clk(clk), .rst_n(rst_n), .valid_in(h_valid), .h(h),
    .logit(logit), .decision(decision), .valid_out(valid_out));

endmodule : fp32_tail
