// head_core.sv — the shared middle of the check-to-data heads (surface
// data_head, color color_head): from a window of K taps per channel to the
// sum over the data qubits of a round.
//
//   window -> depthwise (folded_layer u_hdw, weight set by `set`) -> Monarch
//          expand (monarch_he) -> leaky requant -> Monarch contract
//          (monarch_hc) -> requant -> sum over the round's data qubits
//
// The depthwise runs on DSP58s folded over F cycles per data qubit. Its
// requant multiplier is the power of two 2^(WIDE_SHIFT - n), so the DSP58
// requant equals a rounding shift by n. The tag carries {first, last,
// stream}: the first and last data qubit of a round and the first emitted
// round of a shot. The cores have no valid port, so {valid, tag} travel
// beside them in a shift register (mon_sr). The sum restarts on `first` and
// leaves on `last`, with stream_start_out on the first round of a shot.
//
// SUM_BANKED = 1: a copy of the last mon_sr stage per bank of 2 channels
// drives that bank's accumulators, loaded through one more copy per group of
// 4 banks a stage earlier (mon_g, mon_b, DONT_TOUCH). SR_EXT = 1: the caller
// holds mon_sr; head_core sends it sr_d and reads its stages on sr_q.
//
// dw_out, main_acc and head_out with their valids are the probes of the
// co-simulation (head_depthwise, head_main, head_out).
// Latency: folded_layer_lat(K, F) + the Monarch stage + 1.

module head_core import decoder_pkg::*, decoder_params_pkg::*; #(
  parameter int K = 8,                       // window taps per channel
  parameter int F = 8,                       // depthwise fold
  parameter int SUM_W = 16,
  parameter bit VALID_COPIES = 1'b0,         // folded_layer VALID_COPIES
  parameter bit VALID_IN_C = 1'b1,           // folded_layer VALID_IN_C
  parameter bit SUM_BANKED = 1'b0,
  parameter bit SR_EXT = 1'b0
)(
  input  logic                  clk,
  input  logic                  rst_n,
  input  logic                  valid_in,
  input  logic [H/F-1:0]        valid_in_c,  // copies of valid_in (VALID_COPIES)
  input  logic                  set,         // depthwise weight set
  input  logic [2:0]            tag_in,      // {first, last, stream}
  input  logic [H*K*ACT_W-1:0]  x,
  output logic [H*SUM_W-1:0]    sum_out,
  output logic                  stream_start_out,
  output logic                  valid_out,
  output logic [PIX_W-1:0]      dw_out,
  output logic                  dw_v,
  output logic [H*MONARCH_ACC_W-1:0] main_acc,
  output logic                  main_v,
  output logic [PIX_W-1:0]      head_out,
  output logic                  out_v,
  output logic [3:0]            sr_d,        // {dw_v, dw_flags}: mon_sr input (SR_EXT)
  input  logic [4*(HEAD_EXPAND_LAT + 2*SHIFT_REQUANT_LAT + HEAD_CONTRACT_LAT)-1:0] sr_q  // mon_sr stages (SR_EXT)
);
  function automatic logic [2*H*32-1:0] head_dw_rq();
    logic [2*H*32-1:0] rq;
    for (int s = 0; s < 2; s++)
      for (int o = 0; o < H; o++)
        rq[(s*H + o)*32 +: 32] = 32'd1 << (WIDE_SHIFT - decoder_head_dw_shift(o));
    return rq;
  endfunction

  initial
    for (int o = 0; o < H; o++)
      if (WIDE_SHIFT - decoder_head_dw_shift(o) >= WIDE_RQ_W)
        $error("head_core: depthwise shift of channel %0d is below %0d", o, WIDE_SHIFT - WIDE_RQ_W + 1);

  // ---- depthwise: a folded DSP58 layer ------------------------------------------
  logic [2:0] dw_flags;
  folded_layer #(.K(K), .OUT(H), .F(F), .NSETS(2), .DEPTHWISE(1'b1),
                 .RELU(1'b0), .TAG_W(3), .VALID_COPIES(VALID_COPIES), .VALID_IN_C(VALID_IN_C),
                 .W(HEAD_DEPTHWISE_W), .RQ(head_dw_rq()))
    u_hdw (.clk(clk), .rst_n(rst_n), .valid_in(valid_in), .valid_in_c(valid_in_c), .set(2'(set)),
           .tag_in(tag_in), .x(x), .y(dw_out), .tag_out(dw_flags), .valid_out(dw_v));

  // ---- Monarch expand -> leaky requant -> contract -> requant ---------------------
  localparam int AW = MONARCH_ACC_W;
  localparam int MAIN_LAT = HEAD_EXPAND_LAT + SHIFT_REQUANT_LAT + HEAD_CONTRACT_LAT;
  localparam int OUT_LAT = MAIN_LAT + SHIFT_REQUANT_LAT;

  logic [2*H*AW-1:0] e_acc;
  logic [2*H*ACT_W-1:0] e_q;

  monarch_he u_core_e (.clk(clk), .model_inp(dw_out), .model_out(e_acc));
  monarch_hc u_core_c (.clk(clk), .model_inp(e_q), .model_out(main_acc));

  // The constants are bound to localparams first; Icarus rejects a genvar in
  // a function call in a port expression.
  for (genvar ch = 0; ch < 2*H; ch++) begin : g_rq_e
    localparam logic signed [31:0] ADD = decoder_head_expand_rq_add(ch);
    localparam int SHIFT = decoder_head_expand_rq_shift(ch);
    logic [ACT_W-1:0] q;
    assign e_q[ch*ACT_W +: ACT_W] = q;
    shift_requant #(.ACCW(AW), .ADD(ADD), .SHIFT(SHIFT), .RELU(1'b1),
                    .LEAK_SHIFT(EXPAND_LEAK_SHIFT)) u_rq
      (.clk(clk), .acc(e_acc[ch*AW +: AW]), .q(q));
  end

  for (genvar ch = 0; ch < H; ch++) begin : g_rq_c
    localparam logic signed [31:0] ADD = decoder_head_contract_rq_add(ch);
    localparam int SHIFT = decoder_head_contract_rq_shift(ch);
    logic [ACT_W-1:0] q;
    assign head_out[ch*ACT_W +: ACT_W] = q;
    shift_requant #(.ACCW(AW), .ADD(ADD), .SHIFT(SHIFT), .RELU(1'b0)) u_rq
      (.clk(clk), .acc(main_acc[ch*AW +: AW]), .q(q));
  end

  // ---- {valid, first, last, stream} beside the cores ------------------------------
  logic [3:0] sr_out [OUT_LAT];
  assign sr_d = {dw_v, dw_flags};
  if (SR_EXT) begin : g_sr_ext
    always_comb
      for (int i = 0; i < OUT_LAT; i++) sr_out[i] = sr_q[4*i +: 4];
  end else begin : g_sr
    logic [3:0] mon_sr [OUT_LAT];
    always_ff @(posedge clk) begin
      mon_sr[0] <= sr_d;
      for (int i = 1; i < OUT_LAT; i++) mon_sr[i] <= mon_sr[i-1];
      if (!rst_n) for (int i = 0; i < OUT_LAT; i++) mon_sr[i][3] <= 1'b0;
    end
    assign sr_out = mon_sr;
  end

  logic [2:0] out_flags;
  assign main_v = sr_out[MAIN_LAT-1][3];
  assign out_v = sr_out[OUT_LAT-1][3];
  assign out_flags = sr_out[OUT_LAT-1][2:0];

  // ---- sum over the data qubits of the round --------------------------------------
  logic signed [SUM_W-1:0] acc [H];
  logic signed [SUM_W-1:0] next [H];

  if (!SUM_BANKED) begin : g_acc_flat
    always_comb
      for (int c = 0; c < H; c++)
        next[c] = (out_flags[2] ? '0 : acc[c]) + SUM_W'($signed(head_out[c*ACT_W +: ACT_W]));
    always_ff @(posedge clk) begin
      if (out_v)
        for (int c = 0; c < H; c++) acc[c] <= next[c];
      if (out_v && out_flags[1])
        for (int c = 0; c < H; c++) sum_out[c*SUM_W +: SUM_W] <= next[c];
    end
  end else begin : g_acc_banked
    localparam int MB = 2;                 // channels per bank
    localparam int NB = H / MB;
    localparam int MG = 4;                 // banks per group
    localparam int NG = (NB + MG - 1) / MG;
    (* DONT_TOUCH = "TRUE" *) logic [3:0] mon_g [NG];
    (* DONT_TOUCH = "TRUE" *) logic [3:0] mon_b [NB];
    always_ff @(posedge clk) begin
      for (int g = 0; g < NG; g++) begin
        mon_g[g] <= sr_out[OUT_LAT-3];
        if (!rst_n) mon_g[g][3] <= 1'b0;
      end
      for (int b = 0; b < NB; b++) begin
        mon_b[b] <= mon_g[b / MG];
        if (!rst_n) mon_b[b][3] <= 1'b0;
      end
    end
    always_comb
      for (int c = 0; c < H; c++)
        next[c] = (mon_b[c / MB][2] ? '0 : acc[c]) + SUM_W'($signed(head_out[c*ACT_W +: ACT_W]));
    always_ff @(posedge clk)
      for (int c = 0; c < H; c++) begin
        if (mon_b[c / MB][3]) acc[c] <= next[c];
        if (mon_b[c / MB][3] && mon_b[c / MB][1]) sum_out[c*SUM_W +: SUM_W] <= next[c];
      end
  end

  always_ff @(posedge clk) begin
    stream_start_out <= out_flags[0];
    if (!rst_n) valid_out <= 1'b0;
    else valid_out <= out_v && out_flags[1];
  end

endmodule : head_core
