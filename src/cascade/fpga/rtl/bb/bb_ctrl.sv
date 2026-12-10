// bb_ctrl.sv — frame stream of the BB decoder, and the embedding.
//
// While `run` is high, the decoder takes one check site per clock: frames of
// BB_S sites (X checks, then Z checks, site x*m + y within a type). The first
// frame after idle is the first frame of a shot. When `run` is low at the end
// of a frame, FLUSH more frames follow with pad high; their syndromes are
// ignored. Then the stream stops. Wait for the flush before the next shot.
//
// `pause` inserts a gap between two frames of a shot: when it is high on the
// last cycle of a round, the stream waits until it falls. When `run` falls
// during a gap, the flush starts.
//
// Frames start at least MIN_FRAME cycles apart (MIN_FRAME >= BB_S): a round
// of MIN_FRAME cycles holds a frame of BB_S sites and MIN_FRAME - BB_S idle
// cycles. The FP32 tail needs this spacing. round_ctrl (u_rc, SHOT_IDLE)
// makes the frames.
//
// `take` is high on the cycles that read `syndrome`. The embedding maps each
// syndrome code (0 no detector, 1 no event, 2 event) to its INT8 vector,
// one cycle later.

module bb_ctrl import decoder_pkg::*, decoder_params_pkg::*, bb_pkg::*; #(
  parameter int FLUSH = BB_DEPTH,
  parameter int MIN_FRAME = BB_S
)(
  input  logic               clk,
  input  logic               rst_n,
  input  logic               run,
  input  logic               pause,
  input  logic [1:0]         syndrome,
  output logic               take,
  output logic               out_valid,
  output logic [PIX_W-1:0]   out_data,
  output logic [META_W-1:0]  out_meta
);
  logic v, p, first;
  round_ctrl #(.V(BB_S), .P(1), .II(1), .FLUSH_ROUNDS(FLUSH), .ROUND_CYCLES(MIN_FRAME),
               .SHOT_IDLE(1'b1)) u_rc (
    .clk(clk), .rst_n(rst_n), .run(run), .shot_start_req(1'b0), .pause(pause),
    .valid(v), .pad(), .site_type(), .shot_start(), .frame_start(), .frame_end(),
    .site_index(), .first(first), .flush(p));

  assign take = v && !p;

  // The embedding (u_emb) registers the vector and the valid; pad reads code 0.
  embedding #(.CODE_W(2), .P(1)) u_emb (
    .clk(clk), .rst_n(rst_n), .valid_in(v), .code(p ? 2'd0 : syndrome),
    .pixel_out(out_data), .valid_out(out_valid));
  always_ff @(posedge clk) out_meta <= meta(first, p, '0);

endmodule : bb_ctrl
