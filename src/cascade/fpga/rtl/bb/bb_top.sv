// bb_top.sv — the streaming BB decoder.
//
//   bb_ctrl (embedding) -> BB_DEPTH x (c2d, d2c) -> head c2d -> bb_pool -> bb_tail
//
// Stream i is the input of step i; stream PARAM_NUM_LAYERS is the head
// output. Every
// stage is a bb_half_step at one site per clock (bb_pkg describes the
// streams). The d2c half-step of block b takes stream 2b as its skip.
//
// Split over two FPGAs, each FPGA holds half-steps STEP_LO to STEP_HI-1. The
// first FPGA (STEP_LO = 0) holds the controller and sends stream STEP_HI on
// link_out. The second FPGA (STEP_HI = PARAM_NUM_LAYERS) takes that stream
// on link_in as its stream STEP_LO and holds the pool and the tail. The cut is a block
// boundary (STEP_LO even), so the skip of every d2c half-step stays on its
// FPGA. The link between the FPGAs must keep the cycle spacing of the stream.
// Unused outputs of a part are zero. The defaults build the whole decoder.

module bb_top import decoder_pkg::*, decoder_params_pkg::*, bb_pkg::*; #(
  parameter int SUM_W = 16,
  // Fewest cycles between two frame starts (at least BB_S). The FP32 tail
  // takes 12 logicals in that time.
  parameter int ROUND_CYCLES = 144,
  parameter int STEP_LO = 0,
  parameter int STEP_HI = PARAM_NUM_LAYERS
)(
  input  logic                          clk,
  input  logic                          rst_n,
  input  logic                          run,
  input  logic                          pause,
  input  logic [1:0]                    syndrome,
  output logic                          take,
  output logic                          out_valid,     // one per logical and round
  output logic                          out_first,     // the first round of a shot
  output logic [3:0]                    out_logical,
  output logic [31:0]                   out_logit,
  output logic                          out_decision,
  input  logic                          link_in_valid,
  input  logic [PIX_W-1:0]              link_in_data,
  input  logic [META_W-1:0]             link_in_meta,
  output logic                          link_out_valid,
  output logic [PIX_W-1:0]              link_out_data,
  output logic [META_W-1:0]             link_out_meta
);
  // A logical enters the tail every CPL cycles; 12 of them fill a round.
  localparam int CPL = ROUND_CYCLES / BB_LOGICALS;
  initial if (ROUND_CYCLES < BB_S) $error("bb_top: a round is shorter than a frame");
  initial if (STEP_LO % 2 != 0 || STEP_LO >= STEP_HI || STEP_HI > PARAM_NUM_LAYERS
              || (STEP_LO > 0 && STEP_HI < PARAM_NUM_LAYERS))
    $error("bb_top: a part must start at a block boundary and hold the first or the last half-step");

  logic                          pool_valid, pool_first;
  logic [$clog2(BB_LOGICALS)-1:0] pool_logical;
  logic [H*SUM_W-1:0]         pool_sum;
  logic               sv [PARAM_NUM_LAYERS+1];
  logic [PIX_W-1:0]   sd [PARAM_NUM_LAYERS+1];
  logic [META_W-1:0]  sm [PARAM_NUM_LAYERS+1];

  if (STEP_LO == 0) begin : g_ctrl
    bb_ctrl #(.MIN_FRAME(ROUND_CYCLES)) u_ctrl (
      .clk(clk), .rst_n(rst_n), .run(run), .pause(pause), .syndrome(syndrome),
      .take(take), .out_valid(sv[0]), .out_data(sd[0]), .out_meta(sm[0])
    );
  end else begin : g_link_in
    assign take = 1'b0;
    assign sv[STEP_LO] = link_in_valid;
    assign sd[STEP_LO] = link_in_data;
    assign sm[STEP_LO] = link_in_meta;
  end

  // Skip ring size: frames live between a block input frame and its read.
  function automatic int skip_slots(input int step);
    int window, live, n;
    window = 2 * BB_S + c2d_lat(step - 1) + d2c_lat(step) + 16;
    live = 2 + (window + BB_S - 1) / BB_S;
    n = 1;
    while (n < live) n = n * 2;
    return n;
  endfunction

  // Every stream between two half-steps, and every skip stream, passes a
  // stream_pipe of PIPE_DEPTH flip-flop stages (KEEP_MASK 0). At an SLR
  // boundary the floorplan puts stage 0 in the source SLR, stage 1 in the
  // source edge row, stage 2 in the destination edge row and stage 3 in the
  // destination SLR. Frames carry their own markers, so the pipe latency
  // changes nothing downstream.
  localparam int PIPE_DEPTH = 4;
  logic               pv [PARAM_NUM_LAYERS+1];
  logic [PIX_W-1:0]   pd [PARAM_NUM_LAYERS+1];
  logic [META_W-1:0]  pm [PARAM_NUM_LAYERS+1];
  for (genvar i = STEP_LO; i <= STEP_HI; i++) begin : g_pipe
    stream_pipe #(.W(PIX_W), .META_W(META_W), .DEPTH(PIPE_DEPTH), .KEEP_MASK(0)) u_pipe (
      .clk(clk), .rst_n(rst_n),
      .in_valid(sv[i]), .in_data(sd[i]), .in_meta(sm[i]),
      .out_valid(pv[i]), .out_data(pd[i]), .out_meta(pm[i]),
      .stage_valid()
    );
  end

  for (genvar i = STEP_LO; i < STEP_HI; i++) begin : g_step
    localparam bit D2C = (i % 2 == 1) && (i < 2 * BB_DEPTH);
    logic               kv;
    logic [PIX_W-1:0]   kd;
    logic [META_W-1:0]  km;
    if (D2C) begin : g_skip
      // The block input stream, piped separately to the d2c half-step.
      stream_pipe #(.W(PIX_W), .META_W(META_W), .DEPTH(PIPE_DEPTH), .KEEP_MASK(0)) u_skip (
        .clk(clk), .rst_n(rst_n),
        .in_valid(sv[i-1]), .in_data(sd[i-1]), .in_meta(sm[i-1]),
        .out_valid(kv), .out_data(kd), .out_meta(km),
        .stage_valid()
      );
    end else begin : g_noskip
      assign kv = 1'b0;
      assign kd = '0;
      assign km = '0;
    end
    bb_half_step #(.STEP(i), .D2C(D2C), .SKIP_SLOTS(D2C ? skip_slots(i) : 1)) u_hs (
      .clk(clk), .rst_n(rst_n),
      .in_valid(pv[i]), .in_data(pd[i]), .in_meta(pm[i]),
      .skip_valid(kv), .skip_data(kd),
      .out_valid(sv[i+1]), .out_data(sd[i+1]), .out_meta(sm[i+1])
    );
  end

  if (STEP_HI == PARAM_NUM_LAYERS) begin : g_head
    bb_pool #(.SUM_W(SUM_W), .STRIDE(CPL), .PERIOD(ROUND_CYCLES)) u_pool (
      .clk(clk), .rst_n(rst_n),
      .in_valid(pv[PARAM_NUM_LAYERS]), .in_data(pd[PARAM_NUM_LAYERS]), .in_meta(pm[PARAM_NUM_LAYERS]),
      .out_valid(pool_valid), .out_first(pool_first), .out_logical(pool_logical),
      .out_sum(pool_sum)
    );

    bb_tail #(.SUM_W(SUM_W), .CPL(CPL), .PERIOD(ROUND_CYCLES)) u_tail (
      .clk(clk), .rst_n(rst_n),
      .in_valid(pool_valid), .in_first(pool_first), .in_logical(4'(pool_logical)),
      .in_sum(pool_sum),
      .out_valid(out_valid), .out_first(out_first), .out_logical(out_logical),
      .out_logit(out_logit), .out_decision(out_decision)
    );
    assign link_out_valid = 1'b0;
    assign link_out_data = '0;
    assign link_out_meta = '0;
  end else begin : g_link_out
    assign {pool_valid, pool_first, pool_logical, pool_sum} = '0;
    assign {out_valid, out_first, out_logical, out_logit, out_decision} = '0;
    // Stream STEP_HI after its register pipe.
    assign link_out_valid = pv[STEP_HI];
    assign link_out_data = pd[STEP_HI];
    assign link_out_meta = pm[STEP_HI];
  end

endmodule : bb_top
