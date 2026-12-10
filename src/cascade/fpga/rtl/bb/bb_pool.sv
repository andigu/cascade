// bb_pool.sv — sum the head output over the support of each basis logical.
//
// The head emits one data site per valid cycle. Bit k of bb_pool_mask(s)
// says that data site s is in the support of basis logical k, and bit k of
// bb_pool_done(s) that the support of logical k ends at position s. When a
// support ends in a frame that is not pad, its sums move to `held` with the
// frame's first bit. The release engine sends the held sums one every STRIDE
// cycles in completion order (BB_POOL_FIRST, then bb_pool_next), so
// out_logical leaves in that order. `pending` counts the logicals that wait
// to leave: a queue over the fixed order, so frames with gaps need no other
// rule. `first` marks the sums of the first frame of a shot.
//
// cascade/fpga/gen/bb.py checks the release schedule at the closest frame spacing,
// BB_S cycles (T0 also checks BB_S + 1): every frame sends at the same
// offsets, and each logical leaves before its next snapshot. A longer
// PERIOD with STRIDE <= PERIOD / BB_LOGICALS only adds slack.

module bb_pool import decoder_pkg::*, decoder_params_pkg::*, bb_pkg::*; #(
  parameter int SUM_W = 16,
  parameter int STRIDE = 1,
  parameter int PERIOD = BB_S
)(
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    in_valid,
  input  logic [PIX_W-1:0]        in_data,
  input  logic [META_W-1:0]       in_meta,
  output logic                    out_valid,
  output logic                    out_first,
  output logic [$clog2(BB_LOGICALS)-1:0] out_logical,
  output logic [H*SUM_W-1:0]   out_sum
);
  localparam int K = BB_LOGICALS;
  localparam int KW = $clog2(K);

  // The accumulator controls are copied per group of GROUP_CH channels
  // (DONT_TOUCH).
  localparam int GROUP_CH = 8;
  localparam int GROUPS = (H + GROUP_CH - 1) / GROUP_CH;

  logic [SITE_W-1:0] cnt;
  logic p_v, p_first, p_pad;
  logic [K-1:0] p_done;
  (* dont_touch = "true" *) logic [K-1:0] p_mask [GROUPS];
  (* dont_touch = "true" *) logic p_start [GROUPS];
  (* dont_touch = "true" *) logic p_vg [GROUPS];
  logic [PIX_W-1:0] p_data;

  always_ff @(posedge clk) begin
    for (int g = 0; g < GROUPS; g++) begin
      p_mask[g] <= bb_pool_mask(int'(cnt));
      p_start[g] <= cnt == '0;
      if (!rst_n) p_vg[g] <= 1'b0; else p_vg[g] <= in_valid;
    end
    p_data <= in_data;
    p_done <= bb_pool_done(int'(cnt));
    p_first <= in_meta[0];
    p_pad <= in_meta[1];
    if (!rst_n) begin
      p_v <= 1'b0;
      cnt <= '0;
    end else begin
      p_v <= in_valid;
      if (in_valid) cnt <= (cnt == SITE_W'(BB_S - 1)) ? '0 : cnt + 1'b1;
    end
  end

  logic signed [SUM_W-1:0] acc [K][H];
  logic signed [SUM_W-1:0] held [K][H];
  logic held_first [K];
  logic [K-1:0] done;   // the sums of logical k are complete in acc (frame not pad)
  logic done_first;

  always_ff @(posedge clk) begin
    for (int k = 0; k < K; k++)
      for (int c = 0; c < H; c++)
        if (p_vg[c / GROUP_CH])
          acc[k][c] <= (p_start[c / GROUP_CH] ? SUM_W'(0) : acc[k][c])
                     + (p_mask[c / GROUP_CH][k] ? SUM_W'($signed(p_data[c*ACT_W +: ACT_W])) : SUM_W'(0));
    done_first <= p_first;
    if (!rst_n) done <= '0; else done <= p_v && !p_pad ? p_done : '0;
  end

  initial if (PERIOD < BB_S || BB_LOGICALS * STRIDE > PERIOD)
    $error("bb_pool: the release schedule needs PERIOD >= BB_S and STRIDE <= PERIOD / BB_LOGICALS");

  // Hold the sums of each completed logical and send one every STRIDE
  // cycles, in completion order.
  localparam int SW = STRIDE <= 1 ? 1 : $clog2(STRIDE);
  logic [KW:0] pending;
  logic [KW-1:0] head;   // the next logical to send
  logic [SW-1:0] sub;    // cycles until the next send may go
  logic send;
  assign send = pending != 0 && sub == '0;
  always_ff @(posedge clk) begin
    for (int k = 0; k < K; k++)
      if (done[k]) begin
        held[k] <= acc[k];
        held_first[k] <= done_first;
      end
    if (!rst_n) begin
      pending <= '0;
      head <= KW'(BB_POOL_FIRST);
      sub <= '0;
    end else begin
      pending <= pending + (KW+1)'($countones(done)) - (KW+1)'(send);
      if (send) head <= bb_pool_next(int'(head));
      if (send) sub <= SW'(STRIDE - 1);
      else if (sub != '0) sub <= sub - 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    for (int c = 0; c < H; c++) out_sum[c*SUM_W +: SUM_W] <= held[head][c];
    out_logical <= head;
    out_first <= held_first[head];
    if (!rst_n) out_valid <= 1'b0; else out_valid <= send;
  end

endmodule : bb_pool
