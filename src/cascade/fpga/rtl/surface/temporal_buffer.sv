// temporal_buffer.sv — the previous two rounds (t-1, t-2) of a layer's input
// in block RAM. The 27-tap window takes its three temporal slices from the
// live pixel and these two. The first two rounds of a shot read zeros.
module temporal_buffer import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int V = V_SITES,
  parameter int VALID_LANES = 8,
  // Bits per word: one pixel, or P pixels with P sites per clock (then V is
  // the words per round, V_SITES / P).
  parameter int DW = PIX_W,
  // One BRAM bank per 64 bits of the word (NB below).
  parameter int BANKS = (DW + 63) / 64,
  // 1: each bank keeps its own copy of the round history, loaded from that
  // bank's markers (stream_start_bank, stream_start_early_bank,
  // frame_start_early_bank) and valid, and drives the temporal valids of
  // its lanes. 0: one shared copy from the shared markers.
  parameter bit BANK_HIST = 1'b0
)(
  input  logic               clk,
  input  logic               rst_n,
  input  logic               valid_in,
  // Copies of valid_in, one per bank, for the bank's address counter and
  // write enables.
  input  logic [BANKS-1:0]   valid_in_bank,
  // A second copy per bank, equal to valid_in_bank, for that bank's address
  // counter alone.
  input  logic [BANKS-1:0]   valid_addr_bank,
  // Copies of frame_start and frame_start_early, one per bank, for the
  // address counter of that bank.
  input  logic [BANKS-1:0]   frame_start_bank,
  input  logic [BANKS-1:0]   frame_start_early_bank,
  input  logic               frame_start,    // aligned first-site marker
  input  logic               frame_start_early, // same marker one cycle early
  input  logic stream_start,
  input  logic stream_start_early,
  // Copies of stream_start and stream_start_early, one per bank (BANK_HIST).
  input  logic [BANKS-1:0]   stream_start_bank,
  input  logic [BANKS-1:0]   stream_start_early_bank,
  input  logic [DW-1:0]      pixel_in,       // live slice (t)
  output wire [DW-1:0]       slice_tm1,      // same site, previous round
  output wire [DW-1:0]       slice_tm2,      // same site, two rounds ago
  output wire [VALID_LANES-1:0] slice_tm1_valid,
  output wire [VALID_LANES-1:0] slice_tm2_valid,
  output logic               valid_out
);

  localparam int AW = clog2c(V); 

  // The two rounds live in NB banks of BW bits, one BRAM36 each. Every bank
  // has its own copies of the address, write-enable, and write-data
  // registers.
  localparam int BW = 64;
  localparam int NB = (DW + BW - 1) / BW;
  if (BANKS != NB) begin : g_bank_check
    $error("temporal_buffer BANKS=%0d differs from NB=%0d", BANKS, NB);
  end

  // Current-site address. frame_start_early rebases it one cycle before the
  // first site. Each bank
  // keeps its own copy of the counter.
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [AW-1:0] addr_q [NB];

  // The memories are not cleared between shots. history_rounds counts the
  // rounds of the current shot written so far, and the registered read
  // output masks older rounds, so the first two rounds read zeros.
  logic [1:0] history_rounds;
  logic seen_round;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [VALID_LANES-1:0] tm1_valid_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [VALID_LANES-1:0] tm2_valid_q;

  assign slice_tm1_valid = tm1_valid_q;
  assign slice_tm2_valid = tm2_valid_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      history_rounds <= '0;
      seen_round <= 1'b0;
    end else if (stream_start_early) begin
      history_rounds <= '0;
      seen_round <= 1'b1;
    end else if (frame_start_early) begin
      if (!seen_round) begin
        history_rounds <= '0;
        seen_round <= 1'b1;
      end else if (history_rounds != 2) begin
        history_rounds <= history_rounds + 1'b1;
      end
    end
  end

  // tm1_ok[l] and tm2_ok[l] gate lane l's temporal valids. With BANK_HIST,
  // hist_q[b] and seen_q[b] are bank b's copies of history_rounds and
  // seen_round, and lane l reads bank l * NB / VALID_LANES.
  logic [VALID_LANES-1:0] tm1_ok, tm2_ok;
  if (!BANK_HIST) begin : g_hist_shared
    assign tm1_ok = {VALID_LANES{valid_in && !stream_start && (history_rounds >= 1)}};
    assign tm2_ok = {VALID_LANES{valid_in && !stream_start && (history_rounds >= 2)}};
  end else begin : g_hist_bank
    (* DONT_TOUCH = "TRUE" *) logic [1:0] hist_q [NB];
    (* DONT_TOUCH = "TRUE" *) logic [NB-1:0] seen_q;
    always_ff @(posedge clk)
      for (int b = 0; b < NB; b++) begin
        if (!rst_n) begin
          hist_q[b] <= '0;
          seen_q[b] <= 1'b0;
        end else if (stream_start_early_bank[b]) begin
          hist_q[b] <= '0;
          seen_q[b] <= 1'b1;
        end else if (frame_start_early_bank[b]) begin
          if (!seen_q[b]) begin
            hist_q[b] <= '0;
            seen_q[b] <= 1'b1;
          end else if (hist_q[b] != 2) begin
            hist_q[b] <= hist_q[b] + 1'b1;
          end
        end
      end
    for (genvar l = 0; l < VALID_LANES; l++) begin : g_lane
      localparam int B = l * NB / VALID_LANES;
      assign tm1_ok[l] = valid_in_bank[B] && !stream_start_bank[B] && (hist_q[B] >= 1);
      assign tm2_ok[l] = valid_in_bank[B] && !stream_start_bank[B] && (hist_q[B] >= 2);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      tm1_valid_q <= '0;
      tm2_valid_q <= '0;
    end else begin
      tm1_valid_q <= tm1_ok;
      tm2_valid_q <= tm2_ok;
    end
  end

  for (genvar b = 0; b < NB; b++) begin : g_bank
    localparam int LO = b * BW;
    localparam int W = (DW - LO < BW) ? DW - LO : BW;

    // The rounds t-1 (u_mem1) and t-2 (u_mem2) are ram_1r1w memories (one read
    // port, one write port, registered read, read-before-write).

    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [AW-1:0] tm1_addr_pipe;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] tm2_wdata;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [AW-1:0] tm2_waddr;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [1:0] tm_pipe_valid;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [AW-1:0] addr_w_q;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [W-1:0] pixel_in_w_q;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic valid_w_q;
    logic [W-1:0] rd1, rd2;

    always_ff @(posedge clk)
      if (!rst_n) addr_q[b] <= '0;
      else if (frame_start_early_bank[b]) addr_q[b] <= '0;
      else if (valid_addr_bank[b]) begin
        if (frame_start_bank[b]) addr_q[b] <= (V > 1) ? AW'(1) : '0;
        else addr_q[b] <= (addr_q[b] == AW'(V-1)) ? '0 : addr_q[b] + 1'b1;
      end

    always_ff @(posedge clk) begin
      addr_w_q <= addr_q[b];
      pixel_in_w_q <= pixel_in[LO +: W];
      if (!rst_n) begin
        valid_w_q <= 1'b0;
        tm_pipe_valid <= 2'b0;
      end else begin
        valid_w_q <= valid_in_bank[b];
        tm_pipe_valid <= {tm_pipe_valid[0], valid_in_bank[b]};
      end
    end

    ram_1r1w #(.DEPTH(V), .WIDTH(W)) u_mem1 (
      .clk(clk),
      .raddr(addr_q[b]), .rdata(rd1),
      .we(valid_w_q), .waddr(addr_w_q), .wdata(pixel_in_w_q));
    ram_1r1w #(.DEPTH(V), .WIDTH(W)) u_mem2 (
      .clk(clk),
      .raddr(addr_q[b]), .rdata(rd2),
      .we(rst_n && tm_pipe_valid[1]), .waddr(tm2_waddr), .wdata(tm2_wdata));

    // The reads have no enable: the address only moves on valid_in, and
    // every consumer samples the read data one cycle after valid_in.
    always_ff @(posedge clk) begin
      if (rst_n && valid_in_bank[b]) tm1_addr_pipe <= addr_q[b];

      // stage 2: register the mem1 read and its address
      if (rst_n && tm_pipe_valid[0]) begin
        tm2_wdata <= rd1;
        tm2_waddr <= tm1_addr_pipe;
      end
    end
    assign slice_tm1[LO +: W] = rd1;
    assign slice_tm2[LO +: W] = rd2;
  end

  always_ff @(posedge clk)
    if (!rst_n) valid_out <= 1'b0; else valid_out <= valid_in;

endmodule: temporal_buffer
