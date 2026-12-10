// round_ctrl.sv — the valid / frame thread of the surface, color and BB
// decoders.
//
// A round has V sites. P sites go per valid cycle (a site group), and a group
// goes every II cycles: while streaming, a round takes ROUND_CYCLES cycles,
// and its V / P groups go on cycles 0, II, ..., II (V / P - 1) of the round.
// No backpressure. A shot boundary is an explicit request: pulse
// shot_start_req while run is low, then assert run. The request is held
// until shot_start acknowledges the first accepted site of the shot.
//
// The time taps are centered, so each layer needs one round after the last
// syndrome round. When run falls after the last site of a round, the thread
// streams FLUSH_ROUNDS more rounds with `pad` high. Their inputs are ignored.
// Wait for the flush to finish before the next shot_start_req. A new shot may
// start right after the last flush site: the round counter restarts with it.
//
// SHOT_IDLE = 1 (BB) changes the shot protocol. The first round after idle
// starts a shot; there is no request. While a shot streams, run counts only
// at the last site of a round and on the last cycle of a round: run low then
// starts the flush, and a rise of run in between has no effect. A new shot
// may start right after the last flush site.
//
// SHOT_IDLE = 1 also holds the next round of a shot while pause is
// high on the last cycle of a round: the stream stops (hold) until pause
// falls or run falls (then the flush starts). Flush rounds do not wait.
// Rounds then start ROUND_CYCLES apart, or later after a pause.
//
// first is high on every cycle of the first round of a shot. flush is high
// from the decision to flush to the end of the flush, also between rounds.
//
// SITE_TYPE = 1 gives the checkerboard type of a group's first site on a grid
// of GRIDW columns: x[0] ^ y[0] at P = 1; at P = 2 the first site has an even
// column, so its type is y[0], and the type alternates along the row.
// SITE_TYPE = 0 holds site_type at 0.

module round_ctrl import decoder_pkg::*; #(
  parameter int V            = 16,         // sites per round
  parameter int P            = 1,          // sites per valid cycle
  parameter int II           = 1,          // cycles per site group
  parameter int FLUSH_ROUNDS = 0,
  parameter int ROUND_CYCLES = II * V / P,
  parameter bit SITE_TYPE    = 1'b0,       // checkerboard site type
  parameter int GRIDW        = 1,          // grid columns (SITE_TYPE)
  parameter bit SHOT_IDLE    = 1'b0        // shot protocol and pause input of BB (header)
)(
  input  logic       clk,
  input  logic       rst_n,
  input  logic       run,             // hold high to stream rounds
  input  logic       shot_start_req,  // pulse while idle, before asserting run
  input  logic       pause,           // SHOT_IDLE: hold the next round
  output logic       valid,
  output logic       pad,             // this site belongs to a flush round
  output logic       site_type,       // checkerboard type (SITE_TYPE)
  output logic       shot_start,      // first accepted site after a request
  output logic       frame_start,     // first valid site of a round
  output logic       frame_end,       // last  valid site of a round
  output logic [clog2c(V)-1:0] site_index,
  output logic       first,           // the first round of a shot (SHOT_IDLE)
  output logic       flush            // the flush is on (SHOT_IDLE)
);
  localparam int VS = V / P;                    // site groups per round
  localparam int SC = II * VS;                  // cycles of the groups
  localparam int AW = clog2c(VS);
  localparam int FW = clog2c(FLUSH_ROUNDS + 1);
  localparam int CW = clog2c(ROUND_CYCLES);
  localparam int PW = clog2c(II);

  initial if (ROUND_CYCLES < SC) $error("round_ctrl: ROUND_CYCLES must be at least II * V / P");

  logic [AW-1:0] s;
  logic [CW-1:0] rc;                            // cycle of the round
  logic [PW-1:0] ph;                            // cycle of the site group
  logic v, p, shot_pending, go;
  logic hold, hold_q;                           // SHOT_IDLE: the next round waits
  assign hold = SHOT_IDLE && hold_q;
  logic [FW-1:0] flush_left;
  // A round without idle cycles (ROUND_CYCLES = II V / P) skips the
  // comparison rc < II V / P.
  assign go = v && !hold && ph == '0 && (ROUND_CYCLES == SC || rc < CW'(SC));

  // SHOT_IDLE: the last site and the last cycle of a round (or a cycle of
  // the hold after it), and whether the next round may start.
  logic last, bnd, resume;
  assign last = go && s == AW'(VS-1);
  assign bnd = v && (hold || rc == CW'(ROUND_CYCLES - 1));
  assign resume = p || !run || !(SHOT_IDLE && pause);

  // The cycle of the site group: II > 1 counts 0 to II - 1 (restarting with
  // each round); at II = 1 every cycle is cycle 0, and there is no register.
  // SHOT_IDLE: idle resets it, and it waits with the round counter.
  if (II > 1) begin : g_ph
    always_ff @(posedge clk)
      if (!rst_n) ph <= '0;
      else if (SHOT_IDLE) begin
        if (!v) ph <= '0;
        else if (!bnd) ph <= (ph == PW'(II - 1)) ? '0 : ph + 1'b1;
        else if (resume) ph <= '0;
      end
      else if (!run && !v) ph <= '0;
      else if (v) ph <= (ph == PW'(II - 1) || rc == CW'(ROUND_CYCLES - 1)) ? '0 : ph + 1'b1;
  end else begin : g_ph1
    assign ph = '0;
  end

  always_ff @(posedge clk)
    if (!rst_n) begin
      v <= 1'b0;
      p <= 1'b0;
      flush_left <= '0;
      s <= '0;
      rc <= '0;
      shot_pending <= 1'b0;
      hold_q <= 1'b0;
    end else if (SHOT_IDLE) begin
      if (!v) begin
        s <= '0;
        rc <= '0;
        if (run) begin
          v <= 1'b1;
          p <= 1'b0;
        end
      end else begin
        if (last && p) begin                      // end of a flush round
          if (flush_left == FW'(1)) begin
            v <= 1'b0;
            p <= 1'b0;
          end
          flush_left <= flush_left - 1'b1;
        end else if ((last || bnd) && !p && !run) begin // run is low: flush
          v <= (FLUSH_ROUNDS != 0);
          p <= (FLUSH_ROUNDS != 0);
          flush_left <= FW'(FLUSH_ROUNDS);
        end
        if (go) s <= (s == AW'(VS-1)) ? '0 : s + 1'b1;
        // The round counter waits on the last cycle of a round until resume.
        if (!bnd) rc <= rc + 1'b1;
        else if (resume) rc <= '0;
        hold_q <= bnd && !resume;
      end

      if (!v)
        shot_pending <= 1'b1;
      else if (go && !p && (s == '0))
        shot_pending <= 1'b0;
    end else begin
      if (run) begin
        v <= 1'b1;
        p <= 1'b0;
        flush_left <= FW'(FLUSH_ROUNDS);
      end else if (v && !p) begin                 // run fell after a round
        v <= (FLUSH_ROUNDS != 0);
        p <= (FLUSH_ROUNDS != 0);
      end else if (go && p && s == AW'(VS-1)) begin // end of a flush round
        if (flush_left == FW'(1)) begin
          v <= 1'b0;
          p <= 1'b0;
        end
        flush_left <= flush_left - 1'b1;
      end

      if (!run && !v) begin
        s <= '0;
        rc <= '0;
      end else if (v) begin
        rc <= (rc == CW'(ROUND_CYCLES - 1)) ? '0 : rc + 1'b1;
        if (go) s <= (s == AW'(VS-1)) ? '0 : s + 1'b1;
      end

      if (!run && shot_start_req)
        shot_pending <= 1'b1;
      else if (go && !p && (s == '0) && shot_pending)
        shot_pending <= 1'b0;
    end

  assign valid = go;
  assign pad = go && p;
  assign site_index = s;
  assign frame_start = go && (s == '0);
  assign frame_end = go && (s == VS-1);
  assign shot_start = frame_start && shot_pending && !p;
  assign flush = p;

  if (SHOT_IDLE) begin : g_first
    logic first_q;                              // first, after the first site
    always_ff @(posedge clk)
      if (!rst_n) first_q <= 1'b0;
      else first_q <= first && !frame_end;
    assign first = shot_start || first_q;
  end else begin : g_no_first
    assign first = 1'b0;
  end

  if (SITE_TYPE) begin : g_type
    localparam int GS = GRIDW / P;              // site groups per grid row
    logic [AW-1:0] xc, yc;
    assign xc = s % GS;
    assign yc = s / GS;
    assign site_type = (P == 1 ? xc[0] : 1'b0) ^ yc[0];
  end else begin : g_no_type
    assign site_type = 1'b0;
  end

endmodule : round_ctrl
