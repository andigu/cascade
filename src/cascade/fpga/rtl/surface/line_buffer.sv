// line_buffer.sv — centered 3x3 spatial stencil for one temporal slice.
//
// Raster input is one packed INT8 pixel per valid cycle. A center pixel is
// emitted after GRIDW+1 later raster positions have arrived, which supplies its
// right and lower neighbours. Coordinates carried with that center explicitly
// zero all taps outside the frame. After the last pixel, GRIDW+1 internal zero
// advances drain the bottom/right edge, so a finite frame still produces one
// output per input without requiring dummy samples from the caller.
//
// The ports are registered on entry, so the stencil runs one cycle behind
// them, and every shift enable comes from a register: the enable of cycle t
// is computed in cycle t-1 from valid_in and the next flush count.
//
// With P sites per clock (P = 2), each raster position holds the P sites
// (r, Pc) .. (r, Pc+P-1) of one word, and a row has GRIDW/P positions. The
// buffer shifts words, so the lookahead is GRIDW/P + 1 positions. Site p of
// the center word takes its 3x3 taps from the 3x3 words around it: column
// offset p + kw - 1 in sites selects the left, center, or right word and the
// site within it. window3x3 holds the P windows, site p at
// [p*9*PIX_W +: 9*PIX_W]. The site type and valid refer to the whole word.
module line_buffer import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int GRIDW = GRID_W,
  parameter int VALID_LANES = 8,
  parameter int P = 1,                         // sites per raster position
  parameter int ST_GROUPS = 1,                 // site-type copies per site
  // 1: copy g of site p is one cycle early and holds site p's own type (see
  // g_st_pre).
  parameter bit ST_PRE = 1'b0,
  // 1 (decoder_top EXTRA_COPIES): adv_next is one LUT of registers (see
  // next_last_q).
  parameter bit EXTRA_COPIES = 1'b0
)(
  input  logic               clk,
  input  logic               rst_n,
  input  logic [VALID_LANES-1:0] valid_in,
  input  logic [VALID_LANES-1:0] frame_start,
  input  site_type_e site_type_in,
  input  logic [P*PIX_W-1:0] pixel_in,
  output wire [P*9*PIX_W-1:0] window3x3,
  output site_type_e site_type_out,
  // Site type of each site's word slot, ST_GROUPS registers per site. Copy g of
  // site p is at index p*ST_GROUPS + g. Each copy feeds one group of
  // depthwise channels of its site.
  output logic [P*ST_GROUPS*$bits(site_type_e)-1:0] site_type_out_p,
  output wire [VALID_LANES-1:0] valid_out
);
  localparam int GWP = GRIDW / P;              // raster positions per row
  localparam int WW = P * PIX_W;               // bits per raster position
  localparam int LOOKAHEAD = GWP + 1;
  localparam int HIST_DEPTH = 2*GWP + 2;
  localparam int XYW = clog2c(GRIDW);
  localparam int FLUSH_W = clog2c(LOOKAHEAD + 1);
  // st_copy[0] is unused: site 0 reads site_type_out. Copy 0 of site p is
  // site_type_out or st_copy[p]; copy g > 0 is st_grp[p][g-1].
  localparam int NXG = (ST_GROUPS > 1) ? ST_GROUPS - 1 : 1;
  (* DONT_TOUCH = "TRUE" *) site_type_e st_copy [P];
  (* DONT_TOUCH = "TRUE" *) site_type_e st_grp [P][NXG];
  localparam int STW_P = $bits(site_type_e);
  logic [P*ST_GROUPS*STW_P-1:0] st_lane_p;   // ST_PRE copies (g_st_pre)
  for (genvar sp = 0; sp < P; sp++) begin : g_st_out
    for (genvar g = 0; g < ST_GROUPS; g++) begin : g_grp
      localparam int O = (sp*ST_GROUPS + g)*STW_P;
      if (ST_PRE) begin : g_lane_copy
        assign site_type_out_p[O +: STW_P] = st_lane_p[O +: STW_P];
      end else if (g > 0) begin : g_extra
        assign site_type_out_p[O +: STW_P] = st_grp[sp][g-1];
      end else if (sp == 0) begin : g_first
        assign site_type_out_p[O +: STW_P] = site_type_out;
      end else begin : g_copy
        assign site_type_out_p[O +: STW_P] = st_copy[sp];
      end
    end
  end
  localparam int LANE_W = PIX_W / VALID_LANES;

  // history[0] is the immediately preceding raster pixel. Together with the
  // current input, 2*GRIDW+2 entries cover every tap around the delayed center.
  
  wire [WW-1:0] history [0:HIST_DEPTH-1];
  wire [P*LANE_W-1:0] history_lane [0:VALID_LANES-1][0:HIST_DEPTH-1];
  site_type_e site_pipe [0:LOOKAHEAD-1];
  logic valid_pipe [0:LOOKAHEAD-1];

  // Input registers. The stencil below runs on these, one cycle after the
  // ports. Each lane keeps its own valid and frame-start copy.
  (* DONT_TOUCH = "TRUE" *) logic [VALID_LANES-1:0] valid_r;
  (* DONT_TOUCH = "TRUE" *) logic [VALID_LANES-1:0] frame_start_r;
  logic [WW-1:0] pixel_r;
  site_type_e site_type_r;

  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *)
  logic [FLUSH_W-1:0] flush_remaining_lane [0:VALID_LANES-1];
  logic [FLUSH_W-1:0] flush_next_lane [0:VALID_LANES-1];

  // advance_lane[lane] is valid_r[lane] || flush_remaining_lane[lane] != 0,
  // registered one cycle early. It drives the window mask and valid_out of
  // its lane. adv_shared_q is the same value of lane 0 for the shared site
  // and valid pipes.
  (* DONT_TOUCH = "TRUE" *) logic [VALID_LANES-1:0] advance_lane;
  (* DONT_TOUCH = "TRUE" *) logic adv_shared_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [VALID_LANES-1:0] valid_out_q;
  logic [WW-1:0] advance_pixel;
  wire [WW-1:0] raw [0:8];
  integer i;

  initial begin
    if (ST_PRE && EXTRA_COPIES && LOOKAHEAD < 3) $error("line_buffer: ST_PRE needs LOOKAHEAD >= 3");
    if (GRIDW < 2) $error("line_buffer requires GRIDW >= 2");
    if (GRIDW % P != 0 || GWP < 2) $error("line_buffer requires P to divide GRIDW, with GRIDW/P >= 2");
    if (VALID_LANES < 1 || (PIX_W % VALID_LANES) != 0)
      $error("line_buffer VALID_LANES must divide PIX_W");
    for (i = 0; i < LOOKAHEAD; i++) begin
      site_pipe[i] = SITE_X;
      valid_pipe[i] = 1'b0;
    end
    site_type_out = SITE_X;
    for (int sp = 0; sp < P; sp++) st_copy[sp] = SITE_X;
    for (int sp = 0; sp < P; sp++)
      for (int g = 0; g < NXG; g++) st_grp[sp][g] = SITE_X;
    site_type_r = SITE_X;
    valid_r = '0;
    frame_start_r = '0;
    pixel_r = '0;
    advance_lane = '0;
    adv_shared_q = 1'b0;
  end

  assign valid_out = valid_out_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_r <= '0;
      frame_start_r <= '0;
    end else begin
      valid_r <= valid_in;
      frame_start_r <= frame_start;
    end
    pixel_r <= pixel_in;
    site_type_r <= site_type_in;
  end

  // Border masks of a center word at (x, y): bit p*9 + kh*3+kw says that tap
  // kh*3+kw of site p is inside the frame. Only the first site of a word has
  // a left edge, and only the last a right edge.
  function automatic logic [P*9-1:0] border_mask(input logic [XYW-1:0] x, input logic [XYW-1:0] y);
    logic [P*9-1:0] m;
    logic l, r;
    for (int p = 0; p < P; p++) begin
      l = (p != 0) || (x != '0);
      r = (p != P-1) || (x < XYW'(GWP-1));
      m[p*9 + 0] = (y != '0) && l;
      m[p*9 + 1] = (y != '0);
      m[p*9 + 2] = (y != '0) && r;
      m[p*9 + 3] = l;
      m[p*9 + 4] = 1'b1;
      m[p*9 + 5] = r;
      m[p*9 + 6] = (y < XYW'(GRIDW-1)) && l;
      m[p*9 + 7] = (y < XYW'(GRIDW-1));
      m[p*9 + 8] = (y < XYW'(GRIDW-1)) && r;
    end
    return m;
  endfunction

  // Word (kw = 0, 1, 2: left, center, right) and site of tap column kw of
  // site p: column offset p + kw - 1 in sites from the center word's start.
  function automatic int tap_word(input int p, input int kw);
    return (p + kw - 1 < 0) ? 0 : (p + kw - 1 >= P) ? 2 : 1;
  endfunction
  function automatic int tap_site(input int p, input int kw);
    return (p + kw - 1 + P) % P;
  endfunction

  // Tap order is kh*3+kw, top-left through bottom-right. Before accepting the
  // current raster pixel n, history[k] contains n-k-1.

  assign raw[0] = history[2*GWP+1];
  assign raw[1] = history[2*GWP];
  assign raw[2] = history[2*GWP-1];
  assign raw[3] = history[GWP+1];
  assign raw[4] = history[GWP];
  assign raw[5] = history[GWP-1];
  assign raw[6] = history[1];
  assign raw[7] = history[0];
  assign raw[8] = advance_pixel;

  genvar lane;
  for (lane = 0; lane < VALID_LANES; lane++) begin : g_history_lane
    localparam int LO = lane*LANE_W;

    // Enable copies. Each copy drives one group of loads, straight from its
    // register: PIPE_BANKS groups of center-pipe stages per coordinate, and
    // one copy per HIST_GROUP bits of the history (about 10 cells per bit).
    localparam int PIPE_BANKS = 2;
    localparam int HIST_GROUP = 8;
    localparam int HIST_BANKS = (P*LANE_W + HIST_GROUP - 1) / HIST_GROUP;
    (* DONT_TOUCH = "TRUE" *) logic [PIPE_BANKS-1:0] adv_x_q, adv_y_q;
    (* DONT_TOUCH = "TRUE" *) logic [HIST_BANKS-1:0] adv_h_q;
    logic adv_next;

    // Each lane counts the raster coordinates of its own input.
    (* DONT_TOUCH = "TRUE" *) logic [XYW-1:0] next_x, next_y;
    // EXTRA_COPIES: next_last_q holds whether (next_x, next_y) is the last
    // word of a frame, and flush_ge2_q whether flush_remaining_lane[lane] >=
    // 2. With them adv_next is one LUT of registers. Without EXTRA_COPIES
    // adv_next compares the coordinates after the frame-start select, and
    // next_last_q and flush_ge2_q are unused.
    (* DONT_TOUCH = EXTRA_COPIES ? "TRUE" : "FALSE" *) logic next_last_q, flush_ge2_q;
    logic [XYW-1:0] nx_next, ny_next;
    logic flush_start;
    logic [XYW-1:0] input_x, input_y;
    assign input_x = frame_start_r[lane] ? '0 : next_x;
    assign input_y = frame_start_r[lane] ? '0 : next_y;

    // One mask register per tap and lane: the mask of the next cycle's
    // center, registered one cycle early.
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [P*9-1:0] tap_valid;
    // Each lane carries its own copy of the center coordinates, shifted by
    // its own advance.
    (* DONT_TOUCH = "TRUE" *) logic [XYW-1:0] x_pipe [0:LOOKAHEAD-1];
    (* DONT_TOUCH = "TRUE" *) logic [XYW-1:0] y_pipe [0:LOOKAHEAD-1];
    logic [P*9*LANE_W-1:0] window_lane_next;
    // The border mask selects zero in the datapath (EXTRACT_RESET "NO").
    (* EXTRACT_RESET = "NO" *) logic [P*9*LANE_W-1:0] window_lane_q;

    initial begin
      window_lane_q = '0;
      flush_remaining_lane[lane] = '0;
      tap_valid = border_mask('0, '0);
      adv_x_q = '0;
      adv_y_q = '0;
      adv_h_q = '0;
      next_x = '0;
      next_y = '0;
      if (EXTRA_COPIES) begin
        next_last_q = 1'b0;
        flush_ge2_q = 1'b0;
      end
      for (int k = 0; k < LOOKAHEAD; k++) begin
        x_pipe[k] = '0;
        y_pipe[k] = '0;
      end
    end

    // Stage k of the center pipes uses enable copy k*PIPE_BANKS/LOOKAHEAD.
    for (genvar k = 0; k < LOOKAHEAD; k++) begin : g_center_stage
      localparam int BANK = k*PIPE_BANKS/LOOKAHEAD;
      if (k == 0) begin : g_first
        always_ff @(posedge clk) begin
          if (adv_x_q[BANK]) x_pipe[0] <= input_x;
          if (adv_y_q[BANK]) y_pipe[0] <= input_y;
        end
      end else begin : g_next
        always_ff @(posedge clk) begin
          if (adv_x_q[BANK]) x_pipe[k] <= x_pipe[k-1];
          if (adv_y_q[BANK]) y_pipe[k] <= y_pipe[k-1];
        end
      end
    end

    // The center pipes shift when advance_lane is high.
    always_ff @(posedge clk)
      tap_valid <= advance_lane[lane]
                     ? border_mask(x_pipe[LOOKAHEAD-2], y_pipe[LOOKAHEAD-2])
                     : border_mask(x_pipe[LOOKAHEAD-1], y_pipe[LOOKAHEAD-1]);

    // valid_pipe_lane is this lane's own copy of the whole valid pipe. It
    // loads valid_r[lane] and shifts with advance_lane[lane]; every lane holds
    // the same values as the shared valid_pipe.
    logic [LOOKAHEAD-1:0] valid_pipe_lane;
    always_ff @(posedge clk) begin
      if (!rst_n) begin
        valid_pipe_lane <= '0;
        valid_out_q[lane] <= 1'b0;
      end else begin
        if (advance_lane[lane]) valid_pipe_lane <= {valid_pipe_lane[LOOKAHEAD-2:0], valid_r[lane]};
        valid_out_q[lane] <= advance_lane[lane] && valid_pipe_lane[LOOKAHEAD-1];
      end
    end

    if (P == 1) begin : g_one_site
      always_comb begin
        window_lane_next = '0;
        if (tap_valid[0]) window_lane_next[0*LANE_W +: LANE_W] = raw[0][LO +: LANE_W];
        if (tap_valid[1]) window_lane_next[1*LANE_W +: LANE_W] = raw[1][LO +: LANE_W];
        if (tap_valid[2]) window_lane_next[2*LANE_W +: LANE_W] = raw[2][LO +: LANE_W];
        if (tap_valid[3]) window_lane_next[3*LANE_W +: LANE_W] = raw[3][LO +: LANE_W];
        window_lane_next[4*LANE_W +: LANE_W] = raw[4][LO +: LANE_W];
        if (tap_valid[5]) window_lane_next[5*LANE_W +: LANE_W] = raw[5][LO +: LANE_W];
        if (tap_valid[6]) window_lane_next[6*LANE_W +: LANE_W] = raw[6][LO +: LANE_W];
        if (tap_valid[7]) window_lane_next[7*LANE_W +: LANE_W] = raw[7][LO +: LANE_W];
        if (tap_valid[8]) window_lane_next[8*LANE_W +: LANE_W] = raw[8][LO +: LANE_W];
      end
    end else begin : g_multi_site
      always_comb begin
        window_lane_next = '0;
        for (int p = 0; p < P; p++)
          for (int kh = 0; kh < 3; kh++)
            for (int kw = 0; kw < 3; kw++)
              if (tap_valid[p*9 + kh*3 + kw])
                window_lane_next[(p*9 + kh*3 + kw)*LANE_W +: LANE_W] =
                  raw[kh*3 + tap_word(p, kw)][tap_site(p, kw)*PIX_W + LO +: LANE_W];
      end
    end

    always_ff @(posedge clk)
      window_lane_q <= window_lane_next;

    for (genvar tap = 0; tap < P*9; tap++) begin : g_window_tap
      assign window3x3[tap*PIX_W + LO +: LANE_W] =
        window_lane_q[tap*LANE_W +: LANE_W];
    end

    // This lane's bits of every site of a word, site-major.
    logic [P*LANE_W-1:0] advance_lane_pixel;
    for (genvar e = 0; e < P; e++) begin : g_site
      for (genvar history_index = 0; history_index < HIST_DEPTH; history_index++) begin : g_history_word
        assign history[history_index][e*PIX_W + LO +: LANE_W] =
          history_lane[lane][history_index][e*LANE_W +: LANE_W];
      end
      assign advance_pixel[e*PIX_W + LO +: LANE_W] = valid_r[lane] ?
                                                 pixel_r[e*PIX_W + LO +: LANE_W] : '0;
      assign advance_lane_pixel[e*LANE_W +: LANE_W] = advance_pixel[e*PIX_W + LO +: LANE_W];
    end

    // The history of this lane, in groups of HIST_GROUP bits. Each group
    // shifts on its own enable copy.
    for (genvar hb = 0; hb < HIST_BANKS; hb++) begin : g_hist_bank
      localparam int GLO = hb*HIST_GROUP;
      localparam int GBITS = (P*LANE_W - GLO < HIST_GROUP) ? (P*LANE_W - GLO) : HIST_GROUP;
      logic [GBITS-1:0] hist [0:HIST_DEPTH-1];

      initial
        for (int k = 0; k < HIST_DEPTH; k++) hist[k] = '0;

      always_ff @(posedge clk)
        if (adv_h_q[hb]) begin
          for (int k = HIST_DEPTH-1; k > 0; k--)
            hist[k] <= hist[k-1];
          hist[0] <= advance_lane_pixel[GLO +: GBITS];
        end

      for (genvar k = 0; k < HIST_DEPTH; k++) begin : g_hist_word
        assign history_lane[lane][k][GLO +: GBITS] = hist[k];
      end
    end

    // Each lane keeps its own flush counter.
    // EXTRA_COPIES: the last word of a frame arrives at input_x = GWP-1,
    // input_y = GRIDW-1. A frame start puts the input at (0, 0), which is
    // not the last word (GWP >= 2), so the test reduces to !frame_start_r &&
    // next_last_q.
    assign flush_start = valid_r[lane] && !frame_start_r[lane] && next_last_q;
    always_comb begin
      flush_next_lane[lane] = flush_remaining_lane[lane];
      if (EXTRA_COPIES) begin
        if (flush_start)
          flush_next_lane[lane] = FLUSH_W'(LOOKAHEAD);
        else if (flush_remaining_lane[lane] != '0)
          flush_next_lane[lane] = flush_remaining_lane[lane] - 1'b1;
      end else begin
        if (valid_r[lane] && (input_x == XYW'(GWP-1)) && (input_y == XYW'(GRIDW-1)))
          flush_next_lane[lane] = FLUSH_W'(LOOKAHEAD);
        else if (flush_remaining_lane[lane] != '0)
          flush_next_lane[lane] = flush_remaining_lane[lane] - 1'b1;
      end
    end

    // The enables of the next cycle: its valid_r is today's valid_in, and its
    // flush count is flush_next_lane. With EXTRA_COPIES flush_next_lane != 0
    // is flush_start or a count of 2 or more today (LOOKAHEAD >= 2).
    assign adv_next = EXTRA_COPIES ? (valid_in[lane] || flush_start || flush_ge2_q)
                                   : (valid_in[lane] || (flush_next_lane[lane] != '0));

    // EXTRA_COPIES: the coordinates after this word.
    always_comb begin
      if (input_x == XYW'(GWP-1)) begin
        nx_next = '0;
        ny_next = (input_y == XYW'(GRIDW-1)) ? '0 : input_y + 1'b1;
      end else begin
        nx_next = input_x + 1'b1;
        ny_next = input_y;
      end
    end
`ifndef SYNTHESIS
    always @(posedge clk)
      if (EXTRA_COPIES && rst_n &&
          (adv_next !== (valid_in[lane] || (flush_next_lane[lane] != '0)) ||
           next_last_q !== (next_x == XYW'(GWP-1) && next_y == XYW'(GRIDW-1))))
        $error("line_buffer: adv_next or next_last_q does not match the flush count");
`endif

    always_ff @(posedge clk) begin
      if (!rst_n) begin
        flush_remaining_lane[lane] <= '0;
        advance_lane[lane] <= 1'b0;
        adv_x_q <= '0;
        adv_y_q <= '0;
        adv_h_q <= '0;
        next_x <= '0;
        next_y <= '0;
        if (EXTRA_COPIES) begin
          next_last_q <= 1'b0;
          flush_ge2_q <= 1'b0;
        end
      end else begin
        flush_remaining_lane[lane] <= flush_next_lane[lane];
        if (EXTRA_COPIES) flush_ge2_q <= flush_next_lane[lane] >= FLUSH_W'(2);
        advance_lane[lane] <= adv_next;
        adv_x_q <= {PIPE_BANKS{adv_next}};
        adv_y_q <= {PIPE_BANKS{adv_next}};
        adv_h_q <= {HIST_BANKS{adv_next}};
        if (valid_r[lane]) begin
          if (EXTRA_COPIES) begin
            next_x <= nx_next;
            next_y <= ny_next;
            next_last_q <= nx_next == XYW'(GWP-1) && ny_next == XYW'(GRIDW-1);
          end else if (input_x == XYW'(GWP-1)) begin
            next_x <= '0;
            next_y <= (input_y == XYW'(GRIDW-1)) ? '0 : input_y + 1'b1;
          end else begin
            next_x <= input_x + 1'b1;
            next_y <= input_y;
          end
        end
      end
    end
  end

  if (ST_PRE) begin : g_st_pre
    // ST_PRE: copy g of site sp is a copy of the last site pipe stage, the
    // type that st_grp loads on the next advance, inverted at odd sp. On
    // each valid window the copy holds the window's type one cycle early,
    // and the depthwise conv adds one register stage per channel
    // (depthwise_conv ST_PRE). On other cycles the copy may differ from
    // st_grp, but no valid output uses those cycles.
    //
    // With EXTRA_COPIES the copies form a two-level tree with no enables. Root
    // st_rt_q[sp] holds the type that site_pipe[LOOKAHEAD-1] holds one cycle
    // later: it reads the site pipe one advance further ahead, with adv_next
    // as the next advance. Each copy st_pre_q loads its site's root every
    // cycle. Without EXTRA_COPIES st_rt_q is unused.
    (* DONT_TOUCH = EXTRA_COPIES ? "TRUE" : "FALSE" *) site_type_e st_rt_q [P];
    (* DONT_TOUCH = "TRUE" *) site_type_e st_pre_q [P][ST_GROUPS];
    initial
      for (int sp = 0; sp < P; sp++) begin
        if (EXTRA_COPIES) st_rt_q[sp] = site_type_e'(1'(SITE_X) ^ 1'(sp % 2));
        for (int g = 0; g < ST_GROUPS; g++) st_pre_q[sp][g] = site_type_e'(1'(SITE_X) ^ 1'(sp % 2));
      end
    // sp_n1, sp_n2: site_pipe[LOOKAHEAD-1], site_pipe[LOOKAHEAD-2] on the
    // next cycle. adv_next: adv_shared_q on the next cycle.
    logic sp_n1, sp_n2, adv_next;
    assign adv_next = rst_n && (valid_in[0] || (flush_next_lane[0] != '0));
    assign sp_n1 = (rst_n && adv_shared_q) ? 1'(site_pipe[LOOKAHEAD-2]) : 1'(site_pipe[LOOKAHEAD-1]);
    assign sp_n2 = (rst_n && adv_shared_q) ? 1'(site_pipe[(LOOKAHEAD >= 3) ? LOOKAHEAD-3 : 0]) : 1'(site_pipe[LOOKAHEAD-2]);
    always_ff @(posedge clk)
      if (EXTRA_COPIES) begin
        for (int sp = 0; sp < P; sp++) begin
          st_rt_q[sp] <= site_type_e'((adv_next ? sp_n2 : sp_n1) ^ 1'(sp % 2));
          for (int g = 0; g < ST_GROUPS; g++) st_pre_q[sp][g] <= st_rt_q[sp];
        end
      end else if (rst_n && adv_shared_q)
        for (int sp = 0; sp < P; sp++)
          for (int g = 0; g < ST_GROUPS; g++)
            st_pre_q[sp][g] <= site_type_e'(1'(site_pipe[LOOKAHEAD-2]) ^ 1'(sp % 2));
    for (genvar sp = 0; sp < P; sp++) begin : g_site
      for (genvar g = 0; g < ST_GROUPS; g++) begin : g_grp
        assign st_lane_p[(sp*ST_GROUPS + g)*STW_P +: STW_P] = st_pre_q[sp][g];
      end
    end
`ifndef SYNTHESIS
    always @(posedge clk)
      for (int sp = 0; sp < P; sp++)
        for (int g = 0; g < ST_GROUPS; g++)
          if (rst_n && st_pre_q[sp][g] !== site_type_e'(1'(site_pipe[LOOKAHEAD-1]) ^ 1'(sp % 2)))
            $error("line_buffer: st_pre_q does not match the site pipe");
`endif
  end else begin : g_st_shared
    assign st_lane_p = '0;
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk)
    if (rst_n && valid_in !== {VALID_LANES{valid_in[0]}})
      $error("line_buffer valid replicas disagree");
`endif

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      adv_shared_q <= 1'b0;
      for (i = 0; i < LOOKAHEAD; i++) valid_pipe[i] <= 1'b0;
    end else begin
      adv_shared_q <= valid_in[0] || (flush_next_lane[0] != '0);
      if (adv_shared_q) begin
        site_type_out <= site_pipe[LOOKAHEAD-1];
        if (!ST_PRE) begin
          for (int sp = 1; sp < P; sp++) st_copy[sp] <= site_pipe[LOOKAHEAD-1];
          for (int sp = 0; sp < P; sp++)
            for (int g = 1; g < ST_GROUPS; g++) st_grp[sp][g-1] <= site_pipe[LOOKAHEAD-1];
        end

        for (i = LOOKAHEAD-1; i > 0; i--) begin
          site_pipe[i] <= site_pipe[i-1];
          valid_pipe[i] <= valid_pipe[i-1];
        end
        if (valid_r[0]) site_pipe[0] <= site_type_r;
        else site_pipe[0] <= SITE_X;
        valid_pipe[0] <= valid_r[0];
      end
    end
  end

endmodule : line_buffer
