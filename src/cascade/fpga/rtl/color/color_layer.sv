// color_layer.sv — one trunk step of the color decoder (docs/fpga.md).
//
//   input mask -> frame memory (rounds t+1, t, t-1) -> channel-serial depthwise
//     -> serial Monarch expand, leaky requant, contract -> post-norm residual
//
// Sites stream in the generator's order, one frame position every COLOR_II
// cycles. The time taps are centered: output round t reads input rounds t+1,
// t, t-1 and the residual of round t. The output for position e of round t
// leaves layer_lat(BLOCK_IDX) cycles (color_pkg) after input position e of
// round t+1, so the output stream lags the input stream by one round, as in
// the surface conv_layer. The layer zeroes every input round outside the
// shot's real range: the ROUND_OFFSET rounds after each stream_start (the upstream
// layers' pre-roll) and the pad (flush) rounds, delayed by the same
// ROUND_OFFSET.
//
// Frame banks. The frame memory keeps round n in slot n mod 3, each slot in 7
// banks (frame_mem), each word in COLOR_II slices of COLOR_SLICE_CH
// channels. A site writes its slices on the COLOR_II cycles after it arrives.
// Output position e reads one slice per cycle, every bank in every slot.
// Input (slot q, bank b) of a depthwise cascade carries a different tap at
// each position and round: bank b holds tap color_bank_tap((b - colour(e))
// mod 7), and slot q holds time tap (wslot - q) mod 3, with wslot the slot of
// round t+1. So the weights rotate instead of the data: the weight set of a
// position is 3 colour(e) + wslot (color_dw_serial).
//
// Read timing. Input position e + COLOR_BANDWIDTH, the last neighbour of e,
// arrives COLOR_II * COLOR_BANDWIDTH cycles after e. Its slices reach the
// memory's write ports on the COLOR_II cycles from 3 cycles after it (the
// input stage, the capture, and the bank copies; 2 at COLOR_II = 1, without
// the capture). READ_LAG cycles after input position e, the reads of e start, one cycle after the first write
// of e + L, and slice s is read s cycles later, one cycle after slice s. The
// reads of a frame may run into the next frame. Slot q of frame f + 3
// overwrites
// word p of frame f; the last read of p comes from output p + L, about
// 2 * COLOR_II * L cycles after frame f + 2 writes p. So a round of more
// than 2 * COLOR_II * L cycles keeps every read before the overwrite
// (cascade.fpga.gen.color checks the round length).

(* keep_hierarchy = "yes" *)
module color_layer import decoder_pkg::*, decoder_params_pkg::*, color_pkg::*; #(
  parameter int BLOCK_IDX = 0,
  parameter int ROUND_OFFSET = BLOCK_IDX      // rounds of upstream pre-roll
)(
  input  logic             clk,
  input  logic             rst_n,
  input  logic             valid_in,
  input  logic             frame_start,
  input  logic             frame_start_early,
  input  logic             stream_start,
  input  logic             stream_start_early,
  input  logic             pad,             // site of a flush round (round_ctrl)
  input  logic             pad_early,       // pad one cycle early
  input  logic [PIX_W-1:0] pixel_in,
  output logic [PIX_W-1:0] pixel_out,
  output logic             valid_out
);
  localparam int AW = COLOR_POS_W;
  localparam int NB = COLOR_BANKS;
  localparam int BAW = COLOR_BANK_AW;
  localparam int SLW = SLICE_W;
  localparam int SC = COLOR_SLICE_CH;
  localparam int SW = SC * ACT_W;
  localparam int NW = 3 * NB;                      // words per read: 3 slots x 7 banks

  // The slice after sl, modulo COLOR_II: at COLOR_II = 1 every slice index stays 0.
  function automatic logic [SLW-1:0] next_slice(input logic [SLW-1:0] sl);
    return (sl == SLW'(COLOR_II - 1)) ? '0 : sl + 1'b1;
  endfunction

  initial begin
    if (BLOCK_IDX < 0 || BLOCK_IDX >= PARAM_NUM_LAYERS)
      $error("color_layer BLOCK_IDX is outside the parameter table");
    if (MONARCH_REQUANT_LAT != SHIFT_REQUANT_LAT)
      $error("color_layer: MONARCH_REQUANT_LAT does not match shift_requant");
    if (PARAM_ROUND_CYCLES < COLOR_II * COLOR_N || PARAM_ROUND_CYCLES < 2 * COLOR_II * COLOR_BANDWIDTH + 5)
      $error("color_layer: a round of %0d cycles is too short for the frame reads", PARAM_ROUND_CYCLES);
  end

  // ---- input round masking (as conv_layer) -------------------------------------
  // After the first site of round u, real_q[j] says whether round u-j was a
  // real (not flush) round at the embedding; rounds before stream_start are
  // not. This layer's input round is real if the embedding round
  // ROUND_OFFSET rounds earlier was. Each bank of MASK_BW pixel bits keeps
  // its own copy of this state, and the mask of the next cycle is registered
  // from the one-cycle-early markers.
  localparam int MASK_BW = 64;
  localparam int MASK_BANKS = (PIX_W + MASK_BW - 1) / MASK_BW;
  (* DONT_TOUCH = "TRUE" *) logic [ROUND_OFFSET:0] real_q [MASK_BANKS];
  (* DONT_TOUCH = "TRUE" *) logic [MASK_BANKS-1:0] round_real_q;
  (* DONT_TOUCH = "TRUE" *) logic [MASK_BANKS-1:0] round_real_r;

  for (genvar mb = 0; mb < MASK_BANKS; mb++) begin : g_round_real
    logic [ROUND_OFFSET:0] real_next, real_next_early;
    always_comb begin
      real_next[0] = !pad;
      real_next_early[0] = !pad_early;
      for (int j = 1; j <= ROUND_OFFSET; j++) begin
        real_next[j] = !stream_start && real_q[mb][j-1];
        real_next_early[j] = !stream_start_early && real_q[mb][j-1];
      end
    end

    always_ff @(posedge clk)
      if (!rst_n)
        round_real_r[mb] <= 1'b0;
      else if (frame_start_early)
        round_real_r[mb] <= real_next_early[ROUND_OFFSET];
      else if (valid_in && frame_start)
        round_real_r[mb] <= real_next[ROUND_OFFSET];
      else
        round_real_r[mb] <= round_real_q[mb];

    always_ff @(posedge clk)
      if (!rst_n) begin
        real_q[mb] <= '0;
        round_real_q[mb] <= 1'b0;
      end else if (valid_in && frame_start) begin
        real_q[mb] <= real_next;
        round_real_q[mb] <= real_next[ROUND_OFFSET];
      end
  end

  // ---- input register, frame position, and slot ----------------------------------
  logic [AW-1:0] pos_cnt, pos_in;
  assign pos_in = frame_start ? '0 : pos_cnt;
  always_ff @(posedge clk)
    if (!rst_n) pos_cnt <= '0;
    else if (valid_in) pos_cnt <= pos_in + 1'b1;

  // The slot of the input round: it advances with each frame start.
  logic [1:0] slot_cnt, slot_in;
  assign slot_in = frame_start ? ((slot_cnt == 2'd2) ? 2'd0 : slot_cnt + 1'b1) : slot_cnt;
  always_ff @(posedge clk)
    if (!rst_n) slot_cnt <= '0;
    else if (valid_in) slot_cnt <= slot_in;

  // ---- input stage --------------------------------------------------------------
  // A register stage in front of the site capture gives the capture enable
  // its own copies, one per mask bank.
  logic [PIX_W-1:0] pixel_d;
  logic [2+BAW:0] wbank_d;
  logic [1:0] slot_d;
  logic [MASK_BANKS-1:0] mask_d;
  (* DONT_TOUCH = "TRUE" *) logic [MASK_BANKS-1:0] cap_v;
  always_ff @(posedge clk) begin
    pixel_d <= pixel_in;
    wbank_d <= color_wbank(int'(pos_in));
    slot_d <= slot_in;
    mask_d <= round_real_r;
    if (!rst_n) cap_v <= '0;
    else cap_v <= {MASK_BANKS{valid_in}};
  end

  // The site, held while its slices are written on the COLOR_II cycles after it.
  logic [PIX_W-1:0] layer_pixel_q;
  logic [2:0] layer_bank_q;
  logic [BAW-1:0] layer_addr_q;
  logic [1:0] layer_slot_q;
  for (genvar mb = 0; mb < MASK_BANKS; mb++) begin : g_capture
    localparam int LO = mb * MASK_BW;
    localparam int W = (PIX_W - LO < MASK_BW) ? PIX_W - LO : MASK_BW;
    always_ff @(posedge clk)
      if (cap_v[mb]) layer_pixel_q[LO +: W] <= mask_d[mb] ? pixel_d[LO +: W] : '0;
  end
  always_ff @(posedge clk)
    if (cap_v[0]) begin
      {layer_bank_q, layer_addr_q} <= wbank_d;
      layer_slot_q <= slot_d;
    end

  logic w_active;
  logic [SLW-1:0] w_slice;
  always_ff @(posedge clk)
    if (!rst_n) begin
      w_active <= 1'b0;
      w_slice <= '0;
    end else if (cap_v[0]) begin
      w_active <= 1'b1;
      w_slice <= '0;
    end else if (w_active) begin
      w_active <= w_slice != SLW'(COLOR_II - 1);
      w_slice <= next_slice(w_slice);
    end

  // The write: from the capture, or at COLOR_II = 1 (one slice, nothing to
  // hold) from the input stage, one cycle earlier (color_pkg READ_LAG).
  logic [PIX_W-1:0] w_word;
  logic [2+BAW:0] w_bank;
  logic [1:0] w_slot;
  logic w_go;
  logic [SLW-1:0] w_sl;
  if (COLOR_II == 1) begin : g_write_direct
    for (genvar mb = 0; mb < MASK_BANKS; mb++) begin : g_mask
      localparam int LO = mb * MASK_BW;
      localparam int W = (PIX_W - LO < MASK_BW) ? PIX_W - LO : MASK_BW;
      assign w_word[LO +: W] = mask_d[mb] ? pixel_d[LO +: W] : '0;
    end
    assign w_bank = wbank_d;
    assign w_slot = slot_d;
    assign w_go = cap_v[0];
    assign w_sl = '0;
  end else begin : g_write_capture
    assign w_word = layer_pixel_q;
    assign w_bank = {layer_bank_q, layer_addr_q};
    assign w_slot = layer_slot_q;
    assign w_go = w_active;
    assign w_sl = w_slice;
  end

  // One copy of the write per bank: the word, its address and slice, and the
  // bank's write enable. Each copy feeds only the RAMs of its bank.
  (* DONT_TOUCH = "TRUE" *) logic [NB-1:0] wb_we;
  (* DONT_TOUCH = "TRUE" *) logic [1:0] wb_slot [NB];
  (* DONT_TOUCH = "TRUE" *) logic [BAW-1:0] wb_addr [NB];
  (* DONT_TOUCH = "TRUE" *) logic [SLW-1:0] wb_slice [NB];
  (* DONT_TOUCH = "TRUE" *) logic [PIX_W-1:0] wb_word [NB];
  always_ff @(posedge clk)
    for (int b = 0; b < NB; b++) begin
      if (!rst_n) wb_we[b] <= 1'b0;
      else wb_we[b] <= w_go && w_bank[BAW +: 3] == 3'(b);
      wb_slot[b] <= w_slot;
      wb_addr[b] <= w_bank[BAW-1:0];
      wb_slice[b] <= w_sl;
      wb_word[b] <= w_word;
    end

  // ---- read request: READ_LAG cycles after the input -------------------------------
  // The request is {valid, slot, position} of input e, delayed READ_LAG - 2
  // cycles; the read ROM register and the first address register take the
  // last two. The addresses then hold for the COLOR_II slices.
  logic [AW+2:0] req;
  delay_line #(.WIDTH(AW + 3), .DELAY(READ_LAG - 2), .PRESERVE(1'b1)) u_req
    (.clk(clk), .din({valid_in, slot_in, pos_in}), .dout(req));

  logic [NB*BAW+NB+2:0] rom_q;
  logic [1:0] rom_slot;
  logic rom_v;
  (* max_fanout = 32 *) logic [NB*BAW-1:0] raddr_q;
  (* max_fanout = 32 *) logic [SLW-1:0] rslice_q;
  logic r_active;
  // Per read cycle: {active, slice, wslot, colour, bank masks}.
  localparam int RSW = 1 + SLW + 2 + 3 + NB;
  logic [RSW-2:0] r_info_lo;
  logic [RSW-1:0] r_info;
  assign r_info = {r_active, r_info_lo};
  always_ff @(posedge clk) begin
    rom_q <= color_rd(int'(req[AW-1:0]));
    rom_slot <= req[AW +: 2];
    if (rom_v) begin
      raddr_q <= rom_q[NB*BAW-1:0];
      r_info_lo <= {SLW'(0), rom_slot, rom_q[NB*BAW+NB +: 3], rom_q[NB*BAW +: NB]};
    end else begin
      r_info_lo[RSW-2 -: SLW] <= next_slice(r_info_lo[RSW-2 -: SLW]);
    end
    if (!rst_n) begin
      rom_v <= 1'b0;
      r_active <= 1'b0;
      rslice_q <= '0;
    end else begin
      rom_v <= req[AW+2];
      if (rom_v) begin
        r_active <= 1'b1;
        rslice_q <= '0;
      end else if (r_active) begin
        r_active <= rslice_q != SLW'(COLOR_II - 1);
        rslice_q <= next_slice(rslice_q);
      end
    end
  end

  // ---- frame memory ------------------------------------------------------------
  // Ring mode: 3 slots, one write port per bank. Block RAM with two output
  // registers (FRAME_READ_LAT 4), or LUT RAM at COLOR_II = 1 (2).
  logic [NW*SW-1:0] rdata;
  logic [NB*2-1:0] wb_slot_p;
  logic [NB*BAW-1:0] wb_addr_p;
  logic [NB*SLW-1:0] wb_slice_p;
  logic [NB*PIX_W-1:0] wb_word_p;
  for (genvar b = 0; b < NB; b++) begin : g_wport
    assign wb_slot_p[b*2 +: 2] = wb_slot[b];
    assign wb_addr_p[b*BAW +: BAW] = wb_addr[b];
    assign wb_slice_p[b*SLW +: SLW] = wb_slice[b];
    assign wb_word_p[b*PIX_W +: PIX_W] = wb_word[b];
  end
  frame_mem #(
    .MODE(0), .SLOTS(3), .BANKS(NB), .BAW(BAW), .CH(H), .SLICES(COLOR_II), .GROUP_CH(9),
    .STYLE(COLOR_II == 1 ? 1 : 0), .OUT_REGS(FRAME_READ_LAT - 2), .OUT_SRL_NO(COLOR_II > 1)
  ) u_mem (
    .clk(clk), .rst_n(rst_n),
    .we(wb_we), .wslot(wb_slot_p), .waddr(wb_addr_p), .wslice(wb_slice_p), .wword(wb_word_p),
    .wbank(3'd0), .raddr(raddr_q), .rslice(rslice_q), .rslot_new(2'd0), .rslot_old(2'd0),
    .rdata(rdata));

  // The read information travels with the reads: the slice of rdata comes
  // FRAME_READ_LAT cycles after its address.
  (* shreg_extract = "no" *) logic [RSW-1:0] info [FRAME_READ_LAT];
  always_ff @(posedge clk) begin
    info[0] <= r_info;
    for (int k = 1; k < FRAME_READ_LAT; k++) info[k] <= info[k-1];
    if (!rst_n) for (int k = 0; k < FRAME_READ_LAT; k++) info[k][RSW-1] <= 1'b0;
  end
  logic rd_v;
  logic [SLW-1:0] rd_slice;
  logic [1:0] wslot, wslot_pre;
  logic [2:0] colour, colour_pre;
  logic [NB-1:0] bank_ok;
  assign {rd_v, rd_slice, wslot, colour, bank_ok} = info[FRAME_READ_LAT-1];
  assign {wslot_pre, colour_pre} = info[FRAME_READ_LAT-2][NB +: 5];

  // ---- window register: bank masks, and the words regrouped by cascade ----------
  // Cascade p takes channel p of each word's slice: input i = q*7 + b is slot
  // q, bank b.
  logic [SC*COLOR_DW_TAPS*8-1:0] window_q;
  logic window_v;
  logic [SLW-1:0] window_slice;
  logic [4:0] wset_pre, wset_q;                  // weight set 3 colour + wslot
  always_ff @(posedge clk) begin
    for (int p = 0; p < SC; p++)
      for (int q = 0; q < 3; q++)
        for (int b = 0; b < NB; b++)
          window_q[(p*COLOR_DW_TAPS + q*NB + b)*8 +: 8] <=
            bank_ok[b] ? rdata[(q*NB + b)*SW + p*ACT_W +: ACT_W] : 8'd0;
    window_slice <= rd_slice;
    wset_pre <= {1'b0, colour_pre, 1'b0} + {2'b0, colour_pre} + {3'b0, wslot_pre};
    wset_q <= wset_pre;
    if (!rst_n) window_v <= 1'b0;
    else window_v <= rd_v;
  end

  // ---- skip: round t of the tile itself, collected over the slices -----------------
  // Slot wslot - 1, the bank of its colour, by one-hot selects decoded a
  // cycle ahead.
  (* max_fanout = 64 *) logic [2:0] skip_slot_sel;
  (* max_fanout = 64 *) logic [NB-1:0] skip_bank_sel, skip_bank_sel_d;
  always_ff @(posedge clk) begin
    for (int k = 0; k < 3; k++)
      skip_slot_sel[k] <= wslot_pre == ((k == 2) ? 2'd0 : 2'(k + 1));
    for (int b = 0; b < NB; b++) skip_bank_sel[b] <= colour_pre == 3'(b);
    skip_bank_sel_d <= skip_bank_sel;
  end
  logic [SW-1:0] skip_bank_q [NB];
  logic [SW-1:0] skip_slice_q;
  logic [SLW-1:0] skip_sl_d1, skip_sl_d2;
  logic skip_v_d1, skip_v_d2;
  logic [PIX_W-1:0] skip_vec;                    // complete SKIP_AT cycles after the read
  always_ff @(posedge clk) begin
    for (int b = 0; b < NB; b++)
      skip_bank_q[b] <= ({SW{skip_slot_sel[0]}} & rdata[(0*NB + b)*SW +: SW]) |
                        ({SW{skip_slot_sel[1]}} & rdata[(1*NB + b)*SW +: SW]) |
                        ({SW{skip_slot_sel[2]}} & rdata[(2*NB + b)*SW +: SW]);
    begin
      logic [SW-1:0] acc;
      acc = '0;
      for (int b = 0; b < NB; b++) acc = acc | ({SW{skip_bank_sel_d[b]}} & skip_bank_q[b]);
      skip_slice_q <= acc;
    end
    skip_sl_d1 <= rd_slice;
    skip_sl_d2 <= skip_sl_d1;
    skip_v_d1 <= rd_v;
    skip_v_d2 <= skip_v_d1;
    if (skip_v_d2) skip_vec[int'(skip_sl_d2)*SW +: SW] <= skip_slice_q;
  end

  // ---- depthwise ---------------------------------------------------------------
  logic [PIX_W-1:0] dw_out;
  logic v_dw;
  color_dw_serial #(.BLOCK_IDX(BLOCK_IDX)) u_dw (
    .clk(clk), .rst_n(rst_n), .valid_in(window_v), .slice(window_slice), .wset(wset_q),
    .window(window_q), .dout(dw_out), .valid_out(v_dw));

  // ---- pointwise: serial Monarch expand -> leaky requant -> contract ---------------
  logic [H*MONARCH_ACC_W-1:0] pw_out;
  logic v_c;
  // The serial Monarch stage: COLOR_LANE_BITS-bit lanes, latency serial_lat(BLOCK_IDX).
  (* keep_hierarchy = "yes" *)
  monarch #(
    .BLOCK(BLOCK_IDX), .EXP(2 * H), .E_LAT(color_expand_core_lat(BLOCK_IDX)),
    .C_LAT(color_contract_core_lat(BLOCK_IDX)), .SERIAL(1'b1), .II(COLOR_II),
    .LANE_BITS(COLOR_LANE_BITS)
  ) u_mono (
    .clk(clk), .rst_n(rst_n), .valid_in(v_dw), .din(dw_out),
    .dout(pw_out), .valid_out(v_c));

  // ---- skip path and post-norm residual stage --------------------------------------
  // The first window slice leaves the window register 1 cycle after its read
  // data; the last skip slice lands in skip_vec 3 + COLOR_II cycles after the
  // first read data. The skip FIFO and a bank endpoint register beside the
  // post-norm DSPs add the rest.
  localparam int SKIP_DEPTH = 1 + DW_SERIAL_LAT + serial_lat(BLOCK_IDX) - (2 + COLOR_II) - 1;
  logic [PIX_W-1:0] resid_early, resid_q;
  skip_fifo #(.DEPTH(SKIP_DEPTH)) u_sk (.clk(clk), .din(skip_vec), .dout(resid_early));
  localparam int RESID_BANKS = 4;
  localparam int RESID_BANK_W = (PIX_W + RESID_BANKS - 1) / RESID_BANKS;
  for (genvar rb = 0; rb < RESID_BANKS; rb++) begin : g_resid_bank
    localparam int RLO = rb * RESID_BANK_W;
    localparam int RW = (PIX_W - RLO < RESID_BANK_W) ? PIX_W - RLO : RESID_BANK_W;
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE", SHREG_EXTRACT = "NO" *) logic [RW-1:0] bank_q;
    always_ff @(posedge clk) bank_q <= resid_early[RLO +: RW];
    assign resid_q[RLO +: RW] = bank_q;
  end

  post_norm #(.BLOCK_IDX(BLOCK_IDX)) u_res (
    .clk(clk), .rst_n(rst_n), .valid_in(v_c), .acc(pw_out), .skip(resid_q),
    .dout(pixel_out), .valid_out(valid_out));

`ifndef SYNTHESIS
  // The output stream is the input stream delayed by layer_lat(BLOCK_IDX).
  logic valid_expected;
  delay_line #(.WIDTH(1), .DELAY(layer_lat(BLOCK_IDX))) u_lat_check
    (.clk(clk), .din(valid_in), .dout(valid_expected));
  always @(posedge clk)
    if (rst_n && valid_expected !== valid_out)
      $error("color_layer %0d: valid_out does not follow valid_in by layer_lat", BLOCK_IDX);
`endif

endmodule : color_layer
