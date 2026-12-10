// bb_half_step.sv — one half-step of the BB decoder at one site per clock.
//
// A check-to-data (c2d, D2C = 0) half-step makes data frame j from check
// frames j and j+1. A data-to-check (d2c, D2C = 1) half-step makes check
// frame t from data frames t-1 and t (zero outside the stream), then adds
// the skip in the post-norm stage.
//
// Sites stream in the generator's order (decoder_params_pkg): position s of a
// frame, not a fixed site. Write side: the input stream goes into the frame
// buffer, position s to bank bb_check_bank(s) at bb_check_addr(s) (c2d), or
// bb_data_bank / bb_data_addr (d2c), frame n to slot n mod 4.
//
// Emission: when input position START (BB_C2D_START or BB_D2C_START) of a
// frame arrives, the half-step emits one output frame over the next
// BB_S cycles, position e on cycle e. START is the generator's offset D
// (early start): by then every neighbor of each output position is in the
// buffer. Position e reads its 6 neighbors in the newer and the older frame, one per bank (bb_c2d_read or bb_d2c_read), both
// frames on one cycle. Frames start at most once per BB_S cycles and arrive
// without gaps inside, so emissions never overlap. Four slots suffice: while
// frame n-1 and n are read, frame n+1 is written, and frame n+2 starts only
// after the last read.
//
// Frame rules (bb_pkg describes the meta word):
//   c2d: no output for the first frame of a shot. Otherwise the output is
//        data frame n-1: first = older frame first, pad = newer frame pad,
//        tag = the frame counter of the older frame (its skip in the d2c).
//   d2c: one output per input frame. The older frame is masked on the first
//        frame of a shot and the newer frame on a pad frame. The output is
//        pad only when the input and the one before are both pad: the first
//        pad data frame completes the last check frame.
//
// The d2c half-step keeps the block input stream (the skip) in a ring of
// SKIP_SLOTS frames, addressed by frame counter. It reads the skip frame named
// by the tag of the data frame.

module bb_half_step import decoder_pkg::*, decoder_params_pkg::*, bb_pkg::*; #(
  parameter int STEP = 0,
  parameter bit D2C = 1'b0,
  parameter int SKIP_SLOTS = 8
)(
  input  logic               clk,
  input  logic               rst_n,
  input  logic               in_valid,
  input  logic [PIX_W-1:0]   in_data,
  input  logic [META_W-1:0]  in_meta,
  // d2c only: the block input stream, for the skip
  input  logic               skip_valid,
  input  logic [PIX_W-1:0]   skip_data,
  output logic               out_valid,
  output logic [PIX_W-1:0]   out_data,
  output logic [META_W-1:0]  out_meta
);
  localparam int SW = SITE_W;
  localparam int MON_LAT = monarch_lat(STEP);
  localparam int TAIL_LAT = D2C ? BB_POST_NORM_LAT : SHIFT_REQUANT_LAT;
  // From the registered read request (r_*) to the output: the frame buffer
  // read takes 2 cycles after r_* (frame_mem).
  localparam int PIPE_LAT = 2 + DW_LAT + MON_LAT + TAIL_LAT;

  // ---- write side ------------------------------------------------------------
  logic [SW-1:0] wcnt;
  logic [1:0] wslot;
  logic [TAG_W-1:0] fcount;
  logic frame_end, start;
  assign frame_end = in_valid && wcnt == SW'(BB_S - 1);
  assign start = in_valid && wcnt == SW'(D2C ? BB_D2C_START : BB_C2D_START);

  // The write controls feed one copy register per bank and channel group in
  // frame_mem (max_fanout).
  (* max_fanout = 64 *) logic w_v;
  (* max_fanout = 64 *) logic [2:0] w_bank;
  (* max_fanout = 64 *) logic [BB_ADDR_W-1:0] w_addr;
  (* max_fanout = 64 *) logic [1:0] w_slot;
  logic [PIX_W-1:0] w_data;

  // frame_mem registers a copy of the write port per bank and channel
  // group, so a write lands one cycle after w_*. The last site of a frame is
  // written one cycle later, still before the first read of its emission.

  always_ff @(posedge clk) begin
    w_bank <= D2C ? bb_data_bank(int'(wcnt)) : bb_check_bank(int'(wcnt));
    w_addr <= D2C ? bb_data_addr(int'(wcnt)) : bb_check_addr(int'(wcnt));
    w_slot <= wslot;
    w_data <= in_data;
    if (!rst_n) begin
      w_v <= 1'b0;
      wcnt <= '0;
      wslot <= '0;
      fcount <= '0;
    end else begin
      w_v <= in_valid;
      if (in_valid) wcnt <= frame_end ? '0 : wcnt + 1'b1;
      if (frame_end) begin
        wslot <= wslot + 1'b1;
        fcount <= fcount + 1'b1;
      end
    end
  end

  // ---- frame rules -----------------------------------------------------------
  logic in_first, in_pad;
  logic [TAG_W-1:0] in_tag;
  assign in_first = in_meta[0];
  assign in_pad = in_meta[1];
  assign in_tag = in_meta[2 +: TAG_W];

  logic prev_first, prev_pad;
  logic [TAG_W-1:0] prev_fcount;

  logic emit;
  logic [META_W-1:0] emit_meta;
  logic emit_mask_new, emit_mask_old;
  always_comb begin
    if (D2C) begin
      emit = 1'b1;
      emit_meta = meta(in_first, in_pad && prev_pad && !in_first, in_tag);
      emit_mask_new = in_pad;
      emit_mask_old = in_first;
    end else begin
      emit = !in_first;
      emit_meta = meta(prev_first, in_pad, prev_fcount);
      emit_mask_new = 1'b0;
      emit_mask_old = 1'b0;
    end
  end

  // Emission state, latched at START. The frame rules read the previous
  // frame's state, which changes only at the frame end.
  logic em_active;
  logic [SW-1:0] ecnt;
  logic [1:0] em_slot_new;
  logic [META_W-1:0] em_meta;
  logic em_mask_new, em_mask_old;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      prev_first <= 1'b0;
      prev_pad <= 1'b0;
      prev_fcount <= '0;
      em_active <= 1'b0;
      ecnt <= '0;
    end else begin
      if (frame_end) begin
        prev_first <= in_first;
        prev_pad <= in_pad;
        prev_fcount <= fcount;
      end
      if (start && emit) begin
        em_active <= 1'b1;
        ecnt <= '0;
      end else if (em_active) begin
        if (ecnt == SW'(BB_S - 1)) em_active <= 1'b0;
        ecnt <= ecnt + 1'b1;
      end
    end
    if (start && emit) begin
      em_slot_new <= wslot;
      em_meta <= emit_meta;
      em_mask_new <= emit_mask_new;
      em_mask_old <= emit_mask_old;
    end
  end

  // ---- E0 -> E1: read addresses and weight select ----------------------------
  // The read tables are ROMs indexed by the site counter, with two register
  // stages (t_* -> r_*).
  logic t_v;
  logic [BB_BANKS*BB_ADDR_W-1:0] t_addr;
  logic [1:0] t_slot_new, t_slot_old;
  logic [4:0] t_sel;
  logic [META_W-1:0] t_meta;
  logic [SW-1:0] t_e;

  always_ff @(posedge clk) begin
    t_addr <= D2C ? bb_d2c_read(int'(ecnt)) : bb_c2d_read(int'(ecnt));
    t_slot_new <= em_slot_new;
    t_slot_old <= em_slot_new - 2'd1;
    t_sel <= {em_mask_new, em_mask_old,
              D2C ? bb_d2c_out(int'(ecnt)) : bb_c2d_out(int'(ecnt))};
    t_meta <= em_meta;
    t_e <= ecnt;
    if (!rst_n) t_v <= 1'b0; else t_v <= em_active;
  end

  // frame_mem registers the read slots and addresses per bank and
  // channel group: its copies take the place of an r_* address register.
  logic r_v;
  logic [4:0] r_sel;
  logic [META_W-1:0] r_meta;
  logic [SW-1:0] r_e;

  always_ff @(posedge clk) begin
    r_sel <= t_sel;
    r_meta <= t_meta;
    r_e <= t_e;
    if (!rst_n) r_v <= 1'b0; else r_v <= t_v;
  end

  // ---- E1 -> E2: bank reads ------------------------------------------------------
  // x_new and x_old: the newer and the older frame.
  // Parity mode: 4 slots, the even and the odd slots of a bank in separate
  // block RAMs, one shared write port with bank decode; one output register.
  logic [BB_BANKS*PIX_W-1:0] x_new, x_old;
  frame_mem #(
    .MODE(1), .SLOTS(4), .BANKS(BB_BANKS), .BAW(BB_ADDR_W), .CH(H), .SLICES(1), .GROUP_CH(8),
    .STYLE(0), .OUT_REGS(1), .OUT_SRL_NO(1'b0)
  ) u_fb (
    .clk(clk), .rst_n(rst_n),
    .we(BB_BANKS'(w_v)), .wslot({{((BB_BANKS - 1) * 2){1'b0}}, w_slot}),
    .waddr({{((BB_BANKS - 1) * BB_ADDR_W){1'b0}}, w_addr}), .wslice('0),
    .wword({{((BB_BANKS - 1) * PIX_W){1'b0}}, w_data}), .wbank(w_bank),
    .raddr(t_addr), .rslice(1'b0), .rslot_new(t_slot_new), .rslot_old(t_slot_old),
    .rdata({x_old, x_new})
  );

  // The read words arrive 2 cycles after r_* (block RAM read and output
  // register): the select and valid follow through x1_* to x_*.
  logic x1_v, x_v;
  logic [4:0] x1_sel, x_sel;
  always_ff @(posedge clk) begin
    x1_sel <= r_sel;
    x_sel <= x1_sel;
    if (!rst_n) begin x1_v <= 1'b0; x_v <= 1'b0; end
    else begin x1_v <= r_v; x_v <= x1_v; end
  end

  // ---- depthwise ---------------------------------------------------------------
  logic [PIX_W-1:0] dw_out;
  logic dw_v [H];
  for (genvar c = 0; c < H; c++) begin : g_dw
    logic [6*ACT_W-1:0] xn, xo;
    for (genvar j = 0; j < BB_BANKS; j++) begin : g_j
      assign xn[j*ACT_W +: ACT_W] = x_new[j*PIX_W + c*ACT_W +: ACT_W];
      assign xo[j*ACT_W +: ACT_W] = x_old[j*PIX_W + c*ACT_W +: ACT_W];
    end
    // Groups 0, 1: the newer frame; 2, 3: the older. The weights come from
    // the 32-entry table of the select {mask_new, mask_old, tau, r}.
    (* keep_hierarchy = "yes" *)
    dw_channel #(
      .NG(DW_GROUPS), .ACCW(BB_DW_ACC_W), .W_MODE(1), .NSEL(32), .SELW(5),
      .TABLE(bb_dw_table(STEP, c)), .RQ_SHIFTS(8'(decoder_dw_shift(STEP, c))), .PAD(BB_DW_PAD)
    ) u_dw (
      .clk(clk), .rst_n(rst_n), .valid_in(x_v),
      .x({xo, xn}), .weights('0), .sel(x_sel), .slice_late(1'b0),
      .dout(dw_out[c*ACT_W +: ACT_W]), .valid_out(dw_v[c])
    );
  end

  // ---- Monarch -------------------------------------------------------------------
  logic [H*MONARCH_ACC_W-1:0] acc;
  logic acc_v;
  // Monarch expand, leaky requant, and contract; latency monarch_lat(STEP).
  (* keep_hierarchy = "yes" *)
  monarch #(
    .BLOCK(STEP), .EXP(EXP_CH), .E_LAT(monarch_expand_lat(STEP)),
    .C_LAT(monarch_contract_lat(STEP))
  ) u_mon (
    .clk(clk), .rst_n(rst_n), .valid_in(dw_v[0]), .din(dw_out),
    .dout(acc), .valid_out(acc_v)
  );

  // ---- output stage ----------------------------------------------------------------
  logic [PIX_W-1:0] q;
  logic q_v;
  if (D2C) begin : g_post
    // post_norm FORM 1 has a fixed latency of 6.
    initial if (BB_POST_NORM_LAT != 6) $error("bb_half_step: BB_POST_NORM_LAT must be 6 (post_norm FORM 1)");
    // The skip ring: the block input stream, frame f in slot f mod SKIP_SLOTS.
    // The ring holds 8 slots.
    initial if (SKIP_SLOTS != 8) $error("bb_half_step %0d: the skip ring has %0d slots, not 8", STEP, SKIP_SLOTS);
    localparam int KW = $clog2(SKIP_SLOTS);
    (* ram_style = "block" *) logic [PIX_W-1:0] skip_mem [SKIP_SLOTS << SW];
    logic [SW-1:0] scnt;
    logic [KW-1:0] sslot;
    // The write port.
    logic sk_v;
    logic [SW+KW-1:0] sk_a;
    logic [PIX_W-1:0] sk_d;
    assign sk_v = skip_valid;
    assign sk_a = {sslot, scnt};
    assign sk_d = skip_data;
    always_ff @(posedge clk) begin
      if (sk_v) skip_mem[sk_a] <= sk_d;
      if (!rst_n) begin
        scnt <= '0;
        sslot <= '0;
      end else if (skip_valid) begin
        if (scnt == SW'(BB_S - 1)) begin
          scnt <= '0;
          sslot <= sslot + 1'b1;
        end else scnt <= scnt + 1'b1;
      end
    end

    // Read the skip three cycles before the accumulators reach the stage:
    // the block RAM read, its output register, and a fabric register skip_f.
    logic [SW+KW-1:0] skip_addr;
    delay_line #(.WIDTH(SW + KW), .DELAY(DW_LAT + MON_LAT - 1)) u_sad (
      .clk(clk), .din({r_meta[2 +: KW], r_e}), .dout(skip_addr));
    logic [PIX_W-1:0] skip_r, skip_q;
    (* max_fanout = 8 *) logic [PIX_W-1:0] skip_f;
    always_ff @(posedge clk) begin
      skip_r <= skip_mem[skip_addr];
      skip_q <= skip_r;
      skip_f <= skip_q;
    end

    post_norm #(.BLOCK_IDX(STEP / 2), .FORM(1)) u_post (
      .clk(clk), .rst_n(rst_n), .valid_in(acc_v), .acc(acc), .skip(skip_f),
      .dout(q), .valid_out(q_v)
    );
  end else begin : g_rq
    for (genvar c = 0; c < H; c++) begin : g_ch
      localparam logic signed [31:0] ADD = decoder_contract_rq_add(STEP, c);
      localparam int SHIFT = decoder_contract_rq_shift(STEP, c);
      shift_requant #(.ACCW(MONARCH_ACC_W), .ADD(ADD), .SHIFT(SHIFT), .RELU(1'b0)) u_rq
        (.clk(clk), .acc(acc[c*MONARCH_ACC_W +: MONARCH_ACC_W]), .q(q[c*ACT_W +: ACT_W]));
    end
    logic [SHIFT_REQUANT_LAT-1:0] qsr;
    always_ff @(posedge clk)
      if (!rst_n) qsr <= '0; else qsr <= {qsr, acc_v};
    assign q_v = qsr[SHIFT_REQUANT_LAT-1];
  end

  // ---- meta and valid, aligned with the data -------------------------------------
  // vsr stays in flip-flops.
  (* shreg_extract = "no" *) logic [PIPE_LAT-1:0] vsr;
  always_ff @(posedge clk)
    if (!rst_n) vsr <= '0; else vsr <= {vsr, r_v};
  delay_line #(.WIDTH(META_W), .DELAY(PIPE_LAT)) u_md (
    .clk(clk), .din(r_meta), .dout(out_meta));

  assign out_valid = vsr[PIPE_LAT-1];
  assign out_data = q;

`ifndef SYNTHESIS
  // Probes for the co-simulation: valid and meta at the depthwise output,
  // the expand requant output, and the contract accumulators.
  localparam int DW_AT = 2 + DW_LAT;
  localparam int EXP_AT = DW_AT + monarch_expand_lat(STEP) + SHIFT_REQUANT_LAT;
  localparam int ACC_AT = DW_AT + MON_LAT;
  logic dbg_dw_v, dbg_exp_v, dbg_acc_v;
  logic [META_W-1:0] dbg_dw_meta, dbg_exp_meta, dbg_acc_meta;
  delay_line #(.WIDTH(META_W + 1), .DELAY(DW_AT)) u_pdw (
    .clk(clk), .din({r_v, r_meta}), .dout({dbg_dw_v, dbg_dw_meta}));
  delay_line #(.WIDTH(META_W + 1), .DELAY(EXP_AT)) u_pexp (
    .clk(clk), .din({r_v, r_meta}), .dout({dbg_exp_v, dbg_exp_meta}));
  delay_line #(.WIDTH(META_W + 1), .DELAY(ACC_AT)) u_pacc (
    .clk(clk), .din({r_v, r_meta}), .dout({dbg_acc_v, dbg_acc_meta}));
  logic [EXP_CH*ACT_W-1:0] dbg_exp;
  assign dbg_exp = u_mon.e_q;
  // The contract accumulators as the Monarch output.
  logic [H*MONARCH_ACC_W-1:0] dbg_acc;
  assign dbg_acc = acc;

  always_ff @(posedge clk)
    if (rst_n && q_v !== out_valid)
      $error("bb_half_step %0d: data valid %b but control valid %b", STEP, q_v, out_valid);
`endif

endmodule : bb_half_step
