// color_dw_serial.sv — the channel-serial trunk depthwise of one color layer.
//
//   per cascade p (dw_channel): systolic_skew -> 7 DSP58 INT8 dot3 stages
//   -> shift requant -> collect the COLOR_II channels of the site into one vector
//
// A site enters as COLOR_II slices on consecutive cycles. Slice s carries the
// 21 words of channels s*P .. s*P + P - 1, P = COLOR_SLICE_CH, and cascade p
// computes channel s*P + p. Input i of a cascade is frame slot i / 7, bank
// i % 7 (color_layer, "Frame banks"). The weight set ws = 3 colour + wslot of
// the site maps input (slot q, bank b) to tap j = color_bank_tap((b - colour)
// mod 7) at time tap (wslot - q) mod 3, so each DSP58 reads its three weights
// from a table of 21 sets x COLOR_II slices. Group g of three inputs, and its
// table index, is delayed g cycles to meet the partial sum on its PCIN.
//
// The depthwise requant is a rounding shift that differs per channel: each
// cascade keeps one shift_requant per slice and takes the one of its slice.
// dout holds the site's C channels from valid_out until the next site.
// Latency: DW_SERIAL_LAT (color_pkg) from the first slice to valid_out.

(* keep_hierarchy = "yes" *)
module color_dw_serial import decoder_pkg::*, decoder_params_pkg::*, color_pkg::*; #(
  parameter int BLOCK_IDX = 0
)(
  input  logic                                 clk,
  input  logic                                 rst_n,
  input  logic                                 valid_in,   // each slice of a site
  input  logic [SLICE_W-1:0]                   slice,
  input  logic [4:0]                           wset,
  // Cascade p, input i at [(p*COLOR_DW_TAPS + i)*8 +: 8].
  input  logic [COLOR_SLICE_CH*COLOR_DW_TAPS*8-1:0] window,
  output logic [PIX_W-1:0]                     dout,
  output logic                                 valid_out
);
  localparam int P = COLOR_SLICE_CH;
  localparam int NG = COLOR_DW_TAPS / 3;       // 7 DSP58s, three INT8 taps each
  localparam int GW = 3 * ACT_W;
  localparam int ACCW = COLOR_DW_ACC_W;
  localparam int NB = COLOR_BANKS;
  localparam int SLW = SLICE_W;
  localparam int NSEL = 3 * NB * COLOR_II;     // weight sets x slices
  localparam int SELW = $clog2(NSEL);
  localparam int KW = COLOR_DW_TAPS * 8;

  initial begin
    if (COLOR_DW_TAPS != 3 * NB) $error("color_dw_serial: a window is 3 slots of COLOR_BANKS words");
    if (H != P * COLOR_II) $error("color_dw_serial: COLOR_II slices must hold the channels");
  end

  // The weights of group g of cascade p under each (weight set, slice).
  function automatic logic [NSEL*GW-1:0] group_rom(input int p, input int g);
    logic [NSEL*GW-1:0] rom = '0;
    for (int s = 0; s < 3 * NB; s++)
      for (int sl = 0; sl < COLOR_II; sl++) begin
        logic [KW-1:0] kernel;
        kernel = color_dw_kernel(BLOCK_IDX, sl * P + p);
        for (int t = 0; t < 3; t++) begin
          int i, q, b, kt, j;
          i = 3*g + t;
          q = i / NB;
          b = i % NB;
          kt = ((s % 3) - q + 3) % 3;
          j = color_bank_tap((b - s / 3 + NB) % NB);
          rom[((s*COLOR_II + sl)*3 + t)*8 +: 8] = kernel[(kt*NB + j)*8 +: 8];
        end
      end
    return rom;
  endfunction

  // Slice, valid, and last slice of each stage after the input register:
  // stage k is k cycles after it.
  localparam int SIDE = NG + 8;
  logic [SLW-1:0] sl_pipe [SIDE];
  (* shreg_extract = "no" *) logic [SIDE-1:0] v_pipe;
  always_ff @(posedge clk) begin
    sl_pipe[0] <= slice;
    for (int k = 1; k < SIDE; k++) sl_pipe[k] <= sl_pipe[k-1];
    if (!rst_n) v_pipe <= '0;
    else v_pipe <= {v_pipe[SIDE-2:0], valid_in};
  end

  // The table of cascade p: group g, set (weight set, slice) at
  // [(g*NSEL + s)*24 +: 24].
  function automatic logic [NG*NSEL*GW-1:0] cascade_table(input int p);
    logic [NG*NSEL*GW-1:0] t;
    for (int g = 0; g < NG; g++) t[g*NSEL*GW +: NSEL*GW] = group_rom(p, g);
    return t;
  endfunction

  // The requant shift of channel slice*P + p, per slice.
  function automatic logic [COLOR_II*8-1:0] cascade_shifts(input int p);
    logic [COLOR_II*8-1:0] r;
    for (int sl = 0; sl < COLOR_II; sl++) r[sl*8 +: 8] = 8'(decoder_dw_shift(BLOCK_IDX, sl * P + p));
    return r;
  endfunction

  // The table index of this cycle's slice; each cascade registers its copy.
  logic [SELW-1:0] sel;
  assign sel = SELW'(int'(wset) * COLOR_II + int'(slice));

  logic [P*ACT_W-1:0] q_slice;                  // this cycle's channels, one per cascade
  for (genvar p = 0; p < P; p++) begin : g_casc
    // The table index of the cascade, registered beside the input register of
    // u_ch (MAX_FANOUT).
    (* KEEP = "TRUE", MAX_FANOUT = 16 *) logic [SELW-1:0] sel_q;
    always_ff @(posedge clk) sel_q <= sel;
    // At COLOR_II > 1 the slice select takes the slice of the accumulator.
    dw_channel #(
      .NG(NG), .ACCW(ACCW), .W_MODE(1), .NSEL(NSEL), .SELW(SELW), .TABLE(cascade_table(p)),
      .IN_REG(1'b1), .A_KEEP(1'b1),
      .NRQ(COLOR_II), .SLW(SLW), .RQ_SHIFTS(cascade_shifts(p)), .PAD(0)
    ) u_ch (
      .clk(clk), .rst_n(rst_n), .valid_in(1'b0), .x(window[p*KW +: KW]), .weights('0),
      .sel(sel_q), .slice_late(sl_pipe[SIDE-2]), .dout(q_slice[p*ACT_W +: ACT_W]), .valid_out());
  end

  // Collect the slices of a site. q_slice holds slice sl_pipe[LAST].
  localparam int LAST = (COLOR_II > 1) ? SIDE - 1 : SIDE - 2;
  always_ff @(posedge clk) begin
    if (v_pipe[LAST])
      dout[int'(sl_pipe[LAST])*P*ACT_W +: P*ACT_W] <= q_slice;
    if (!rst_n) valid_out <= 1'b0;
    else valid_out <= v_pipe[LAST] && sl_pipe[LAST] == SLW'(COLOR_II - 1);
  end

endmodule : color_dw_serial
