// bb_pkg.sv — stream format and stage latencies of the BB decoder RTL.
//
// A stream carries one site per valid cycle. The sites of one frame arrive
// in order 0..BB_S-1, one per clock. Frames may have gaps between them.
// Each site also carries the frame's meta word:
//
//   first  the frame is the first frame of a shot
//   pad    the frame lies outside the shot (a flush frame)
//   tag    the frame counter of the block input frame that the d2c
//          half-step adds as its skip (set by the c2d half-step)
//
// Every latency below is in clock cycles from a module's input to its
// registered output. The modules check their own valid chains against them.
//
// The generated decoder_params_pkg holds the shape (H, PIX_W, EXP_CH) and the
// constant tables; decoder_pkg holds ACT_W and SHIFT_REQUANT_LAT.
package bb_pkg;
  import decoder_pkg::*;
  import decoder_params_pkg::*;

  localparam int META_W = 10;           // {tag[7:0], pad, first}
  localparam int TAG_W = 8;
  localparam int SITE_W = $clog2(BB_S);

  function automatic logic [META_W-1:0] meta(input logic first, input logic pad,
                                              input logic [TAG_W-1:0] tag);
    return {tag, pad, first};
  endfunction

  // Depthwise: 12 taps on 4 DSP58 dot3 stages, then the requant: a rounding
  // shift (SHIFT_REQUANT_LAT) and BB_DW_PAD fabric registers before the
  // Monarch input (dw_channel PAD; the generator sets BB_DW_PAD per build).
  localparam int DW_GROUPS = 4;
  // operand register (1) + cascade (DW_GROUPS + 2) + acc register (1) +
  // requant + pad.
  localparam int DW_LAT = 1 + DW_GROUPS + 2 + 1 + SHIFT_REQUANT_LAT + BB_DW_PAD;

  // The weight table of the depthwise of one channel (dw_channel TABLE): set
  // s = {mask_new, mask_old, tau, r} of group g at [(g*32 + s)*24 +: 24].
  // Group g takes time tap g / 2 (0: the newer frame) and banks 3 (g % 2) ..
  // 3 (g % 2) + 2; lane k is the weight of bank 3 (g % 2) + k for target type
  // tau and residue r. The mask of the group's frame, or r = 3, gives zeros.
  localparam int DW_KB = 2 * 3 * 2 * BB_BANKS * 8;   // bits of bb_dw_kernel
  function automatic logic [DW_GROUPS*32*24-1:0] bb_dw_table(input int step, input int ch);
    logic [DW_KB-1:0] kernel;
    logic [DW_GROUPS*32*24-1:0] t;
    kernel = bb_dw_kernel(step, ch);
    t = '0;
    for (int g = 0; g < DW_GROUPS; g++)
      for (int s = 0; s < 32; s++) begin
        int tau, r;
        bit mask;
        mask = (g < 2) ? s[4] : s[3];
        tau = (s >> 2) & 1;
        r = s & 3;
        if (!mask && r < 3)
          t[(g*32 + s)*24 +: 24] = kernel[((((tau*3 + r)*2 + g/2)*BB_BANKS + 3*(g % 2))*8) +: 24];
      end
    return t;
  endfunction

  // Monarch of step i: expand core, leaky requant, contract core.
  function automatic int monarch_lat(input int step);
    return monarch_expand_lat(step) + SHIFT_REQUANT_LAT + monarch_contract_lat(step);
  endfunction

  localparam int BB_POST_NORM_LAT = 6;

  // Emission front end: read ROM (1), its second register (1), and the bank
  // read (2: the block RAM read and its output register).
  localparam int FRONT_LAT = 4;

  // From the emission counter to the stage output.
  function automatic int c2d_lat(input int step);
    return FRONT_LAT + DW_LAT + monarch_lat(step) + SHIFT_REQUANT_LAT;
  endfunction

  function automatic int d2c_lat(input int step);
    return FRONT_LAT + DW_LAT + monarch_lat(step) + BB_POST_NORM_LAT;
  endfunction

endpackage : bb_pkg
