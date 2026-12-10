// surface_pkg.sv — the constants of the surface decoder RTL.
//
// Every value comes from the generated decoder_params_pkg (PARAM_*), so the
// package needs no define.
package surface_pkg;
  import decoder_pkg::*, decoder_params_pkg::*;

  // ---- Depthwise stencil (3x3x3) -------------------------------------------
  localparam int KT = 3, KH = 3, KW = 3;
  localparam int K_TAPS = KT*KH*KW;            // 27
  localparam int DSP_PER_CH = K_TAPS/3;        // 9 three-lane DSP58 dot products
  localparam int DWIN_W = K_TAPS * ACT_W;      // 216: one channel's 27-tap window
  localparam int DWGT_W = K_TAPS * W_W;        // 216: one channel's 27 weights

  // ---- Spatial grid: code distance d gives a (d+1)x(d+1) grid ---------------
  localparam int TARGET_D = PARAM_CODE_DISTANCE; // code distance
  localparam int GRID_W   = TARGET_D + 1;      // 12 at d = 11
  localparam int V_SITES  = GRID_W * GRID_W;   // 144 sites per round at d = 11
  // Sites per clock of the trunk (P). With P = 2 each word of the trunk
  // stream holds the sites (r, 2c) and (r, 2c+1), and a round of sites takes
  // V_SITES / 2 cycles.
  localparam int SITES_PER_CLK = PARAM_SITES_PER_CLK;
  // Clock cycles per round: V_SITES / SITES_PER_CLK, or more when the FP32
  // tail needs longer (small d).
  localparam int ROUND_CYCLES = PARAM_ROUND_CYCLES;
  // First trunk layer of SLR3 (decoder_top SLR23_LAYER). A value at or after
  // the last layer of the FPGA puts no layer in SLR3.
  localparam int SLR23_FIRST = PARAM_SLR23_LAYER;
  // FP32 tail with the GRU gates folded onto two engines (gru_cell
  // FOLD_GATES), for rounds long enough to take 3*G lane cycles.
  localparam bit GRU_FOLD_GATES = PARAM_GRU_FOLD != 0;
  // Trunk blocks whose depthwise runs in fabric instead of DSP58s
  // (depthwise_conv, depthwise_channel_lut): bit b set for block b.
  localparam longint DW_LUT_MASK = PARAM_DW_LUT_MASK;
  // Channels per site of a DW_LUT_MASK block that run in fabric: channels 0 to
  // DW_LUT_CHANNELS - 1. The others keep the DSP58 form.
  localparam int DW_LUT_CHANNELS = PARAM_DW_LUT_CHANNELS;
  // Straddled trunk layers (decoder_top, conv_layer STRADDLE): bit k set for
  // layer k. Layer k is the first layer of an SLR. Its front (input masks,
  // temporal buffer, window, depthwise, skip FIFO) sits in the SLR before. Its
  // back (Monarch, post-norm) sits in its own SLR. The SLR crossing moves from
  // the layer input to the depthwise output.
  localparam longint STRADDLE_MASK = PARAM_STRADDLE_MASK;
  // Site-straddled trunk layers (conv_layer SITE_SPLIT): bit k set for a
  // straddled layer k (STRADDLE_MASK) whose site-0 back (Monarch, post-norm)
  // stays in the front SLR. Only the backs of sites 1 to P - 1 sit in the
  // layer's own SLR.
  localparam longint SITE_STRADDLE_MASK = PARAM_SITE_STRADDLE_MASK;

  // ---- Check-to-data head -----------------------------------------------------
  // Cycles per data qubit in the head depthwise: the largest F <= 8 that
  // divides H and is below GRID_W / SITES_PER_CLK, the cycles between data
  // qubits. The folded layer reads its input for F + 1 cycles. F = 8 at
  // d >= 9 with one site per clock.
  function automatic int head_fold();
    for (int f = 8; f > 2; f--)
      if (f < GRID_W / SITES_PER_CLK && H % f == 0) return f;
    return 2;
  endfunction
  localparam int HEAD_FOLD = head_fold();

  // ---- Layer latency ----------------------------------------------------------
  // The latency of trunk layer k (conv_layer), from the valid of a site at its
  // input to the valid of that site at the input of the next layer: the
  // stencil (22 cycles and the GRID_W / SITES_PER_CLK cycles that the line
  // buffers look ahead), the Monarch stage (monarch_core_lat of the
  // generated package), the post-norm, and the interlayer pipe. The
  // floorplan checks (cascade/fpga/gen/floorplan.py layer_lat) use the same sum.
  function automatic int layer_lat(input int k);
    return monarch_core_lat(k) + 22 + POST_NORM_LAT + GRID_W / SITES_PER_CLK + PARAM_INTERLAYER_PIPE;
  endfunction

  // The latency of trunk layers 0 to n-1 in sequence.
  function automatic int trunk_lat(input int n);
    int sum = 0;
    for (int k = 0; k < n; k++) sum += layer_lat(k);
    return sum;
  endfunction

  // Site type (X or Z check), a fixed function of the site index.
  typedef enum logic { SITE_X = 1'b0, SITE_Z = 1'b1 } site_type_e;

endpackage : surface_pkg
