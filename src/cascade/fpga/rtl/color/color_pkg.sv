// color_pkg.sv — the pipeline latencies of the color decoder RTL.
//
// One trunk site takes COLOR_II cycles (decoder_params_pkg). The latency of
// trunk layer k, layer_lat(k), is the sum of these stages, from the valid of
// input position e of round t+1 to the valid of output position e of round t
// (color_layer):
//
//   READ_LAG       the read of e waits for its last neighbour e + L
//   FRAME_READ_LAT the frame memory read (frame_mem)
//   1              the window register (bank masks)
//   DW_SERIAL_LAT  the channel-serial depthwise, from the first slice to the
//                  collected vector (color_dw_serial)
//   serial_lat(k)  the serial Monarch stage of layer k (monarch SERIAL 1)
//   POST_NORM_LAT  the post-norm residual stage (post_norm)
//
// Each layer has its own latency: the Monarch cores of the layers differ in
// latency, and no layer pads to another's.
package color_pkg;
  import decoder_pkg::*, decoder_params_pkg::*;

  localparam int II = COLOR_II;
  // The width of a slice index. At II = 1 the index is one bit and stays 0.
  localparam int SLICE_W = (II > 1) ? $clog2(II) : 1;
  // The read addresses of e enter the memory one cycle after the first write
  // input of e + L, which comes 3 cycles after it (color_layer), 2 at II = 1.
  localparam int READ_LAG = II * COLOR_BANDWIDTH + ((II > 1) ? 4 : 3);
  // The frame memory read (frame_mem): block RAM, or LUT RAM at II = 1.
  localparam int FRAME_READ_LAT = (II == 1) ? 2 : 4;
  // The depthwise cascade (color_dw_serial): the input register, the DSP58
  // column with its table register, the requant, the slice select (none at
  // II = 1), then the slices after the first and the collect register.
  localparam int DW_CASCADE_LAT = COLOR_DW_TAPS / 3 + ((II > 1) ? 8 : 7);
  localparam int DW_SERIAL_LAT = DW_CASCADE_LAT + (II - 1) + 1;
  // The serial Monarch stage of layer k (monarch SERIAL 1): per core the
  // input register and capture, II slices, the slice register, the core, and
  // the accumulator (at II = 1 only the slice register, the core, and the
  // accumulator); the expand requant between the cores.
  localparam int CORE_OVH = (II == 1) ? 2 : II + 3;
  function automatic int serial_lat(input int k);
    return color_expand_core_lat(k) + color_contract_core_lat(k) + 2 * CORE_OVH + SHIFT_REQUANT_LAT;
  endfunction

  // The latency of trunk layer k (color_layer).
  function automatic int layer_lat(input int k);
    return READ_LAG + FRAME_READ_LAT + 1 + DW_SERIAL_LAT + serial_lat(k) + POST_NORM_LAT;
  endfunction

  // The latency of trunk layers 0 to n-1 in sequence.
  function automatic int trunk_lat(input int n);
    int sum = 0;
    for (int k = 0; k < n; k++) sum += layer_lat(k);
    return sum;
  endfunction
endpackage : color_pkg
