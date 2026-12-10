// shift_requant.sv — power-of-two requant of one accumulator, latency
// SHIFT_REQUANT_LAT (decoder_pkg).
//
//   q = clamp((acc + ADD) >>> SHIFT, LO, 127)
//
// ADD holds the bias and the rounding half 2^(SHIFT-1), so the result rounds
// half up, as the integer datapath does (docs/integer_spec.md). SHIFT = 0 (a ratio of 1, which
// the BB decoder allows) has no rounding half. With RELU, LO = 0; round half up
// maps every negative sum to a value <= 0, so the clamp is also the ReLU.
// With RELU and LEAK_SHIFT > 0 the activation is leaky instead: a negative
// value shifts right by LEAK_SHIFT (floor), and LO = -128.
// Stage 1 adds; stage 2 shifts, which is wiring, and saturates, which checks
// the bits above the INT8 range.

module shift_requant #(
  parameter int ACCW = 24,
  parameter logic signed [31:0] ADD = '0,
  parameter int SHIFT = 1,
  parameter bit RELU = 1'b0,
  parameter int LEAK_SHIFT = 0
)(
  input  logic                   clk,
  input  logic signed [ACCW-1:0] acc,
  output logic signed [7:0]      q
);
  localparam int SW = ACCW + 1;
  localparam int QW = SW - SHIFT;

  initial begin
    if (SHIFT < 0 || SHIFT >= SW) $error("shift_requant: SHIFT out of range");
    if ($signed(ADD) >= (64'sd1 <<< (SW - 1)) || $signed(ADD) < -(64'sd1 <<< (SW - 1)))
      $error("shift_requant: ADD does not fit the sum");
  end

  logic signed [SW-1:0] sum_q;
  always_ff @(posedge clk) sum_q <= SW'(acc) + SW'(ADD);

  // The shifted sum, sign-extended to at least 9 bits: a large SHIFT can
  // leave fewer bits than the INT8 result.
  localparam int XW = (QW > 9) ? QW : 9;
  logic signed [QW-1:0] shifted;
  logic signed [XW-1:0] shifted_x;
  assign shifted = sum_q[SW-1:SHIFT];
  localparam bit LEAKY = RELU && LEAK_SHIFT > 0;
  logic signed [XW-1:0] act;
  assign shifted_x = XW'(shifted);
  assign act = (LEAKY && shifted_x < 0) ? (shifted_x >>> LEAK_SHIFT) : shifted_x;

  always_ff @(posedge clk)
    if (act > 127) q <= 8'sd127;
    else if ((RELU && !LEAKY) ? act < 0 : act < -128) q <= (RELU && !LEAKY) ? 8'sd0 : -8'sd128;
    else q <= act[7:0];

endmodule : shift_requant
