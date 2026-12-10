// decoder_pkg.sv — the code-independent constants and types of the decoder RTL.
//
// Precision:
//   * Activations and residuals are INT8.
//   * Depthwise products are INT8 x INT8.
//   * The Monarch pointwise stage keeps INT8 activations. Only its weights are
//     INT4, and they live inside the generated da4ml cores.
//
// The package holds no shape and no define. The generated decoder_params_pkg
// holds the shape (H, PIX_W, the PARAM_* values) and the constant tables of a
// build. The code packages (surface_pkg, color_pkg, bb_pkg) derive their
// constants from it.
package decoder_pkg;

  // ---- Bit widths -----------------------------------------------------------
  localparam int ACT_W    = 8;                 // INT8 activations
  localparam int W_W      = 8;                 // INT8 depthwise weights
  localparam int ACC_W_DW = 21;                // surface depthwise 27-term sum

  // ---- Requant ---------------------------------------------------------------
  localparam int M_W       = 16;               // requant multiplier (unsigned)
  localparam int SH_W      = 6;                // shift amount
  localparam int REQUANT_LAT = 3;              // requant.sv
  localparam int SHIFT_REQUANT_LAT = 2;        // shift_requant.sv
  localparam int POST_NORM_LAT = 5;            // post_norm.sv

  // ---- Wide requant on one DSP58 (folded_layer) ------------------------------
  // q = clamp((acc * rq + 2^(WIDE_SHIFT-1)) >>> WIDE_SHIFT): an accumulator of
  // up to WIDE_ACC_W bits and an unsigned multiplier of up to WIDE_RQ_W bits.
  localparam int WIDE_SHIFT = 28;
  localparam int WIDE_RQ_W = 26;
  localparam int WIDE_ACC_W = 24;

  // valid_in to valid_out of a folded_layer with K inputs per output and F
  // phases: sequencer and operand registers (2), the last phase (F-1), the
  // cascade (ceil(K/3) + 3), cascade-output and acc registers (2), requant with its product
  // register (REQUANT_LAT + 1), and the output (1).
  function automatic int folded_layer_lat(input int k, input int f);
    return f + (k + 2) / 3 + 8 + REQUANT_LAT;
  endfunction

  // ---- FP32 dot-product chains (fp32_dot_chain) ------------------------------
  // Cell i of a chain is one DSPFP32 (fp32_chain_cell). Its A and B registers
  // sample its operands chain_skew(i) cycles after cell 0 samples its own. A
  // cell takes CELL_LAT cycles from its operands to its sum: the A and B
  // registers, the two-cycle multiplier, and the adder output register.
  // Inside a cascade segment of CHAIN_SEG cells, the sum moves to the next
  // cell over PCOUT -> PCIN in 1 cycle. Between segments, it moves in fabric
  // in SEG_HOP cycles: the fabric register, then the C register of the next
  // cell.
  localparam int CELL_LAT = 4;
  localparam int CHAIN_SEG = 48;
  localparam int SEG_HOP = 3;

  function automatic int chain_skew(input int i);
    return i + (SEG_HOP - 1) * (i / CHAIN_SEG);
  endfunction

  // From the operands of cell 0 to the sum of an n-cell chain.
  function automatic int chain_lat(input int n);
    return chain_skew(n - 1) + CELL_LAT;
  endfunction

  // ---- Types ----------------------------------------------------------------
  typedef logic signed [ACT_W-1:0] act_t;
  typedef logic        [M_W-1:0]   mult_t;
  typedef logic        [SH_W-1:0]  shift_t;

  function automatic int clog2c(input int value);
    int v; int r; v = value-1; r = 0;
    while (v > 0) begin r++; v >>= 1; end
    return (r==0) ? 1 : r;
  endfunction

endpackage : decoder_pkg
