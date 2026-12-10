// requant.sv — requant of one accumulator by a fixed shift, round half up,
// saturated to OUT_W bits (to [0, max] with RELU):
//
//   q = clamp((acc * mult + 2^(SHIFT-1)) >>> SHIFT)
//
// Latency REQUANT_LAT + 1:
//   stage 1: prod = acc * mult, then scaled = prod + round
//   stage 2: shifted = scaled >>> SHIFT
//   stage 3: clamp to OUT_W

module requant import decoder_pkg::*; #(
  parameter int ACCW  = ACC_W_DW,
  parameter int OUT_W = ACT_W,
  parameter bit RELU  = 1'b0,          // 1 = clamp to [0, max] (fused ReLU)
  parameter int SHIFT = 0,
  parameter int MULT_W = M_W          // unsigned multiplier bits
)(
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    valid_in,
  input  logic signed [ACCW-1:0]  acc,
  input  logic [MULT_W-1:0]       mult,
  output logic signed [OUT_W-1:0] q,
  output logic                    valid_out
);
  localparam int FW = ACCW + MULT_W + 1;
  localparam logic signed [OUT_W-1: 0] SMAX = (1 <<<(OUT_W -1)) -1; 
  localparam logic signed [OUT_W -1: 0] SMIN = -(1 <<< (OUT_W-1)); 
  // The rounding constant joins the multiply in the DSP.
  localparam logic signed [FW-1:0] ROUND_CONST = (SHIFT > 0) ? (FW'(1) <<< (SHIFT-1)) : '0;

  // ---- stage 1: acc * mult + round ----

  (* use_dsp = "yes" *) logic signed [FW-1:0] scaled_q;
  (* use_dsp = "yes" *) logic signed [FW-1:0] prod_q;
  logic vm, v1;
  always_ff @(posedge clk) begin
    prod_q   <= $signed(acc) * $signed({1'b0, mult});
    scaled_q <= prod_q + ROUND_CONST;
    if (!rst_n) begin vm <= 1'b0; v1 <= 1'b0; end
    else begin vm <= valid_in; v1 <= vm; end
  end

  // ---- stage 2: arithmetic shift ----
  // Only the bits above SHIFT stay; the bits it drops above them are copies
  // of the sign.
  localparam int QW = FW - SHIFT;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic signed [QW-1:0] shifted_q;
  logic v2;

  always_ff @(posedge clk) begin
    shifted_q <= scaled_q[FW-1:SHIFT];
    if (!rst_n) v2 <= 1'b0; else v2 <= v1;
  end

  // ---- stage 3: saturating clamp ----
  logic signed [OUT_W-1:0] qc;

  always_comb begin
    if (RELU) begin
      if (shifted_q < 0) qc = '0;
      else if (shifted_q > SMAX) qc = SMAX;
      else qc = shifted_q[OUT_W-1:0];
    end else begin
      if (shifted_q > SMAX) qc = SMAX;
      else if (shifted_q < SMIN) qc = SMIN;
      else qc = shifted_q[OUT_W-1:0];
    end

  end

  always_ff @(posedge clk) begin
    q <= qc;
    if (!rst_n) valid_out <= 1'b0; else valid_out <= v2;
  end

endmodule : requant
