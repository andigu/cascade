// fp32_chain_vec.sv — the shared vector operand of fp32_dot_chain engines.
//
// Each engine reads the same vector v for one window of CPL rows. Cell i
// samples its rows chain_skew(i) cycles after cell 0, so its B register
// must load v[i] on cycle L + chain_skew(i), where L is the cycle of ld.
//
// The contract on the input: ld is set on cycle L, and v holds its value on
// cycles L .. L + CPL - 1. The next ld comes CPL cycles later or more.
//
// Copy j of v loads from copy j-1 on cycle L + j CPL - 1, and so holds the
// vector on cycles L + j CPL .. L + (j+1) CPL - 1. Copy 0 is v. Cell i
// reads copy chain_skew(i) / CPL, which holds on its load cycle. Copy j
// keeps only the entries that some cell reads from copy j or later.
//
// Outputs: src[i] and ce[i] go to the b and b_ce inputs of cell i of each
// engine.

module fp32_chain_vec import decoder_pkg::*; #(
  parameter int N = 32,
  parameter int CPL = 12
)(
  input  logic            clk,
  input  logic            rst_n,
  input  logic            ld,
  input  logic [N*32-1:0] v,
  output logic [N*32-1:0] src,
  output logic [N-1:0]    ce
);
  localparam int D = chain_skew(N - 1);
  localparam int NJ = D / CPL + 1;

  // lds[k] is ld delayed by k cycles.
  (* SHREG_EXTRACT = "NO" *) logic [D:1] ld_q;
  logic [D:0] lds;
  assign lds = {ld_q, ld};
  always_ff @(posedge clk)
    if (!rst_n) ld_q <= '0; else ld_q <= lds[D-1:0];

  // copy[j][i]: entry i of copy j, j >= 1. Entries no cell reads stay unused.
  logic [31:0] copy [NJ][N];
  for (genvar j = 1; j < NJ; j++) begin : g_copy
    always_ff @(posedge clk)
      if (lds[j * CPL - 1])
        for (int i = 0; i < N; i++)
          if (chain_skew(i) / CPL >= j)
            copy[j][i] <= j == 1 ? v[i*32 +: 32] : copy[j-1][i];
  end

  for (genvar i = 0; i < N; i++) begin : g_out
    localparam int J = chain_skew(i) / CPL;
    if (J == 0) begin : g_v
      assign src[i*32 +: 32] = v[i*32 +: 32];
    end else begin : g_c
      assign src[i*32 +: 32] = copy[J][i];
    end
    assign ce[i] = lds[chain_skew(i)];
  end

endmodule : fp32_chain_vec
