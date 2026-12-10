// asic_dot3_const.sv: the behavioral dsp58_dot3 with constant weights, for
// the constant-weight ASIC port (port.sh, CASCADE_CONST_WEIGHTS=1). The stage
// registers the one-bit site-type select (sel_r), and the multiply uses the
// constant word WX or WZ. The latency and every result are those of
// dsp58_dot3: a_r and sel_r, then m_r, then pcout.
//
// ASIC_PIPE (CASCADE_PIPE=1) registers the three products before their sum,
// so the results come one clock later.
module asic_dot3_const import decoder_pkg::*; #(
  parameter bit USE_PCIN  = 1'b1,
  parameter logic [3*W_W-1:0] WX = '0,   // 3 packed INT8 weights, X sites
  parameter logic [3*W_W-1:0] WZ = '0    // 3 packed INT8 weights, Z sites
)(
  input  logic                   clk,
  input  logic                   ce,
  input  logic [3*ACT_W-1:0]     a,        // 3 packed INT8 activations
  input  logic                   sel,      // 1: Z weights, 0: X weights
  input  logic signed [57:0]     pcin,
  output logic signed [57:0]     pcout
);
  logic [3*ACT_W-1:0] a_r;
  logic sel_r;
  logic signed [57:0] m_r;
`ifdef ASIC_PIPE
  logic signed [15:0] p_r [3];             // INT8 x INT8 products

  always_ff @(posedge clk) if (ce) begin
    a_r <= a;
    sel_r <= sel;
    for (int i = 0; i < 3; i++)
      p_r[i] <= sel_r ? $signed(a_r[i*ACT_W +: ACT_W]) * $signed(WZ[i*W_W +: W_W])
                      : $signed(a_r[i*ACT_W +: ACT_W]) * $signed(WX[i*W_W +: W_W]);
    m_r <= 58'(p_r[0]) + 58'(p_r[1]) + 58'(p_r[2]);
    if (USE_PCIN) pcout <= pcin + m_r;
    else          pcout <= m_r;
  end
`else
  logic signed [57:0] m_x, m_z;

  always_comb begin
    m_x = $signed(a_r[0*ACT_W +: ACT_W]) * $signed(WX[0*W_W +: W_W])
        + $signed(a_r[1*ACT_W +: ACT_W]) * $signed(WX[1*W_W +: W_W])
        + $signed(a_r[2*ACT_W +: ACT_W]) * $signed(WX[2*W_W +: W_W]);
    m_z = $signed(a_r[0*ACT_W +: ACT_W]) * $signed(WZ[0*W_W +: W_W])
        + $signed(a_r[1*ACT_W +: ACT_W]) * $signed(WZ[1*W_W +: W_W])
        + $signed(a_r[2*ACT_W +: ACT_W]) * $signed(WZ[2*W_W +: W_W]);
  end

  always_ff @(posedge clk) if (ce) begin
    a_r <= a;
    sel_r <= sel;
    m_r <= sel_r ? m_z : m_x;
    if (USE_PCIN) pcout <= pcin + m_r;
    else          pcout <= m_r;
  end
`endif
endmodule : asic_dot3_const
