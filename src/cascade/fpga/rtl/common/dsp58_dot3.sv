// dsp58_dot3.sv — one DSP58 in INT8 mode: pcout = pcin + a . b over three
// packed INT8 pairs (USE_PCIN 0: the dot product alone). USE_PCOUT 1 drives
// pcout from the PCOUT cascade, 0 from P. Latency 3 (A/B, M, P registers).
module dsp58_dot3 import decoder_pkg::*; #(
  parameter bit USE_PCIN  = 1'b1,
  parameter bit USE_PCOUT = 1'b1
)(
  input  logic                   clk,
  input  logic                   ce,
  input  logic [3*ACT_W-1:0]     a,        // 3 packed INT8 activations
  input  logic [3*W_W-1:0]       b,        // 3 packed INT8 weights
  input  logic signed [57:0]      pcin,     // physical PCOUT -> PCIN cascade
  output logic signed [57:0]      pcout     // pcin + a dot b
);

`ifdef SYNTHESIS
  // INT8 mode consumes three signed 9-bit A lanes and three signed 8-bit B
  // lanes. The first cascade stage selects only the multiplier; later stages
  // add the dedicated PCIN cascade input.
  localparam logic [8:0] DOT3_OPMODE = USE_PCIN ? 9'b000010101
                                                : 9'b000000101;
  wire [26:0] a_dsp = {
    a[2*ACT_W + ACT_W-1], a[2*ACT_W +: ACT_W],
    a[1*ACT_W + ACT_W-1], a[1*ACT_W +: ACT_W],
    a[0*ACT_W + ACT_W-1], a[0*ACT_W +: ACT_W]
  };
  wire [23:0] b_dsp = b;
  wire signed [57:0] p_fabric;
  wire signed [57:0] p_cascade;

  // PCOUT is a dedicated cascade wire and can only feed an adjacent DSP58's
  // PCIN. Select the normal P output when the result leaves the DSP column.
  if (USE_PCOUT) begin : g_cascade_out
    assign pcout = p_cascade;
  end else begin : g_fabric_out
    assign pcout = p_fabric;
  end

  DSP58 #(
    .AMULTSEL("A"), .A_INPUT("DIRECT"),
    .BMULTSEL("B"), .B_INPUT("DIRECT"),
    .DSP_MODE("INT8"), .PREADDINSEL("A"),
    .USE_MULT("MULTIPLY"), .USE_SIMD("ONE58"),
    .USE_WIDEXOR("FALSE"), .XORSIMD("XOR24_34_58_116"),
    .ACASCREG(1), .AREG(1),
    .BCASCREG(1), .BREG(1),
    .ADREG(0), .ALUMODEREG(0),
    .CARRYINREG(0), .CARRYINSELREG(0), .CREG(0), .DREG(0),
    .INMODEREG(0), .MREG(1), .OPMODEREG(0), .PREG(1),
    .RESET_MODE("SYNC")
  ) u_prim (
    .P(p_fabric), .PCOUT(p_cascade),
    .ACIN(34'b0), .BCIN(24'b0),
    .CARRYCASCIN(1'b0), .MULTSIGNIN(1'b0), .PCIN(pcin),
    .ALUMODE(4'b0000), .CARRYINSEL(3'b000), .CLK(clk),
    .INMODE(5'b00000), .NEGATE(3'b000), .OPMODE(DOT3_OPMODE),
    .A({7'h7f, a_dsp}), .B(b_dsp), .C(58'b0),
    .CARRYIN(1'b0), .D(27'b0),
    .ASYNC_RST(1'b0),
    .CEA1(1'b0), .CEA2(ce), .CEAD(1'b0), .CEALUMODE(1'b1),
    .CEB1(1'b0), .CEB2(ce), .CEC(1'b0), .CECARRYIN(1'b0),
    .CECTRL(1'b1), .CED(1'b0), .CEINMODE(1'b1), .CEM(ce), .CEP(ce),
    .RSTA(1'b0), .RSTALLCARRYIN(1'b0), .RSTALUMODE(1'b0),
    .RSTB(1'b0), .RSTC(1'b0), .RSTCTRL(1'b0), .RSTD(1'b0),
    .RSTINMODE(1'b0), .RSTM(1'b0), .RSTP(1'b0)
  );
`else
  logic [3*ACT_W-1:0] a_r;
  logic [3*W_W-1:0] b_r;
  logic signed [57:0] m_r;

  always_ff @(posedge clk) if (ce) begin
    a_r <= a;
    b_r <= b;
    m_r <= $signed(a_r[0*ACT_W +: ACT_W]) * $signed(b_r[0*W_W +: W_W])
         + $signed(a_r[1*ACT_W +: ACT_W]) * $signed(b_r[1*W_W +: W_W])
         + $signed(a_r[2*ACT_W +: ACT_W]) * $signed(b_r[2*W_W +: W_W]);
    if (USE_PCIN) pcout <= pcin + m_r; // PREG: pcin live into the ALU
    else          pcout <= m_r;        // first stage: multiplier only
  end
`endif
endmodule : dsp58_dot3
