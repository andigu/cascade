// fp32_chain_cell.sv — one cell of an FP32 dot-product chain on one DSPFP32.
//
//   p = fl(fl(a * b) + s)
//
// The cell rounds the product, then the sum, to nearest even (unfused), and
// flushes subnormal results to signed zero (AM004, Chapter 6: "Both M and P
// are rounded"; "Subnormals"). The adder input P0 is the product M
// (FPOPMODE[1:0] = 01). The adder input P1 is s (AM004, Table 23):
//
//   USE_C = 0  s = PCIN, the PCOUT of the previous cell (FPOPMODE[4:2] = 111)
//   USE_C = 1  s = C after CREG registers (FPOPMODE[4:2] = 110)
//
// Registers: A (AREG 1), B (FPBREG 1, enable b_ce), the two multiplier
// stages (FPMPIPEREG, FPM_PREG), and the adder output (FPA_PREG). Operands
// sampled on cycle t give p on cycle t + CELL_LAT (decoder_pkg). PCIN, or C after
// its CREG registers, enters the adder on cycle t + CELL_LAT - 1.
// b_ce loads B; B then holds while a takes a new value every cycle.
// PCOUT carries the adder output (PCOUTSEL = FPA).

module fp32_chain_cell import fp32_pkg::*; #(
  parameter bit USE_C = 1'b0,
  parameter int CREG = 3
)(
  input  logic        clk,
  input  logic [31:0] a,
  input  logic [31:0] b,
  input  logic        b_ce,
  input  logic [31:0] c,
  input  logic [31:0] pcin,
  output logic [31:0] p,
  output logic [31:0] pcout
);
`ifdef SYNTHESIS
  localparam logic [6:0] OPMODE = {2'b00, USE_C ? 3'b110 : 3'b111, 2'b01};
  DSPFP32 #(
    .A_FPTYPE("B32"), .A_INPUT("DIRECT"), .BCASCSEL("B"), .B_D_FPTYPE("B32"),
    .B_INPUT("DIRECT"), .PCOUTSEL("FPA"), .USE_MULT("MULTIPLY"),
    .ACASCREG(1), .AREG(1), .FPA_PREG(1), .FPBREG(1), .FPCREG(USE_C ? CREG : 0),
    .FPDREG(0), .FPMPIPEREG(1), .FPM_PREG(1), .FPOPMREG(0), .INMODEREG(0),
    .RESET_MODE("SYNC")
  ) u_dsp (
    .ACOUT_EXP(), .ACOUT_MAN(), .ACOUT_SIGN(),
    .BCOUT_EXP(), .BCOUT_MAN(), .BCOUT_SIGN(),
    .PCOUT(pcout),
    .FPA_INVALID(), .FPA_OUT(p), .FPA_OVERFLOW(), .FPA_UNDERFLOW(),
    .FPM_INVALID(), .FPM_OUT(), .FPM_OVERFLOW(), .FPM_UNDERFLOW(),
    .ACIN_EXP(8'b0), .ACIN_MAN(23'b0), .ACIN_SIGN(1'b0),
    .BCIN_EXP(8'b0), .BCIN_MAN(23'b0), .BCIN_SIGN(1'b0),
    .PCIN(USE_C ? 32'b0 : pcin),
    .CLK(clk), .FPINMODE(1'b1), .FPOPMODE(OPMODE),
    .A_EXP(a[30:23]), .A_MAN(a[22:0]), .A_SIGN(a[31]),
    .B_EXP(b[30:23]), .B_MAN(b[22:0]), .B_SIGN(b[31]),
    .C(USE_C ? c : 32'b0),
    .D_EXP(8'b0), .D_MAN(23'b0), .D_SIGN(1'b0),
    .ASYNC_RST(1'b0),
    .CEA1(1'b1), .CEA2(1'b1), .CEB(b_ce), .CEC(USE_C), .CED(1'b0),
    .CEFPA(1'b1), .CEFPINMODE(1'b0), .CEFPM(1'b1), .CEFPMPIPE(1'b1), .CEFPOPMODE(1'b0),
    .RSTA(1'b0), .RSTB(1'b0), .RSTC(1'b0), .RSTD(1'b0), .RSTFPA(1'b0),
    .RSTFPINMODE(1'b0), .RSTFPM(1'b0), .RSTFPMPIPE(1'b0), .RSTFPOPMODE(1'b0)
  );
`else
  logic [31:0] a_r, b_r, m1, m2, s;
  logic [31:0] c_r [CREG+1];
  assign c_r[0] = c;
  for (genvar k = 1; k <= CREG; k++) begin : g_creg
    always_ff @(posedge clk) c_r[k] <= c_r[k-1];
  end
  assign s = USE_C ? c_r[CREG] : pcin;
  always_ff @(posedge clk) begin
    a_r <= a;
    if (b_ce) b_r <= b;
    m1 <= fp32_mul_exact(a_r, b_r);
    m2 <= m1;
    p <= fp32_add_exact(m2, s);
  end
  assign pcout = p;
`endif
endmodule : fp32_chain_cell
