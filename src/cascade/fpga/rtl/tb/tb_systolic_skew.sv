// tb_systolic_skew.sv — exhaustive TB for triangular input skew.
// group i of the output must equal group i of the input delayed by i cycles.
// Reference: a packed bus history (dhist[d] = full din bus d cycles ago).
// Checks groups g=1..N-1 (g=0 is a 0-delay passthrough by definition).
`timescale 1ns/1ps
module tb_systolic_skew;
  import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*;
  localparam int NG = DSP_PER_CH, GW = 3*ACT_W, NVEC = 300;

  logic clk = 0; always #5 clk = ~clk;
  logic ce = 1;
  logic [NG*GW-1:0] din, dout;

  systolic_skew #(.N_GROUPS(NG), .GROUP_W(GW)) dut (.clk(clk), .ce(ce), .din(din), .dout(dout));

  logic [NG*GW-1:0] dhist [NG+1];   // dhist[d] = din bus d cycles ago
  int errors = 0, checks = 0, cyc = 0;

  always @(posedge clk) begin
    int g; logic [GW-1:0] exp;
    // compare using PRE-edge history/dout (before this edge's shift)
    // dhist[d] holds din delayed (d+1) at the compare point, so "group g
    // delayed g cycles" is dhist[g-1] (NOT dhist[g] — that would be g+1).
    if (cyc > NG) begin
      for (g = 1; g < NG; g++) begin
        exp = dhist[g-1][g*GW +: GW];
        checks++;
        if (dout[g*GW +: GW] !== exp) errors++;
      end
    end
    // shift history (NBA)
    for (g = NG; g >= 1; g--) dhist[g] <= dhist[g-1];
    dhist[0] <= din;
    cyc <= cyc + 1;
  end

  initial begin
    int i, g;
    din = 0; for (i = 0; i <= NG; i++) dhist[i] = '0;
    repeat (2) @(negedge clk);
    for (i = 0; i < NVEC; i++) begin
      for (g = 0; g < NG; g++) din[g*GW +: GW] = $random;
      @(negedge clk);
    end
    repeat (NG+2) @(negedge clk);
    if (errors == 0 && checks > 0)
      $display("TB tb_systolic_skew: PASS (%0d checks)", checks);
    else
      $display("TB tb_systolic_skew: FAIL (errors=%0d checks=%0d)", errors, checks);
    $finish;
  end
endmodule
