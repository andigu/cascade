// systolic_skew.sv — the input skew of a DSP cascade: tap group i is delayed
// i cycles (i = 0 .. N_GROUPS-1), so the data of each DSP meets the partial
// sum on its PCIN. The registers have no reset.
module systolic_skew import decoder_pkg::*; #(
  parameter int N_GROUPS = 9,              // tap groups
  parameter int GROUP_W  = 3*ACT_W         // 24 (3 taps × INT8)
)(
  input  logic                          clk,
  input  logic                          ce,
  input  logic [N_GROUPS*GROUP_W-1:0]   din,    // 9 tap-groups, unskewed
  output logic [N_GROUPS*GROUP_W-1:0]   dout    // group i delayed i cycles
);

  genvar g; 
  
  for (g = 0; g < N_GROUPS; g++) begin: grp

    if (g == 0) begin: g_pass
      assign dout[0 +: GROUP_W] = din[0 +: GROUP_W]; //0 delay 
    end else begin: g_delay 
      logic [GROUP_W-1: 0] sr [g]; 
      integer k; 
      always_ff @(posedge clk) if (ce) begin 
        sr[0] <= din[g*GROUP_W +: GROUP_W]; 
        for (k = 1; k < g; k ++) sr[k] <= sr[k-1]; 
      end 
      assign dout[g*GROUP_W +: GROUP_W] = sr[g-1]; //g delay 
    end 
  end 
endmodule : systolic_skew
