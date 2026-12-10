// fp32_macc_hw.sv — FP32 unfused multiply-add y = a*b + c: the AMD
// Floating-Point Operator IP on the DSPFP32 (FP_DSP_IP), or a simulation model.

module fp32_macc_hw import fp32_pkg::*; (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        valid_in,
  input  logic [31:0] a,
  input  logic [31:0] b,
  input  logic [31:0] c,
  output logic [31:0] y,
  output logic        valid_out
);
  // Every result comes FP_LAT cycles after its operands (fp32_pkg).
  localparam int LATENCY = FP_LAT;
`ifdef FP_DSP_IP
  // AMD Floating-Point Operator IP: unfused multiply-add on the DSPFP32
  // (common.tcl create_fp_ips: C_Latency FP_LAT, no operation channel).
  fp_macc_ip u_ip (
    .aclk                 (clk),
    .s_axis_a_tvalid      (valid_in), .s_axis_a_tdata (a),
    .s_axis_b_tvalid      (valid_in), .s_axis_b_tdata (b),
    .s_axis_c_tvalid      (valid_in), .s_axis_c_tdata (c),
    .m_axis_result_tvalid (valid_out), .m_axis_result_tdata (y)
  );
`elsif SYNTHESIS
  // Synthesis without the IP: a pipelined soft multiply-add (fp32_mul,
  // fp32_add).

  logic [LATENCY-1:0] v;

  always_ff @(posedge clk) if (!rst_n) v <= '0; else v <= {v[LATENCY-2:0], valid_in};
  assign valid_out = v[LATENCY-1];

  logic [31:0] pipe [LATENCY];

  always_ff @(posedge clk) if (valid_in) pipe[0] <= fp32_add(fp32_mul(a, b), c);

  genvar s;

  generate for (s = 1; s < LATENCY; s++) begin : g_pipe
    always_ff @(posedge clk) if (v[s-1]) pipe[s] <= pipe[s-1];
  end endgenerate

  assign y = pipe[LATENCY-1];
`else
`ifndef FP_IP_HOLD
  // Simulation (default): a model of the NonBlocking IP. Every stage advances
  // every cycle, as in the IP: y(t) is the unfused multiply-add (round the product,
  // then the add, both flush-to-zero) of the inputs at t - LATENCY, and
  // valid_out(t) is valid_in(t - LATENCY). The IP has no reset; its valid pipe
  // starts at zero.
  logic [LATENCY-1:0] v = '0;
  logic [31:0] pipe [LATENCY];

  always_ff @(posedge clk) v <= {v[LATENCY-2:0], valid_in};
  assign valid_out = v[LATENCY-1];

  always_ff @(posedge clk) pipe[0] <= fp32_add_exact(fp32_mul_exact(a, b), c);

  genvar s;

  generate for (s = 1; s < LATENCY; s++) begin : g_pipe
    always_ff @(posedge clk) pipe[s] <= pipe[s-1];
  end endgenerate

  assign y = pipe[LATENCY-1];
`else
  // Simulation with FP_IP_HOLD: behavioural IEEE-754 single, UNFUSED — round
  // the product (flush-to-zero), then round the add (flush-to-zero). The pipe
  // advances only on valid, so y holds the last result. The default model
  // above gives the same words and valids wherever a consumer reads y with
  // its valid.
  logic [LATENCY-1:0] v;

  always_ff @(posedge clk) if (!rst_n) v <= '0; else v <= {v[LATENCY-2:0], valid_in};
  assign valid_out = v[LATENCY-1];

  logic [31:0] pipe [LATENCY];

  always_ff @(posedge clk) if (valid_in)
    pipe[0] <= fp32_add_exact(fp32_mul_exact(a, b), c);

  genvar s;

  generate for (s = 1; s < LATENCY; s++) begin : g_pipe
    always_ff @(posedge clk) if (v[s-1]) pipe[s] <= pipe[s-1];
  end endgenerate

  assign y = pipe[LATENCY-1];
  
`endif
`endif
endmodule : fp32_macc_hw
