// int_to_fp32.sv — dequantize one signed-integer vector per round to FP32:
// y = fp32(x) * scale, on DSPFP32 multiply-adds: one per channel (LANES = 0),
// or LANES that take the channels in turn.

(* keep_hierarchy = "yes" *)
module int_to_fp32 import decoder_pkg::*, decoder_params_pkg::*, fp32_pkg::*; #(
  parameter int CH = H,
  parameter int IN_W = ACT_W,              // signed input width, at most 24
  parameter int LANES = 0                  // 0: one DSPFP32 per channel; else LANES in turn
)(
  input  logic                clk,
  input  logic                rst_n,
  input  logic                valid_in,
  input  logic stream_start,
  input  logic [CH*IN_W-1:0] din,
  input  logic [31:0]         scale,    // fp32 dequant scale
  output logic [CH*32-1:0]    dout,     // fp32 (per channel, packed)
  output logic stream_start_out,
  output logic                valid_out
);
  localparam logic [31:0] FP_NEG_ZERO = 32'h8000_0000;   // x*scale + -0 is exact
  localparam int MACC_LATENCY = FP_LAT;

  initial begin
    if (IN_W > 24)
      $error("int_to_fp32: FP32 holds integers exactly only up to 24 bits");
    if (LANES != 0 && CH % LANES != 0)
      $error("int_to_fp32: LANES must divide CH");
  end

  // stage 0: sign, magnitude, and the position of the highest set bit.
  // stage 1: normalize and pack.
  localparam int MW = IN_W;                       // |x| fits IN_W bits
  localparam int PW = $clog2(MW);

  logic [CH-1:0] s0_sign, s0_zero;
  logic [MW-1:0] s0_mag [CH];
  logic [PW-1:0] s0_msb [CH];
  logic v_s0, stream_s0;
  integer c;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      v_s0 <= 1'b0;
      stream_s0 <= 1'b0;
    end else begin
      v_s0 <= valid_in;
      stream_s0 <= valid_in && stream_start;
    end
  end

  for (genvar gc = 0; gc < CH; gc++) begin : g_s0
    logic signed [IN_W-1:0] xi;
    logic [MW-1:0] mag;
    logic [PW-1:0] msb;
    always_comb begin
      xi = din[gc*IN_W +: IN_W];
      mag = xi[IN_W-1] ? MW'(-xi) : MW'(xi);
      msb = '0;
      for (int i = 0; i < MW; i++) if (mag[i]) msb = PW'(i);
    end
    always_ff @(posedge clk) begin
      s0_sign[gc] <= xi[IN_W-1];
      s0_zero[gc] <= xi == '0;
      s0_mag[gc] <= mag;
      s0_msb[gc] <= msb;
    end
  end

  logic [CH*32-1:0] fpx;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE", MAX_FANOUT = 5 *) logic [CH-1:0] vin_s1_word;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic stream_s1;
  logic [23:0] norm;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      vin_s1_word <= '0;
      stream_s1 <= 1'b0;
    end
    else begin
      vin_s1_word <= {CH{v_s0}};
      stream_s1 <= stream_s0;
      for (c = 0; c < CH; c++) begin
        // The leading 1 moves to bit 23; MW <= 24 bits never shift right.
        norm = 24'(s0_mag[c]) << (23 - s0_msb[c]);
        fpx[c*32 +: 32] <= s0_zero[c] ? 32'h0000_0000
                         : {s0_sign[c], 8'(127 + s0_msb[c]), norm[22:0]};
      end
    end
  end

  if (LANES == 0) begin : g_parallel
  // stage 2: the scale multiply, one DSPFP32 per channel
  logic [CH-1:0] vo_ch;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE", MAX_FANOUT = 40 *)
  logic scalar_valid_pipe_q [0:MACC_LATENCY-1];
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *)
  logic stream_pipe_q [0:MACC_LATENCY-1];
  integer pipe_stage;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (pipe_stage = 0; pipe_stage < MACC_LATENCY; pipe_stage++) begin
        scalar_valid_pipe_q[pipe_stage] <= 1'b0;
        stream_pipe_q[pipe_stage] <= 1'b0;
      end
    end else begin
      scalar_valid_pipe_q[0] <= vin_s1_word[0];
      stream_pipe_q[0] <= stream_s1;
      for (pipe_stage = 1; pipe_stage < MACC_LATENCY; pipe_stage++) begin
        scalar_valid_pipe_q[pipe_stage] <= scalar_valid_pipe_q[pipe_stage-1];
        stream_pipe_q[pipe_stage] <= stream_pipe_q[pipe_stage-1];
      end
    end
  end

  for (genvar g = 0; g < CH; g++) begin : g_deq
    fp32_macc_hw u_mul (
      .clk(clk), .rst_n(rst_n), .valid_in(vin_s1_word[g]),
      .a(scale), .b(fpx[g*32 +: 32]), .c(FP_NEG_ZERO),
      .y(dout[g*32 +: 32]), .valid_out(vo_ch[g]));
  end

  assign valid_out = scalar_valid_pipe_q[MACC_LATENCY-1];
  assign stream_start_out = stream_pipe_q[MACC_LATENCY-1];
  end else begin : g_lanes
    // LANES DSPFP32s take the channels in CH / LANES consecutive chunks, with
    // the same multiply on the same operands as g_parallel. Shift registers
    // feed and collect the chunks.
    localparam int CHUNKS = CH / LANES;
    localparam int CW = $clog2(CHUNKS + 1);
    logic [CH*32-1:0] fpx_q;
    (* max_fanout = 64 *) logic active;
    logic stream_q, last_d, stream_d;
    logic [CW-1:0] chunk;
    // Word w loads on its own copy vin_s1_word[w].
    for (genvar w = 0; w < CH; w++) begin : g_word
      always_ff @(posedge clk)
        if (vin_s1_word[w])
          fpx_q[w*32 +: 32] <= fpx[w*32 +: 32];
        else if (active)
          fpx_q[w*32 +: 32] <= (w + LANES < CH) ? fpx_q[((w + LANES) % CH)*32 +: 32] : 32'h0;
    end
    always_ff @(posedge clk) begin
      if (vin_s1_word[0])
        stream_q <= stream_s1;
      if (!rst_n) begin
        active <= 1'b0;
        chunk <= '0;
      end else if (vin_s1_word[0]) begin
        active <= 1'b1;
        chunk <= '0;
      end else if (active) begin
        active <= chunk != CW'(CHUNKS - 1);
        chunk <= chunk + 1'b1;
      end
    end
    logic last_v;
    delay_line #(.WIDTH(1), .DELAY(MACC_LATENCY)) u_chunk
      (.clk(clk), .din(active && chunk == CW'(CHUNKS - 1)), .dout(last_v));
    logic [LANES-1:0] vo_l;
    logic [31:0] y_l [LANES];
    for (genvar j = 0; j < LANES; j++) begin : g_lane
      fp32_macc_hw u_mul (
        .clk(clk), .rst_n(rst_n), .valid_in(active),
        .a(scale), .b(fpx_q[j*32 +: 32]), .c(FP_NEG_ZERO),
        .y(y_l[j]), .valid_out(vo_l[j]));
    end
    logic v_out, s_out;
    always_ff @(posedge clk) begin
      if (vo_l[0]) begin
        dout <= dout >> (LANES*32);
        for (int j = 0; j < LANES; j++)
          dout[((CHUNKS-1)*LANES + j)*32 +: 32] <= y_l[j];
      end
      if (!rst_n) begin
        v_out <= 1'b0;
        s_out <= 1'b0;
      end else begin
        v_out <= vo_l[0] && last_v;
        s_out <= vo_l[0] && last_v && stream_q;
      end
    end
    assign valid_out = v_out;
    assign stream_start_out = s_out;
  end

endmodule : int_to_fp32
