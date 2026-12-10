// depthwise_channel_lut.sv — one depthwise channel in fabric logic, with no
// DSP58. It computes the same INT8 result as dw_channel.sv (port weights, PAD 1), with the
// same latency, so a layer can use either form (surface_pkg DW_LUT_MASK).
//
//   ingress:     the window register (t + 1), then a second window register
//                and 27 site-type copies, one per tap (t + 2)
//   tap product: two 5-input tables per tap, {site type, activation nibble}
//                -> nibble x weight, for the X and Z kernels (compile-time
//                constants), registered (t + 3); then hi << 4 + lo (t + 4)
//   adder tree:  27 products -> 1 sum in ceil(log2(27)) = 5 registered levels
//   padding:     registers that give acc_rq the latency of dw_channel's acc_q
//   requant:     the same rounding shift and output register as dw_channel
//
// Each register stage has one table LUT or one adder (LUT + carry) before it.
// The sum stays exact: a level-l partial sum of 2^l products of at most 2^14
// fits 16 + l signed bits, and the 27-term sum fits ACC_W_DW = 21.
(* keep_hierarchy = "yes", use_dsp = "no" *)
module depthwise_channel_lut import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int ACCW = ACC_W_DW,
  parameter int RQ_SHIFT = 7,              // q = clamp((acc + 2^(RQ_SHIFT-1)) >>> RQ_SHIFT)
  parameter logic [DWGT_W-1:0] W_X = '0,  // X-site kernel, tap t = bits [8t +: 8]
  parameter logic [DWGT_W-1:0] W_Z = '0   // Z-site kernel
)(
  input  logic                clk,
  input  logic                rst_n,
  input  logic                valid_in,  // with window, cycle t
  input  logic [DWIN_W-1:0]   window,    // 27 INT8 taps, cycle t
  input  logic                site_z,    // 1: Z kernel; cycle t + 1 (registered upstream)
  output act_t                dout,      // INT8, cycle t + 16 as dw_channel
  output logic                valid_out
);
  localparam int NT = K_TAPS;              // 27
  localparam int PW = 2 * ACT_W;           // 16-bit tap product
  localparam int TW = 12;                  // nibble x INT8 table entry
  localparam int NLEV = $clog2(NT);        // 5 adder levels
  // dw_channel: acc_q is valid DW_ACC_LAT cycles after the window
  // (skew, ingress register, 9 cascade stages and 3 DSP registers, P register).
  localparam int DW_ACC_LAT = DSP_PER_CH + 4;
  // Ingress (2) + tables (1) + products (1) + tree (NLEV) + padding = DW_ACC_LAT.
  localparam int PAD = DW_ACC_LAT - 4 - NLEV;

  initial begin
    if (PAD < 1) $error("depthwise_channel_lut: the tree is longer than the DSP58 path");
    if (REQUANT_LAT != SHIFT_REQUANT_LAT + 1)
      $error("depthwise_channel_lut: the output register assumes REQUANT_LAT = SHIFT_REQUANT_LAT + 1");
  end

  // Table of nibble x weight, indexed by {site_z, nibble}. HI treats the
  // nibble as signed (bits 7:4 of the activation), LO as unsigned (bits 3:0).
  function automatic logic [32*TW-1:0] nibble_table(
      input logic signed [W_W-1:0] wx, input logic signed [W_W-1:0] wz, input bit hi);
    logic [32*TW-1:0] t;
    for (int i = 0; i < 32; i++) begin
      int n, w, p;
      n = i % 16;
      if (hi && n >= 8) n -= 16;
      w = (i >= 16) ? int'(wz) : int'(wx);
      p = n * w;
      t[i*TW +: TW] = p[TW-1:0];
    end
    return t;
  endfunction

  // Ingress register, as dsp_a_q of the DSP58 path (t + 1).
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [DWIN_W-1:0] lut_a_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic lut_valid_q;
  always_ff @(posedge clk) begin
    lut_a_q <= window;
    if (!rst_n) lut_valid_q <= 1'b0;
    else lut_valid_q <= valid_in;
  end

  // Table inputs (t + 2): the window again, and one site-type copy per tap.
  logic [DWIN_W-1:0] tap_a_q;
  (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [NT-1:0] tap_z_q;
  always_ff @(posedge clk) begin
    tap_a_q <= lut_a_q;
    tap_z_q <= {NT{site_z}};
  end

  // Table outputs, registered (t + 3); tap products, registered (t + 4).
  logic signed [PW-1:0] prod_q [NT];
  for (genvar k = 0; k < NT; k++) begin : tap
    localparam logic [32*TW-1:0] T_LO = nibble_table(W_X[k*W_W +: W_W], W_Z[k*W_W +: W_W], 1'b0);
    localparam logic [32*TW-1:0] T_HI = nibble_table(W_X[k*W_W +: W_W], W_Z[k*W_W +: W_W], 1'b1);
    logic [4:0] i_lo, i_hi;
    logic signed [TW-1:0] lo_q, hi_q;
    assign i_lo = {tap_z_q[k], tap_a_q[k*ACT_W +: 4]};
    assign i_hi = {tap_z_q[k], tap_a_q[k*ACT_W + 4 +: 4]};
    always_ff @(posedge clk) begin
      lo_q <= T_LO[i_lo*TW +: TW];
      hi_q <= T_HI[i_hi*TW +: TW];
      prod_q[k] <= (PW'(hi_q) <<< 4) + PW'(lo_q);
    end
  end

  // Adder tree: level l holds ceil(NT / 2^l) sums of 16 + l bits.
  function automatic int lev_n(input int l);
    int n = NT;
    for (int i = 0; i < l; i++) n = (n + 1) / 2;
    return n;
  endfunction

  for (genvar l = 0; l <= NLEV; l++) begin : lev
    localparam int N = lev_n(l);
    localparam int W = PW + l;
    logic signed [W-1:0] s [N];
    if (l == 0) begin : g_leaf
      for (genvar j = 0; j < N; j++) begin : g_j
        assign s[j] = prod_q[j];
      end
    end else begin : g_add
      localparam int NP = lev_n(l - 1);
      for (genvar j = 0; j < N; j++) begin : g_j
        if (2*j + 1 < NP) begin : g_sum
          always_ff @(posedge clk)
            s[j] <= W'(lev[l-1].s[2*j]) + W'(lev[l-1].s[2*j+1]);
        end else begin : g_pass
          always_ff @(posedge clk) s[j] <= W'(lev[l-1].s[2*j]);
        end
      end
    end
  end

  // Padding to the DSP58 path's accumulator latency; the last stage is acc_rq.
  logic signed [ACCW-1:0] acc_pad [PAD];
  always_ff @(posedge clk) begin
    acc_pad[0] <= ACCW'(lev[NLEV].s[0]);
    for (int i = 1; i < PAD; i++) acc_pad[i] <= acc_pad[i-1];
  end
  logic signed [ACCW-1:0] acc_rq;
  assign acc_rq = acc_pad[PAD-1];

  // valid: lut_valid_q (t + 1) delayed to acc_rq (t + DW_ACC_LAT).
  logic [DW_ACC_LAT-2:0] vsr;
  always_ff @(posedge clk)
    if (!rst_n) vsr <= '0;
    else vsr <= {vsr[DW_ACC_LAT-3:0], lut_valid_q};
  logic v_rq;
  assign v_rq = vsr[DW_ACC_LAT-2];

  // Requant, as dw_channel.
  localparam logic signed [31:0] RQ_ADD = (RQ_SHIFT > 0) ? (32'sd1 <<< (RQ_SHIFT - 1)) : 32'sd0;
  act_t q_rq, q_out;
  shift_requant #(.ACCW(ACCW), .ADD(RQ_ADD), .SHIFT(RQ_SHIFT)) u_rq (
    .clk(clk), .acc(acc_rq), .q(q_rq)
  );
  always_ff @(posedge clk) q_out <= q_rq;
  assign dout = q_out;

  logic [REQUANT_LAT-1:0] v_out;
  always_ff @(posedge clk)
    if (!rst_n) v_out <= '0;
    else v_out <= {v_out[REQUANT_LAT-2:0], v_rq};
  assign valid_out = v_out[REQUANT_LAT-1];

endmodule : depthwise_channel_lut
