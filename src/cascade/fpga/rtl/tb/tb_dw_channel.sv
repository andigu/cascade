`timescale 1ns/1ps
// tb_dw_channel: four configurations of dw_channel against a golden model,
// with a new random input every cycle (II = 1). Each valid_out must come at
// the module's latency and carry
//   q = clamp((acc + 2^(n-1)) >>> n, -128, 127),  acc = sum_g sum_t x[g][t] * w[g][t]
// where w is the weight port (port mode) or the table entry of sel (table
// mode), and n is the shift of the input's slice.
//   S: port, NG 9, ACCW 21, A_KEEP, VALID_KEEP, PAD 1 (surface)
//   B: table, NG 4, NSEL 32, ACCW 24, PAD 0 (BB)
//   C: table, NG 7, NSEL 84, IN_REG, NRQ 4 (color II 4)
//   D: table, NG 7, NSEL 21, IN_REG, NRQ 1 (color II 1)
// With IN_REG the caller registers the index: C and D take sel_q, sel one
// cycle later, as color_dw_serial does.
module tb_dw_channel;
  import decoder_pkg::*;
  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;
  int cyc = 0;
  int errors = 0;

  // A constant pseudo-random table of n weight sets per group.
  function automatic logic [9*84*24-1:0] table_of(input int ng, input int n, input int seed);
    logic [9*84*24-1:0] t = '0;
    int s = seed;
    for (int i = 0; i < ng * n * 3; i++) begin
      s = (s * 1103515245 + 12345) & 32'h7fffffff;
      t[i*8 +: 8] = s[23:16];
    end
    return t;
  endfunction

  localparam int SB_NSEL = 32, SC_NSEL = 84, SD_NSEL = 21;
  localparam logic [4*32*24-1:0] TB_TABLE = table_of(4, 32, 11);
  localparam logic [7*84*24-1:0] TC_TABLE = table_of(7, 84, 23);
  localparam logic [7*21*24-1:0] TD_TABLE = table_of(7, 21, 37);
  localparam logic [4*8-1:0] SHIFTS_C = {8'd9, 8'd0, 8'd13, 8'd6};

  // ---- inputs (driven on the falling edge) ----------------------------------------
  logic vin;
  logic [9*24-1:0] x;
  logic [9*24-1:0] w_port;
  logic [6:0] sel, sel_q;
  logic [1:0] slice;

  // ---- DUTs --------------------------------------------------------------------------
  logic [7:0] s_q, b_q, c_q, d_q;
  logic s_v, b_v, c_v, d_v;
  // The slice index of the accumulator of C (IN_REG + NG + 6 cycles later).
  localparam int C_SL_LAG = 1 + 7 + 6;
  logic [1:0] sl_hist [C_SL_LAG];

  dw_channel #(.NG(9), .ACCW(21), .W_MODE(0), .A_KEEP(1'b1), .VALID_KEEP(1'b1),
               .RQ_SHIFTS(8'd7), .PAD(1)) u_s (
    .clk(clk), .rst_n(rst_n), .valid_in(vin), .x(x), .weights(w_port), .sel(1'b0),
    .slice_late(1'b0), .dout(s_q), .valid_out(s_v));
  dw_channel #(.NG(4), .ACCW(24), .W_MODE(1), .NSEL(SB_NSEL), .SELW(5), .TABLE(TB_TABLE),
               .RQ_SHIFTS(8'd11), .PAD(0)) u_b (
    .clk(clk), .rst_n(rst_n), .valid_in(vin), .x(x[4*24-1:0]), .weights('0), .sel(sel[4:0]),
    .slice_late(1'b0), .dout(b_q), .valid_out(b_v));
  dw_channel #(.NG(7), .ACCW(24), .W_MODE(1), .NSEL(SC_NSEL), .SELW(7), .TABLE(TC_TABLE),
               .IN_REG(1'b1), .A_KEEP(1'b1),
               .NRQ(4), .SLW(2), .RQ_SHIFTS(SHIFTS_C), .PAD(0)) u_c (
    .clk(clk), .rst_n(rst_n), .valid_in(vin), .x(x[7*24-1:0]), .weights('0),
    .sel(sel_q % 7'(SC_NSEL)), .slice_late(sl_hist[C_SL_LAG-1]), .dout(c_q), .valid_out(c_v));
  dw_channel #(.NG(7), .ACCW(24), .W_MODE(1), .NSEL(SD_NSEL), .SELW(5), .TABLE(TD_TABLE),
               .IN_REG(1'b1), .A_KEEP(1'b1),
               .RQ_SHIFTS(8'd8), .PAD(0)) u_d (
    .clk(clk), .rst_n(rst_n), .valid_in(vin), .x(x[7*24-1:0]), .weights('0),
    .sel(5'(sel_q % 7'(SD_NSEL))), .slice_late(1'b0), .dout(d_q), .valid_out(d_v));

  always @(posedge clk) begin
    for (int k = C_SL_LAG - 1; k > 0; k--) sl_hist[k] <= sl_hist[k-1];
    sl_hist[0] <= slice;
    sel_q <= sel;
  end

  // ---- golden ---------------------------------------------------------------------------
  function automatic logic [7:0] requant(input longint acc, input int n);
    longint v;
    v = (acc + ((n > 0) ? (longint'(1) <<< (n - 1)) : 0)) >>> n;
    if (v > 127) return 8'sd127;
    if (v < -128) return -8'sd128;
    return v[7:0];
  endfunction

  function automatic longint dot(input int ng, input logic [9*24-1:0] xx, input logic [9*24-1:0] ww);
    longint acc = 0;
    for (int t = 0; t < 3 * ng; t++)
      acc += longint'($signed(xx[t*8 +: 8])) * longint'($signed(ww[t*8 +: 8]));
    return acc;
  endfunction

  function automatic logic [9*24-1:0] table_w(input int ng, input int nsel,
                                             input logic [9*84*24-1:0] tab, input int s);
    logic [9*24-1:0] w = '0;
    for (int g = 0; g < ng; g++) w[g*24 +: 24] = tab[(g*nsel + s)*24 +: 24];
    return w;
  endfunction

  logic [7:0] s_exp [$], b_exp [$], c_exp [$], d_exp [$];
  int s_n = 0, b_n = 0, c_n = 0, d_n = 0;
  int sc;

  // A valid_out with an empty queue, or a word that differs, is an error.
  task automatic report(input string name, input logic [7:0] got, input logic [7:0] want, input bit none);
    errors++;
    if (errors < 10) begin
      if (none) $display("  %s: valid_out with no input at cycle %0d", name, cyc);
      else $display("  %s: got %0d, want %0d at cycle %0d", name, $signed(got), $signed(want), cyc);
    end
  endtask

  always @(posedge clk) begin
    cyc <= cyc + 1;
    if (rst_n && vin) begin
      sc = sel % SC_NSEL;
      s_exp.push_back(requant(dot(9, x, w_port), 7));
      b_exp.push_back(requant(dot(4, x, table_w(4, SB_NSEL, TB_TABLE, sel[4:0])), 11));
      c_exp.push_back(requant(dot(7, x, table_w(7, SC_NSEL, TC_TABLE, sc)), SHIFTS_C[slice*8 +: 8]));
      d_exp.push_back(requant(dot(7, x, table_w(7, SD_NSEL, TD_TABLE, sel % SD_NSEL)), 8));
    end
    if (rst_n && s_v) begin
      if (s_exp.size() == 0) report("S", s_q, 8'd0, 1'b1);
      else begin s_n++; if (s_q !== s_exp[0]) report("S", s_q, s_exp[0], 1'b0); void'(s_exp.pop_front()); end
    end
    if (rst_n && b_v) begin
      if (b_exp.size() == 0) report("B", b_q, 8'd0, 1'b1);
      else begin b_n++; if (b_q !== b_exp[0]) report("B", b_q, b_exp[0], 1'b0); void'(b_exp.pop_front()); end
    end
    if (rst_n && c_v) begin
      if (c_exp.size() == 0) report("C", c_q, 8'd0, 1'b1);
      else begin c_n++; if (c_q !== c_exp[0]) report("C", c_q, c_exp[0], 1'b0); void'(c_exp.pop_front()); end
    end
    if (rst_n && d_v) begin
      if (d_exp.size() == 0) report("D", d_q, 8'd0, 1'b1);
      else begin d_n++; if (d_q !== d_exp[0]) report("D", d_q, d_exp[0], 1'b0); void'(d_exp.pop_front()); end
    end
  end

  initial begin
    rst_n = 0; vin = 0; x = '0; w_port = '0; sel = '0; slice = '0;
    for (int t = 0; t < 27; t++) w_port[t*8 +: 8] = $urandom;
    repeat (3) @(negedge clk);
    rst_n = 1;
    for (int i = 0; i < 600; i++) begin
      vin = (i % 7) != 3;
      for (int k = 0; k < 9*24; k += 32) x[k +: 32] = $urandom;
      sel = $urandom;
      slice = $urandom;
      @(negedge clk);
    end
    vin = 0;
    repeat (40) @(negedge clk);
    if (errors == 0 && s_n > 500 && s_n == b_n && s_n == c_n && s_n == d_n
        && s_exp.size() == 0 && b_exp.size() == 0 && c_exp.size() == 0 && d_exp.size() == 0)
      $display("PASS: tb_dw_channel (%0d outputs per configuration)", s_n);
    else
      $display("FAIL: tb_dw_channel: %0d errors, outputs %0d %0d %0d %0d", errors, s_n, b_n, c_n, d_n);
    $finish;
  end
endmodule
