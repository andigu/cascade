`timescale 1ns/1ps
// tb_frame_mem: three configurations of frame_mem against a memory model, on
// random writes and reads. Each read word must equal the model word of its
// address, with the writes whose inputs came at least one cycle before the
// read inputs, FRAME_LAT = 2 + OUT_REGS cycles after the read inputs.
//   A: ring, 3 slots, 3 banks, 8 channels in 2 slices, groups of 3 channels
//      (a narrow last group), block RAM, OUT_REGS 2, OUT_SRL_NO (color II 4)
//   B: ring, 3 slots, 2 banks, 4 channels in 1 slice, LUT RAM, OUT_REGS 0
//      (color II 1)
//   C: parity, 4 slots, 2 banks, 4 channels, groups of 2, block RAM,
//      OUT_REGS 1 (BB)
module tb_frame_mem;
  localparam int BAW = 3;
  localparam int NA = 1 << BAW;
  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;
  int errors = 0;
  int reads = 0;

  // ---- A: ring, 3 banks, 8 channels, 2 slices ----------------------------------
  localparam int A_NB = 3, A_CH = 8, A_SL = 2, A_SW = A_CH / A_SL * 8, A_LAT = 4;
  logic [A_NB-1:0]          a_we;
  logic [A_NB*2-1:0]        a_wslot;
  logic [A_NB*BAW-1:0]      a_waddr, a_raddr;
  logic [A_NB-1:0]          a_wslice;
  logic [A_NB*A_CH*8-1:0]   a_wword;
  logic                     a_rslice;
  logic [3*A_NB*A_SW-1:0]   a_rdata;
  frame_mem #(.MODE(0), .SLOTS(3), .BANKS(A_NB), .BAW(BAW), .CH(A_CH), .SLICES(A_SL), .GROUP_CH(3),
              .STYLE(0), .OUT_REGS(2), .OUT_SRL_NO(1'b1)) u_a (
    .clk(clk), .rst_n(rst_n), .we(a_we), .wslot(a_wslot), .waddr(a_waddr), .wslice(a_wslice),
    .wword(a_wword), .wbank(3'd0), .raddr(a_raddr), .rslice(a_rslice), .rslot_new(2'd0),
    .rslot_old(2'd0), .rdata(a_rdata));

  // ---- B: ring, 2 banks, 4 channels, 1 slice, LUT RAM --------------------------
  localparam int B_NB = 2, B_CH = 4, B_SW = B_CH * 8, B_LAT = 2;
  logic [B_NB-1:0]          b_we;
  logic [B_NB*2-1:0]        b_wslot;
  logic [B_NB*BAW-1:0]      b_waddr, b_raddr;
  logic [B_NB*B_CH*8-1:0]   b_wword;
  logic [3*B_NB*B_SW-1:0]   b_rdata;
  frame_mem #(.MODE(0), .SLOTS(3), .BANKS(B_NB), .BAW(BAW), .CH(B_CH), .SLICES(1), .GROUP_CH(9),
              .STYLE(1), .OUT_REGS(0)) u_b (
    .clk(clk), .rst_n(rst_n), .we(b_we), .wslot(b_wslot), .waddr(b_waddr), .wslice('0),
    .wword(b_wword), .wbank(3'd0), .raddr(b_raddr), .rslice(1'b0), .rslot_new(2'd0),
    .rslot_old(2'd0), .rdata(b_rdata));

  // ---- C: parity, 2 banks, 4 channels ------------------------------------------
  localparam int C_NB = 2, C_CH = 4, C_W = C_CH * 8, C_LAT = 3;
  logic                     c_we;
  logic [1:0]               c_wslot, c_rnew, c_rold;
  logic [2:0]               c_wbank;
  logic [BAW-1:0]           c_waddr;
  logic [C_NB*BAW-1:0]      c_raddr;
  logic [C_W-1:0]           c_wword;
  logic [2*C_NB*C_W-1:0]    c_rdata;
  frame_mem #(.MODE(1), .SLOTS(4), .BANKS(C_NB), .BAW(BAW), .CH(C_CH), .SLICES(1), .GROUP_CH(2),
              .STYLE(0), .OUT_REGS(1)) u_c (
    .clk(clk), .rst_n(rst_n), .we(C_NB'(c_we)), .wslot({2'd0, c_wslot}),
    .waddr({{BAW{1'b0}}, c_waddr}), .wslice('0), .wword({{C_W{1'b0}}, c_wword}), .wbank(c_wbank),
    .raddr(c_raddr), .rslice(1'b0), .rslot_new(c_rnew), .rslot_old(c_rold), .rdata(c_rdata));

  // ---- models --------------------------------------------------------------------
  // Ring: [slot][bank][address][slice] flattened; parity: [slot][bank][address].
  logic [A_SW-1:0] am [3*A_NB*NA*A_SL];
  logic [B_SW-1:0] bm [3*B_NB*NA];
  logic [C_W-1:0]  cm [4*C_NB*NA];
  // Expected read words, by cycle (a ring of 8 cycles).
  logic [3*A_NB*A_SW-1:0] a_exp [8];
  logic [3*B_NB*B_SW-1:0] b_exp [8];
  logic [2*C_NB*C_W-1:0]  c_exp [8];
  logic [7:0] a_ok, b_ok, c_ok;   // a read was issued in that cycle
  int cyc = 0;
  int s;
  logic [3*A_NB*A_SW-1:0] a_w;
  logic [3*B_NB*B_SW-1:0] b_w;
  logic [2*C_NB*C_W-1:0]  c_w;

  initial begin
    for (int i = 0; i < 3*A_NB*NA*A_SL; i++) am[i] = '0;
    for (int i = 0; i < 3*B_NB*NA; i++) bm[i] = '0;
    for (int i = 0; i < 4*C_NB*NA; i++) cm[i] = '0;
    a_ok = '0; b_ok = '0; c_ok = '0;
  end

  task automatic check(input string what, input logic [511:0] got, input logic [511:0] want);
    if (got !== want) begin
      errors++;
      if (errors < 10) $display("  %s: got %h, want %h at cycle %0d", what, got, want, cyc);
    end
  endtask

  // Random inputs on the falling edge; the model on the rising edge.
  always @(negedge clk) begin
    a_we = $urandom; a_wslot = '0; a_waddr = $urandom; a_wslice = $urandom; a_raddr = $urandom;
    a_rslice = $urandom;
    for (int b = 0; b < A_NB; b++) a_wslot[b*2 +: 2] = $urandom % 3;
    for (int k = 0; k < A_NB*A_CH*8; k += 32) a_wword[k +: 32] = $urandom;
    b_we = $urandom; b_wslot = '0; b_waddr = $urandom; b_raddr = $urandom;
    for (int b = 0; b < B_NB; b++) b_wslot[b*2 +: 2] = $urandom % 3;
    for (int k = 0; k < B_NB*B_CH*8; k += 32) b_wword[k +: 32] = $urandom;
    c_we = $urandom; c_wslot = $urandom; c_wbank = $urandom % C_NB; c_waddr = $urandom;
    c_wword = $urandom; c_raddr = $urandom; c_rnew = $urandom; c_rold = c_rnew - 2'd1;
  end

  always @(posedge clk) begin
    s = cyc % 8;
    // Check the reads issued FRAME_LAT cycles ago.
    if (a_ok[(cyc + 8 - A_LAT) % 8]) begin check("A rdata", a_rdata, a_exp[(cyc + 8 - A_LAT) % 8]); reads++; end
    if (b_ok[(cyc + 8 - B_LAT) % 8]) begin check("B rdata", b_rdata, b_exp[(cyc + 8 - B_LAT) % 8]); reads++; end
    if (c_ok[(cyc + 8 - C_LAT) % 8]) begin check("C rdata", c_rdata, c_exp[(cyc + 8 - C_LAT) % 8]); reads++; end
    // Reads of this cycle's inputs: the model before this cycle's writes.
    a_ok[s] = rst_n; b_ok[s] = rst_n; c_ok[s] = rst_n;
    for (int p = 0; p < 3; p++)
      for (int b = 0; b < A_NB; b++)
        a_w[(p*A_NB + b)*A_SW +: A_SW] = am[((p*A_NB + b)*NA + a_raddr[b*BAW +: BAW])*A_SL + a_rslice];
    for (int p = 0; p < 3; p++)
      for (int b = 0; b < B_NB; b++)
        b_w[(p*B_NB + b)*B_SW +: B_SW] = bm[(p*B_NB + b)*NA + b_raddr[b*BAW +: BAW]];
    for (int j = 0; j < C_NB; j++) begin
      c_w[j*C_W +: C_W] = cm[(c_rnew*C_NB + j)*NA + c_raddr[j*BAW +: BAW]];
      c_w[(C_NB + j)*C_W +: C_W] = cm[(c_rold*C_NB + j)*NA + c_raddr[j*BAW +: BAW]];
    end
    a_exp[s] = a_w; b_exp[s] = b_w; c_exp[s] = c_w;
    // This cycle's writes (only out of reset).
    if (rst_n) begin
      for (int b = 0; b < A_NB; b++)
        if (a_we[b])
          am[((a_wslot[b*2 +: 2]*A_NB + b)*NA + a_waddr[b*BAW +: BAW])*A_SL + a_wslice[b]] =
            a_wword[b*A_CH*8 + a_wslice[b]*A_SW +: A_SW];
      for (int b = 0; b < B_NB; b++)
        if (b_we[b]) bm[(b_wslot[b*2 +: 2]*B_NB + b)*NA + b_waddr[b*BAW +: BAW]] = b_wword[b*B_CH*8 +: B_SW];
      if (c_we) cm[(c_wslot*C_NB + c_wbank)*NA + c_waddr] = c_wword;
    end
    cyc++;
  end

  initial begin
    rst_n = 0;
    repeat (4) @(posedge clk);
    #1 rst_n = 1;
    repeat (3000) @(posedge clk);
    #1;
    if (errors == 0 && reads > 3 * 2900) $display("PASS: tb_frame_mem (%0d reads)", reads);
    else $display("FAIL: tb_frame_mem: %0d errors, %0d reads", errors, reads);
    $finish;
  end
endmodule
