// bank_ram.sv — one RAM of a banked frame memory (frame_mem), with its own
// copies of the write and read ports.
//
// The RAM registers its own copy of the write enable, address and data, and
// of the read address (DONT_TOUCH). The data copy loads only when wde is 1.
//
// Timing. A write lands one cycle after its inputs: a read whose inputs come
// one cycle after the write inputs or later sees it. The word read at ra
// leaves q 2 + OUT_REGS cycles after ra: the address copy, the RAM read
// register, and OUT_REGS more registers. With OUT_SRL_NO the last output
// register carries SHREG_EXTRACT = "no".
//
// STYLE 0 is block RAM, STYLE 1 distributed (LUT) RAM. The RAM starts at 0.
module bank_ram #(
  parameter int DW = 72,
  parameter int AW = 6,
  parameter int STYLE = 0,
  parameter int OUT_REGS = 1,
  parameter bit OUT_SRL_NO = 1'b0
)(
  input  logic          clk,
  input  logic          rst_n,
  input  logic          we,
  input  logic [AW-1:0] wa,
  input  logic [DW-1:0] wd,
  input  logic          wde,
  input  logic [AW-1:0] ra,
  output logic [DW-1:0] q
);
  (* dont_touch = "true" *) logic          we_r;
  (* dont_touch = "true" *) logic [AW-1:0] wa_r, ra_r;
  (* dont_touch = "true" *) logic [DW-1:0] wd_r;
  always_ff @(posedge clk) begin
    if (!rst_n) we_r <= 1'b0;
    else we_r <= we;
    wa_r <= wa;
    if (wde) wd_r <= wd;
    ra_r <= ra;
  end

  logic [DW-1:0] q1;
  if (STYLE == 1) begin : g_lut
    (* ram_style = "distributed" *) logic [DW-1:0] mem [1 << AW];
    initial for (int i = 0; i < (1 << AW); i++) mem[i] = '0;
    always_ff @(posedge clk) begin
      if (we_r) mem[wa_r] <= wd_r;
      q1 <= mem[ra_r];
    end
  end else begin : g_bram
    (* ram_style = "block" *) logic [DW-1:0] mem [1 << AW];
    initial for (int i = 0; i < (1 << AW); i++) mem[i] = '0;
    always_ff @(posedge clk) begin
      if (we_r) mem[wa_r] <= wd_r;
      q1 <= mem[ra_r];
    end
  end

  if (OUT_REGS == 0) begin : g_out0
    assign q = q1;
  end else begin : g_out
    // The input of the last output register: q1, or q1 after OUT_REGS - 1
    // more registers.
    logic [DW-1:0] pre_last;
    if (OUT_REGS == 1) begin : g_direct
      assign pre_last = q1;
    end else begin : g_mid
      logic [DW-1:0] mid [OUT_REGS-1];
      always_ff @(posedge clk) begin
        mid[0] <= q1;
        for (int k = 1; k < OUT_REGS - 1; k++) mid[k] <= mid[k-1];
      end
      assign pre_last = mid[OUT_REGS-2];
    end
    if (OUT_SRL_NO) begin : g_last_nosrl
      (* shreg_extract = "no" *) logic [DW-1:0] q_last;
      always_ff @(posedge clk) q_last <= pre_last;
      assign q = q_last;
    end else begin : g_last
      logic [DW-1:0] q_last;
      always_ff @(posedge clk) q_last <= pre_last;
      assign q = q_last;
    end
  end

endmodule : bank_ram
