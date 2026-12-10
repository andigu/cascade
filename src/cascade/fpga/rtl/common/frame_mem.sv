// frame_mem.sv — the banked frame memory of a layer: the recent input frames,
// BANKS banks per frame, one bank_ram per (slot, bank, channel group).
//
// A frame word is CH channels of 8 bits. The generator places the sites of a
// frame in banks so that the neighbours of an output site sit in different
// banks: one read per bank gives all its taps. Each RAM holds GROUP_CH
// channels of a word (the last group of a slice may be narrower), with one
// write port and one read port, and registers its own port copies
// (bank_ram).
//
// MODE 0 (ring): SLOTS slots, one RAM set per slot. Round n goes to slot
// n mod SLOTS, and every bank reads the same address in all slots. Each bank
// has its own write port: slice wslice[b] of word wword[b] goes to address
// waddr[b] of slot wslot[b] when we[b]. A word moves in SLICES slices of
// CH / SLICES channels at RAM addresses {address, slice}, one slice per
// cycle in and out. Read port p is slot p: rdata holds slot p, bank b at
// [(p*BANKS + b)*SW +: SW], SW the slice width.
//
// MODE 1 (parity): SLOTS = 4 slots; per bank one read of the newer frame and
// one read of the older frame (consecutive slots) at one address. Each bank
// keeps the even slots in one RAM set and the odd slots in another, so each
// RAM serves one of the two reads. The write is port 0 (we[0], wslot[0],
// waddr[0], wword[0]) with bank decode wbank. rslot_new and rslot_old name
// the two slots; read port 0 is the newer frame and port 1 the older frame
// (SLICES = 1).
//
// Timing. A write lands one cycle after its inputs. The read words leave
// FRAME_LAT = 2 + OUT_REGS cycles after the read inputs (bank_ram); in
// mode 1 the new/old select follows the RAM outputs.
module frame_mem #(
  parameter int MODE = 0,
  parameter int SLOTS = 3,
  parameter int BANKS = 7,
  parameter int BAW = 6,          // bank address width
  parameter int CH = 64,          // channels of a word
  parameter int SLICES = 1,
  parameter int GROUP_CH = 9,
  parameter int STYLE = 0,        // bank_ram STYLE: 0 block, 1 distributed
  parameter int OUT_REGS = 1,
  parameter bit OUT_SRL_NO = 1'b0,
  // Derived (do not override): the slice index width, the slice width in
  // bits, and the read ports.
  parameter int SLW = (SLICES > 1) ? $clog2(SLICES) : 1,
  parameter int SW = CH / SLICES * 8,
  parameter int NR = (MODE == 1) ? 2 : SLOTS
)(
  input  logic                        clk,
  input  logic                        rst_n,
  input  logic [BANKS-1:0]            we,
  input  logic [BANKS*2-1:0]          wslot,
  input  logic [BANKS*BAW-1:0]        waddr,
  input  logic [BANKS*SLW-1:0]        wslice,
  input  logic [BANKS*CH*8-1:0]       wword,
  input  logic [2:0]                  wbank,
  input  logic [BANKS*BAW-1:0]        raddr,
  input  logic [SLW-1:0]              rslice,
  input  logic [1:0]                  rslot_new,
  input  logic [1:0]                  rslot_old,
  output logic [NR*BANKS*SW-1:0]      rdata
);
  localparam int WW = CH * 8;
  localparam int SC = CH / SLICES;
  localparam int SLB = $clog2(SLICES);       // slice bits of a RAM address
  localparam int GROUPS = (SC + GROUP_CH - 1) / GROUP_CH;
  localparam int RAW = BAW + SLB;            // RAM address of the ring mode

  // The ring-mode RAM address {address, slice}; at SLICES = 1 it is the bank
  // address.
  function automatic logic [RAW-1:0] ram_addr(input logic [BAW-1:0] a, input logic [SLW-1:0] sl);
    return (RAW'(a) << SLB) | (RAW'(sl) & RAW'(SLICES - 1));
  endfunction

  initial begin
    if (MODE == 1 && (SLOTS != 4 || SLICES != 1))
      $error("frame_mem: the parity mode needs 4 slots and 1 slice");
    if (CH % SLICES != 0) $error("frame_mem: CH must be a multiple of SLICES");
    if (MODE == 1 && CH % GROUP_CH != 0) $error("frame_mem: the parity mode needs CH a multiple of GROUP_CH");
  end

  if (MODE == 0) begin : g_ring
    for (genvar p = 0; p < SLOTS; p++) begin : g_slot
      for (genvar b = 0; b < BANKS; b++) begin : g_bank
        for (genvar g = 0; g < GROUPS; g++) begin : g_grp
          localparam int LO = g * GROUP_CH * 8;
          localparam int GW = ((SC - g * GROUP_CH < GROUP_CH) ? SC - g * GROUP_CH : GROUP_CH) * 8;
          // The slice of the word that bank b writes: the RAM data loads only
          // on a slice index below SLICES.
          logic [GW-1:0] wd;
          logic wde;
          always_comb begin
            wd = wword[b*WW + LO +: GW];
            wde = 1'b0;
            for (int sl = 0; sl < SLICES; sl++)
              if (wslice[b*SLW +: SLW] == SLW'(sl)) begin
                wd = wword[b*WW + sl*SW + LO +: GW];
                wde = 1'b1;
              end
          end
          bank_ram #(.DW(GW), .AW(RAW), .STYLE(STYLE), .OUT_REGS(OUT_REGS), .OUT_SRL_NO(OUT_SRL_NO)) u_ram (
            .clk(clk), .rst_n(rst_n),
            .we(we[b] && wslot[b*2 +: 2] == 2'(p)),
            .wa(ram_addr(waddr[b*BAW +: BAW], wslice[b*SLW +: SLW])),
            .wd(wd), .wde(wde),
            .ra(ram_addr(raddr[b*BAW +: BAW], rslice)),
            .q(rdata[(p*BANKS + b)*SW + LO +: GW]));
        end
      end
    end
  end else begin : g_parity
    localparam int AW = 1 + BAW;   // {high slot bit, bank address}
    localparam int GW = GROUP_CH * 8;
    for (genvar j = 0; j < BANKS; j++) begin : g_bank
      for (genvar g = 0; g < CH / GROUP_CH; g++) begin : g_grp
        logic [2*GW-1:0] q;          // the even-slot RAM, then the odd-slot RAM
        // The RAM of the newer frame, delayed to the RAM outputs.
        logic [2+OUT_REGS-1:0] new_odd;
        always_ff @(posedge clk) new_odd <= {new_odd[2+OUT_REGS-2:0], rslot_new[0]};

        for (genvar p = 0; p < 2; p++) begin : g_par
          bank_ram #(.DW(GW), .AW(AW), .STYLE(STYLE), .OUT_REGS(OUT_REGS), .OUT_SRL_NO(OUT_SRL_NO)) u_ram (
            .clk(clk), .rst_n(rst_n),
            .we(we[0] && wbank == 3'(j) && wslot[0] == 1'(p)),
            .wa({wslot[1], waddr[BAW-1:0]}),
            .wd(wword[g*GW +: GW]), .wde(1'b1),
            .ra({(rslot_new[0] == 1'(p)) ? rslot_new[1] : rslot_old[1], raddr[j*BAW +: BAW]}),
            .q(q[p*GW +: GW]));
        end

        assign rdata[j*SW + g*GW +: GW] = new_odd[2+OUT_REGS-1] ? q[GW +: GW] : q[0 +: GW];
        assign rdata[(BANKS + j)*SW + g*GW +: GW] = new_odd[2+OUT_REGS-1] ? q[0 +: GW] : q[GW +: GW];
      end
    end
  end

endmodule : frame_mem
