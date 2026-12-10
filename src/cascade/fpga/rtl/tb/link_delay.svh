// link_delay.svh — the link between the parts of a two-FPGA co-simulation
// (tb_decoder_cosim, tb_color_cosim, tb_bb_cosim): a fixed delay of
// link_cycles clock cycles on one clock, every cycle kept.
//
// The including module declares clk, rst_n, MAX_LINK and link_cycles, and
// defines two macros before the `include:
//   LINK_W   the bits of a link word;
//   LINK_TX  the link word that dut_a sends.
// link_rx is the word written link_cycles edges ago, from a ring of MAX_LINK
// words.
logic [`LINK_W-1:0] link [MAX_LINK];
logic [`LINK_W-1:0] link_rx;
integer link_wp = 0;
initial for (int i = 0; i < MAX_LINK; i++) link[i] = '0;
always @(posedge clk) begin
  link[link_wp] <= rst_n ? `LINK_TX : '0;
  link_wp <= (link_wp + 1) % MAX_LINK;
end
assign link_rx = link[(link_wp - link_cycles + MAX_LINK) % MAX_LINK];
