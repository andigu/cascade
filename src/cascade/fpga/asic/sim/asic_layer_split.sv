// asic_layer_split.sv: the layer as the split place and route builds it:
// asic_rest, four asic_dw_slice blocks of 16 channels and asic_monarch,
// wired as conv_layer wires its stages. The module has the ports of
// asic_layer, so tb_layer_gl.sv replays the probe into it.
// GL_REST, GL_DW0, GL_DW16, GL_DW32, GL_DW48 and GL_MONO each replace one
// block by its netlist, whose top module run_gl.sh renames to asic_rest_gl,
// asic_dw_slice_c<C0>_gl or asic_monarch_gl. The other blocks stay RTL.
module asic_layer (
  input  logic         clk,
  input  logic         rst_n,
  input  logic         valid_in,
  input  logic         site_type,
  input  logic         frame_start,
  input  logic         frame_start_early,
  input  logic         stream_start,
  input  logic         stream_start_early,
  input  logic         pad,
  input  logic         pad_early,
  input  logic [511:0] pixel_in,
  output logic [511:0] pixel_out,
  output logic         valid_out
);
  localparam int H = 64, DWIN_W = 216, ACC = 24;
  logic [H*DWIN_W-1:0] windows;
  logic [15:0] v_wa;
  logic st_dw;
  logic [511:0] dw_out;
  logic [3:0] v_dw;
  logic [H*ACC-1:0] pw_out;
  logic v_c;

`ifdef GL_REST
  asic_rest_gl u_rest (
`else
  asic_rest u_rest (
`endif
    .clk, .rst_n, .valid_in, .site_type, .frame_start, .frame_start_early,
    .stream_start, .stream_start_early, .pad, .pad_early, .pixel_in,
    .pixel_out, .valid_out,
    .windows_o(windows), .v_wa_o(v_wa), .st_dw_o(st_dw),
    .dw_in(dw_out), .v_dw_in(v_dw[0]), .pw_in(pw_out), .v_c_in(v_c));

`ifdef GL_DW0
  asic_dw_slice_c0_gl  u_dw0  (
`else
  asic_dw_slice #(.C0(0))  u_dw0  (
`endif
    .clk, .rst_n, .valid_in(v_wa), .site_type(st_dw),
    .windows(windows[0*16*DWIN_W +: 16*DWIN_W]), .dout(dw_out[0*128 +: 128]), .valid_out(v_dw[0]));
`ifdef GL_DW16
  asic_dw_slice_c16_gl u_dw16 (
`else
  asic_dw_slice #(.C0(16)) u_dw16 (
`endif
    .clk, .rst_n, .valid_in(v_wa), .site_type(st_dw),
    .windows(windows[1*16*DWIN_W +: 16*DWIN_W]), .dout(dw_out[1*128 +: 128]), .valid_out(v_dw[1]));
`ifdef GL_DW32
  asic_dw_slice_c32_gl u_dw32 (
`else
  asic_dw_slice #(.C0(32)) u_dw32 (
`endif
    .clk, .rst_n, .valid_in(v_wa), .site_type(st_dw),
    .windows(windows[2*16*DWIN_W +: 16*DWIN_W]), .dout(dw_out[2*128 +: 128]), .valid_out(v_dw[2]));
`ifdef GL_DW48
  asic_dw_slice_c48_gl u_dw48 (
`else
  asic_dw_slice #(.C0(48)) u_dw48 (
`endif
    .clk, .rst_n, .valid_in(v_wa), .site_type(st_dw),
    .windows(windows[3*16*DWIN_W +: 16*DWIN_W]), .dout(dw_out[3*128 +: 128]), .valid_out(v_dw[3]));

`ifdef GL_MONO
  asic_monarch_gl u_mono (
`else
  asic_monarch u_mono (
`endif
    .clk, .rst_n, .valid_in(v_dw[0]), .din(dw_out), .dout(pw_out), .valid_out(v_c));
endmodule : asic_layer
