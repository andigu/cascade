// window_assemble.sv — the per-channel 27-tap (3x3x3) windows of
// depthwise_conv. Each of the three temporal slices (live, t-1, t-2 from
// temporal_buffer) passes a line_buffer (3x3 spatial); the 27 taps of a
// channel follow the tap order kt*9 + kh*3 + kw. II = 1.
// With P sites per clock, each slice holds P sites, and windows holds the P
// sites' windows, site p at [p*CH*DWIN_W +: CH*DWIN_W].
module window_assemble import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*; #(
  parameter int CH = H,
  parameter int GRIDW = GRID_W,
  parameter int VALID_LANES = 8,
  parameter int P = 1,                         // sites per valid cycle
  parameter int ST_GROUPS = 1,                 // site-type copies per site
  parameter bit ST_PRE = 1'b0,                 // line_buffer ST_PRE (u_lb0)
  parameter bit EXTRA_COPIES = 1'b0            // line_buffer EXTRA_COPIES (all three)
)(
  input  logic                  clk,
  input  logic                  rst_n,
  input  logic [3*VALID_LANES-1:0] valid_in,
  input  logic [3*VALID_LANES-1:0] frame_start,
  input  site_type_e site_type_in,
  input  logic [P*PIX_W-1:0]    slice_t,     // live temporal slice
  input  logic [P*PIX_W-1:0]    slice_tm1,
  input  logic [P*PIX_W-1:0]    slice_tm2,
  output logic [P*CH*DWIN_W-1:0] windows,    // per-channel 27-tap windows
  output site_type_e            site_type_out,
  output logic [P*ST_GROUPS*$bits(site_type_e)-1:0] site_type_out_p,   // line_buffer
  output logic [VALID_LANES-1:0] valid_out
);
  logic [P*9*PIX_W-1:0] w0, w1, w2;
  logic [VALID_LANES-1:0] v0, v1, v2;
  site_type_e st0, st1, st2;

  // Three temporal slices use identical spatial alignment. The metadata from
  // slice_t is the center site's metadata for the assembled 27-tap window.
  line_buffer #(.GRIDW(GRIDW), .VALID_LANES(VALID_LANES), .P(P), .ST_GROUPS(ST_GROUPS),
                .ST_PRE(ST_PRE), .EXTRA_COPIES(EXTRA_COPIES)) u_lb0 (.clk(clk),
                     .rst_n(rst_n), 
                     .valid_in(valid_in[0*VALID_LANES +: VALID_LANES]),
                     .frame_start(frame_start[0*VALID_LANES +: VALID_LANES]),
                     .site_type_in(site_type_in),
                     .pixel_in(slice_t),   
                     .window3x3(w0),
                     .site_type_out(st0),
                     .site_type_out_p(site_type_out_p),
                     .valid_out(v0)
                     );

  line_buffer #(.GRIDW(GRIDW), .VALID_LANES(VALID_LANES), .P(P), .EXTRA_COPIES(EXTRA_COPIES)) u_lb1 (.clk(clk),
                     .rst_n(rst_n), 
                     .valid_in(valid_in[1*VALID_LANES +: VALID_LANES]),
                     .frame_start(frame_start[1*VALID_LANES +: VALID_LANES]),
                     .site_type_in(site_type_in),
                     .pixel_in(slice_tm1), 
                     .window3x3(w1), 
                     .site_type_out(st1),
                     .site_type_out_p(),
                     .valid_out(v1)
                     );

  line_buffer #(.GRIDW(GRIDW), .VALID_LANES(VALID_LANES), .P(P), .EXTRA_COPIES(EXTRA_COPIES)) u_lb2 (.clk(clk),
                     .rst_n(rst_n), 
                     .valid_in(valid_in[2*VALID_LANES +: VALID_LANES]),
                     .frame_start(frame_start[2*VALID_LANES +: VALID_LANES]),
                     .site_type_in(site_type_in),
                     .pixel_in(slice_tm2), 
                     .window3x3(w2), 
                     .site_type_out(st2),
                     .site_type_out_p(),
                     .valid_out(v2)
                     );

  // gather the taps of each channel
  genvar gc, gcell, gp;

  for (gp = 0; gp < P; gp++) begin : gsite
    localparam int WO = gp*CH*DWIN_W;   // this site's windows
    localparam int TO = gp*9*PIX_W;     // this site's taps
    for (gc = 0; gc < CH; gc++) begin : gch
      for (gcell = 0; gcell < 9; gcell++) begin : gcl
        assign windows[(WO+gc*DWIN_W+(0*9+gcell)*ACT_W) +: ACT_W] = w0[(TO+gcell*PIX_W+gc*ACT_W) +: ACT_W];
        assign windows[(WO+gc*DWIN_W+(1*9+gcell)*ACT_W) +: ACT_W] = w1[(TO+gcell*PIX_W+gc*ACT_W) +: ACT_W];
        assign windows[(WO+gc*DWIN_W+(2*9+gcell)*ACT_W)+: ACT_W] = w2[(TO+gcell*PIX_W+gc*ACT_W) +: ACT_W];
      end
    end
  end

  assign valid_out = v0; 
  assign site_type_out = st0;

endmodule : window_assemble
