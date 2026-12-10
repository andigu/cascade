// tb_layer_gl.sv: replays one layer's recorded cosim ports (asic_layer_probe.sv)
// into a layer (RTL or netlist) with the asic_layer ports, and compares the
// outputs clock by clock.
//
//   +PROBE=<file>      the probe file of the RTL cosim
//
// H is the channel count of the layer (run_gl.sh and run_rtl_replay.sh set
// it from the generated package).
//
// The testbench drives the inputs of probe line n at the falling edge before
// rising edge n. At that falling edge it checks the outputs against the
// output field of line n, which the probe sampled just before rising edge n.
// It prints PASS when valid_out matches on every clock and pixel_out matches
// on every clock with valid_out high.
`timescale 1ns/1ps
module tb_layer_gl #(parameter int H = 64);
  localparam int PW = 8 * H;
  logic clk = 1'b0;
  always #1 clk = ~clk;

  logic rst_n, valid_in, site_type, frame_start, frame_start_early;
  logic stream_start, stream_start_early, pad, pad_early;
  logic [PW-1:0] pixel_in;
  wire  [PW-1:0] pixel_out;
  wire          valid_out;

  asic_layer dut (
    .clk(clk), .rst_n(rst_n), .valid_in(valid_in), .site_type(site_type),
    .frame_start(frame_start), .frame_start_early(frame_start_early),
    .stream_start(stream_start), .stream_start_early(stream_start_early),
    .pad(pad), .pad_early(pad_early),
    .pixel_in(pixel_in), .pixel_out(pixel_out), .valid_out(valid_out));

  integer fd, r, n, bad_valid, bad_data, n_valid;
  logic [11:0] ctl;
  logic [PW-1:0] pin;
  logic [PW+3:0] pout;
  string fn;

  initial begin
    {rst_n, valid_in, site_type, frame_start, frame_start_early, stream_start,
     stream_start_early, pad, pad_early} = '0;
    pixel_in = '0;
    if (!$value$plusargs("PROBE=%s", fn)) $fatal(1, "+PROBE=<file> is missing");
    fd = $fopen(fn, "r");
    if (fd == 0) $fatal(1, "cannot open %s", fn);
    n = 0; bad_valid = 0; bad_data = 0; n_valid = 0;
    while (!$feof(fd)) begin
      r = $fscanf(fd, "%h %h %h\n", ctl, pin, pout);
      if (r != 3) break;
      @(negedge clk);
      if (valid_out !== pout[PW]) begin
        bad_valid++;
        if (bad_valid <= 5) $display("valid mismatch at line %0d: rtl %b netlist %b", n, pout[PW], valid_out);
      end
      if (pout[PW]) begin
        n_valid++;
        if (pixel_out !== pout[PW-1:0]) begin
          bad_data++;
          if (bad_data <= 5) $display("data mismatch at line %0d:\n rtl %h\n net %h", n, pout[PW-1:0], pixel_out);
        end
      end
      {rst_n, valid_in, site_type, frame_start, frame_start_early, stream_start,
       stream_start_early, pad, pad_early} = ctl[8:0];
      pixel_in = pin;
      n++;
    end
    @(negedge clk);
    $display("lines %0d, valid outputs %0d, valid mismatches %0d, data mismatches %0d",
             n, n_valid, bad_valid, bad_data);
    if (n_valid > 0 && bad_valid == 0 && bad_data == 0) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
