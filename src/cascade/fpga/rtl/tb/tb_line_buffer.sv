// tb_line_buffer.sv - numerical golden for centered 3x3 zero padding.
`timescale 1ns/1ps
module tb_line_buffer #(
  parameter int GW = 4
);
  import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*;
  localparam int NPIX = GW*GW;
  localparam int FRAMES = 3;
  localparam int EXPECTED = FRAMES*NPIX;
  localparam int VALID_LANES = 8;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, frame_start;
  logic [VALID_LANES-1:0] vo;
  site_type_e stin, stout;
  logic [PIX_W-1:0] pin;
  logic [9*PIX_W-1:0] win;

  line_buffer #(.GRIDW(GW)) dut (
    .clk(clk), .rst_n(rst_n), .valid_in({VALID_LANES{vin}}),
    .frame_start({VALID_LANES{frame_start}}), .site_type_in(stin), .pixel_in(pin),
    .window3x3(win), .site_type_out(stout), .valid_out(vo)
  );

  int errors = 0, recv = 0;

  function automatic logic [PIX_W-1:0] mkpix(input int frame, input int idx);
    logic [PIX_W-1:0] p;
    int c;
    for (c = 0; c < H; c++)
      p[c*ACT_W +: ACT_W] = ACT_W'(frame*53 + idx*3 + c);
    return p;
  endfunction

  always @(posedge clk) if (rst_n && vo[0]) begin
    int frame, center, cx, cy, tap, nx, ny, nidx;
    logic [PIX_W-1:0] expected_pixel, got_pixel;
    logic expected_type;

    if (recv >= EXPECTED) begin
      errors++;
    end else begin
      frame = recv / NPIX;
      center = recv % NPIX;
      cx = center % GW;
      cy = center / GW;
      expected_type = cx[0] ^ cy[0];
      if (logic'(stout) !== expected_type) begin
        errors++;
        $display("  type mismatch output=%0d got=%0d expected=%0d",
                 recv, logic'(stout), expected_type);
      end

      for (tap = 0; tap < 9; tap++) begin
        nx = cx + (tap % 3) - 1;
        ny = cy + (tap / 3) - 1;
        if ((nx < 0) || (nx >= GW) || (ny < 0) || (ny >= GW))
          expected_pixel = '0;
        else begin
          nidx = ny*GW + nx;
          expected_pixel = mkpix(frame, nidx);
        end
        got_pixel = win[tap*PIX_W +: PIX_W];
        if (got_pixel !== expected_pixel) begin
          errors++;
          if (errors <= 12)
            $display("  window mismatch output=%0d center=(%0d,%0d) tap=%0d got=%h expected=%h",
                     recv, cx, cy, tap, got_pixel, expected_pixel);
        end
      end
    end
    recv++;
  end

  initial begin
    int frame, idx, x, y;
    rst_n = 0;
    vin = 0;
    frame_start = 0;
    stin = SITE_X;
    pin = '0;
    repeat (3) @(negedge clk);
    rst_n = 1;

    for (frame = 0; frame < FRAMES; frame++) begin
      for (idx = 0; idx < NPIX; idx++) begin
        x = idx % GW;
        y = idx / GW;
        pin = mkpix(frame, idx);
        stin = site_type_e'(x[0] ^ y[0]);
        frame_start = (idx == 0);
        vin = 1;
        @(negedge clk);
      end

      // Frames 0/1 are back-to-back. Frame 2 follows a fully drained idle gap,
      // exercising both legal boundary schedules without changing the golden.
      if (frame == 1) begin
        vin = 0;
        frame_start = 0;
        repeat (GW + 3) @(negedge clk);
      end
    end

    vin = 0;
    frame_start = 0;
    pin = '0;
    repeat (GW + 8) @(negedge clk);

    if (errors == 0 && recv == EXPECTED)
      $display("TB tb_line_buffer: PASS (%0d centered zero-padded windows)", recv);
    else
      $display("TB tb_line_buffer: FAIL (errors=%0d recv=%0d expected=%0d)",
               errors, recv, EXPECTED);
    $finish;
  end
endmodule
