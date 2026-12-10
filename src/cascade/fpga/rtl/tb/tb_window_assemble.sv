// tb_window_assemble.sv - numerical golden for 3x3x3 tap packing.
`timescale 1ns/1ps
module tb_window_assemble #(
  parameter int GW = 4
);
  import decoder_pkg::*, decoder_params_pkg::*, surface_pkg::*;
  localparam int NPIX = GW*GW;
  localparam int FRAMES = 2;
  localparam int EXPECTED = FRAMES*NPIX;
  localparam int VALID_LANES = 8;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, frame_start;
  logic [VALID_LANES-1:0] vo;
  site_type_e stin, stout;
  logic [PIX_W-1:0] st, t1, t2;
  logic [H*DWIN_W-1:0] win;

  window_assemble #(.GRIDW(GW)) dut (
    .clk(clk), .rst_n(rst_n), .valid_in({3*VALID_LANES{vin}}),
    .frame_start({3*VALID_LANES{frame_start}}), .site_type_in(stin),
    .slice_t(st), .slice_tm1(t1), .slice_tm2(t2),
    .windows(win), .site_type_out(stout), .valid_out(vo)
  );

  int errors = 0, recv = 0;

  function automatic logic [ACT_W-1:0] sample_value(
    input int temporal, input int frame, input int idx, input int channel
  );
    return ACT_W'(temporal*71 + frame*43 + idx*3 + channel);
  endfunction

  function automatic logic [PIX_W-1:0] mkpix(
    input int temporal, input int frame, input int idx
  );
    logic [PIX_W-1:0] p;
    int c;
    for (c = 0; c < H; c++)
      p[c*ACT_W +: ACT_W] = sample_value(temporal, frame, idx, c);
    return p;
  endfunction

  always @(posedge clk) if (rst_n && vo[0]) begin
    int frame, center, cx, cy, temporal, tap, nx, ny, nidx, c;
    logic [ACT_W-1:0] expected_sample, got_sample;
    logic expected_type;

    if (recv >= EXPECTED) begin
      errors++;
    end else begin
      frame = recv / NPIX;
      center = recv % NPIX;
      cx = center % GW;
      cy = center / GW;
      expected_type = cx[0] ^ cy[0];
      if (logic'(stout) !== expected_type) errors++;

      for (c = 0; c < H; c++) begin
        for (temporal = 0; temporal < 3; temporal++) begin
          for (tap = 0; tap < 9; tap++) begin
            nx = cx + (tap % 3) - 1;
            ny = cy + (tap / 3) - 1;
            if ((nx < 0) || (nx >= GW) || (ny < 0) || (ny >= GW))
              expected_sample = '0;
            else begin
              nidx = ny*GW + nx;
              expected_sample = sample_value(temporal, frame, nidx, c);
            end
            got_sample = win[(c*DWIN_W + (temporal*9+tap)*ACT_W) +: ACT_W];
            if (got_sample !== expected_sample) begin
              errors++;
              if (errors <= 12)
                $display("  packing mismatch out=%0d ch=%0d kt=%0d tap=%0d got=%h expected=%h",
                         recv, c, temporal, tap, got_sample, expected_sample);
            end
          end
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
    st = '0;
    t1 = '0;
    t2 = '0;
    repeat (3) @(negedge clk);
    rst_n = 1;

    for (frame = 0; frame < FRAMES; frame++) begin
      for (idx = 0; idx < NPIX; idx++) begin
        x = idx % GW;
        y = idx / GW;
        st = mkpix(0, frame, idx);
        t1 = mkpix(1, frame, idx);
        t2 = mkpix(2, frame, idx);
        stin = site_type_e'(x[0] ^ y[0]);
        frame_start = (idx == 0);
        vin = 1;
        @(negedge clk);
      end
    end

    vin = 0;
    frame_start = 0;
    repeat (GW + 8) @(negedge clk);

    if (errors == 0 && recv == EXPECTED)
      $display("TB tb_window_assemble: PASS (%0d exact 3x3x3 windows)", recv);
    else
      $display("TB tb_window_assemble: FAIL (errors=%0d recv=%0d expected=%0d)",
               errors, recv, EXPECTED);
    $finish;
  end
endmodule
