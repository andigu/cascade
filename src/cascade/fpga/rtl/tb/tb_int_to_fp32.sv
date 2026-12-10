// tb_int_to_fp32.sv — int_to_fp32 on 16-bit inputs against a golden
// conversion and unfused DSPFP32 multiply (fp32_pkg), bit for bit.
`timescale 1ns/1ps
module tb_int_to_fp32;
  import decoder_pkg::*, decoder_params_pkg::*;
  import fp32_pkg::*;
  localparam int          CH    = H;
  localparam logic [31:0] SCALE = 32'h3D400000;   // 0.046875
  localparam int          IN_W  = 16;             // the head's sum width

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, vin, vo, sstart, sstart_out;
  logic [CH*IN_W-1:0] din;
  logic [CH*32-1:0]    dout;

  int_to_fp32 #(.CH(CH), .IN_W(IN_W)) dut
    (.clk(clk), .rst_n(rst_n), .valid_in(vin), .stream_start(sstart),
     .din(din), .scale(SCALE), .dout(dout),
     .stream_start_out(sstart_out), .valid_out(vo));

  logic [CH*IN_W-1:0] q [$];
  logic qs [$];
  int errors = 0, recv = 0;

  always @(posedge clk) if (rst_n) begin
    if (dut.g_parallel.vo_ch !== {CH{vo}}) begin
      errors++;
      if (errors <= 5)
        $display("  VALID mismatch scalar/IP = %b/%h", vo, dut.g_parallel.vo_ch);
    end
    if (sstart_out && !vo) begin
      errors++;
      if (errors <= 5)
        $display("  STREAM START without valid");
    end
  end

  always @(posedge clk) if (rst_n && vo) begin
    logic [CH*IN_W-1:0] e; logic es; logic [31:0] ex; logic signed [IN_W-1:0] xi; int c;
    e = q.pop_front(); es = qs.pop_front(); recv++;
    for (c = 0; c < CH; c++) begin
      xi = e[c*IN_W +: IN_W];
      // the scale multiply of the DSPFP32: round to nearest even, flush to zero
      ex = fp32_ftz($shortrealtobits(
             $bitstoshortreal(fp32_from_int(32'(xi))) * $bitstoshortreal(SCALE)));
      if (dout[c*32 +: 32] !== ex) begin errors++;
        if (errors <= 5) $display("  MISMATCH ch%0d got %h exp %h", c, dout[c*32 +: 32], ex); end
    end
    if (sstart_out !== es) begin errors++;
      if (errors <= 5) $display("  STREAM MARKER mismatch vector %0d got %b exp %b", recv, sstart_out, es); end
  end

  initial begin
    int i, c;
    logic [CH*IN_W-1:0] v;
    rst_n = 0; vin = 0; sstart = 0; din = 0;
    // 12 cycles: past the 100 ns xsim global set/reset. The default IP model
    // has no reset, so its valid pipe must fill with the reset valids before
    // the checks start.
    repeat (12) @(negedge clk); rst_n = 1;
    for (i = 0; i < 200; i++) begin
      for (c = 0; c < CH; c++) v[c*IN_W +: IN_W] = $random;
      din = v; q.push_back(v); sstart = (i == 0 || i == 100); qs.push_back(sstart);
      vin = 1; @(negedge clk);
    end
    vin = 0; sstart = 0; repeat (12) @(negedge clk);   // drain the deeper DSPFP32 pipeline
    if (errors == 0 && recv == 200) $display("TB tb_int_to_fp32: PASS (%0d vectors)", recv);
    else                         $display("TB tb_int_to_fp32: FAIL (errors=%0d recv=%0d)", errors, recv);
    $finish;
  end
endmodule
