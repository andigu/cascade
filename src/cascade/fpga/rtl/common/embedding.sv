// embedding.sv — the embedding table of every code: each code maps to its
// INT8 vector of H channels (decoder_params_pkg decoder_embedding).
//
// P sites per valid cycle: site p reads code[p*CODE_W +: CODE_W] and writes
// pixel_out[p*PIX_W +: PIX_W]; each site has its own table copy. The caller
// pads a code to 0 where it must not read the input.
//
// GROUP_CH = 0: the output register holds the lookup; latency 1.
// GROUP_CH > 0 (P = 1): each group of GROUP_CH channels first registers its
// own copy of the code (code_q, DONT_TOUCH when CODE_KEEP); latency 2.
module embedding import decoder_pkg::*, decoder_params_pkg::*; #(
  parameter int CODE_W = 2,                    // bits per code
  parameter int P = 1,                         // sites per valid cycle
  parameter int GROUP_CH = 0,                  // channels per code copy; 0: none
  parameter bit CODE_KEEP = 1'b0               // DONT_TOUCH on the code copies
)(
  input  logic                clk,
  input  logic                rst_n,
  input  logic                valid_in,
  input  logic [P*CODE_W-1:0] code,
  output logic [P*PIX_W-1:0]  pixel_out,
  output logic                valid_out
);
  initial if (GROUP_CH > 0 && P != 1) $error("embedding: code copies need P = 1");

  logic [P*PIX_W-1:0] pix;

  if (GROUP_CH == 0) begin : g_direct
    always_comb
      for (int p = 0; p < P; p++)
        for (int c = 0; c < H; c++)
          pix[p*PIX_W + c*ACT_W +: ACT_W] = decoder_embedding(int'(code[p*CODE_W +: CODE_W]), c);
    always_ff @(posedge clk)
      if (!rst_n) valid_out <= 1'b0;
      else valid_out <= valid_in;
  end else begin : g_copies
    localparam int NG = (H + GROUP_CH - 1) / GROUP_CH;
    logic [CODE_W-1:0] cq [NG];
    if (CODE_KEEP) begin : g_keep
      (* DONT_TOUCH = "TRUE" *) logic [CODE_W-1:0] code_q [NG];
      always_ff @(posedge clk)
        for (int g = 0; g < NG; g++) code_q[g] <= code;
      assign cq = code_q;
    end else begin : g_free
      logic [CODE_W-1:0] code_q [NG];
      always_ff @(posedge clk)
        for (int g = 0; g < NG; g++) code_q[g] <= code;
      assign cq = code_q;
    end
    always_comb
      for (int c = 0; c < H; c++)
        pix[c*ACT_W +: ACT_W] = decoder_embedding(int'(cq[c / GROUP_CH]), c);
    logic valid_q;
    always_ff @(posedge clk)
      if (!rst_n) begin
        valid_q <= 1'b0;
        valid_out <= 1'b0;
      end else begin
        valid_q <= valid_in;
        valid_out <= valid_q;
      end
  end

  always_ff @(posedge clk) pixel_out <= pix;

endmodule : embedding
