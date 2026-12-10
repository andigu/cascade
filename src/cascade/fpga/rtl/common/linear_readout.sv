// linear_readout.sv — the FP32 logit and decision of the tail:
// logit = W_r h + b_r (fp32_dot_tree order), decision = logit > 0.
// LANES = 0: one fp32_dot_tree. LANES > 0: the same tree on LANES DSPFP32s,
// one level at a time.

module linear_readout import decoder_pkg::*, decoder_params_pkg::*, fp32_pkg::*; #(
  parameter int IN = PARAM_GRU_HIDDEN, // hidden dim feeding the readout
  parameter int LANES = 0              // 0: one fp32_dot_tree; else LANES DSPFP32s in turn
)(
  input  logic            clk,
  input  logic            rst_n,
  input  logic            valid_in,
  input  logic [IN*32-1:0] h,
  output logic [31:0]      logit,
  output logic             decision,
  output logic             valid_out
);

  logic [31:0] Wr [IN];
  logic [31:0] br;

  initial begin

    integer ii;

    if (IN != PARAM_GRU_HIDDEN)
      $error("linear_readout dimension must match decoder parameter tables");
    br = decoder_readout_bias();
    for (ii = 0; ii < IN; ii++) Wr[ii] = decoder_readout_weight(ii);
  end

  // the readout weights, packed

  logic [IN*32-1:0] wrow;

  genvar j;

  generate
    for (j = 0; j < IN; j++) begin : g_w  assign wrow[j*32 +: 32] = Wr[j]; end
  endgenerate

  logic [31:0] res; 
  logic vmac;

  if (LANES == 0) begin : g_tree
    fp32_dot_tree #(.N(IN)) u_mac (.clk(clk),
                                   .rst_n(rst_n), 
                                   .valid_in(valid_in),
                                   .a(h), 
                                   .b(wrow), 
                                   .bias(br), 
                                   .result(res), 
                                   .valid_out(vmac)
                                  );
  end else begin : g_lanes
    // The fp32_dot_tree tree on LANES DSPFP32s, one level at a time: the IN
    // products, then each level's pairwise adds, then the bias. Every node is
    // the same multiply-add on the same operands as in the tree.
    localparam int LV = (IN <= 1) ? 0 : $clog2(IN);
    localparam int MACC_LATENCY = FP_LAT;
    localparam int IW = $clog2(IN + 1);
    localparam logic [31:0] FP_ONE = 32'h3F80_0000;
    localparam logic [31:0] FP_NEG_ZERO = 32'h8000_0000;
    // Terms entering level l; level LV + 1 is the bias add.
    function automatic int terms(input int l);
      return (IN + (1 << l) - 1) >> l;
    endfunction
    function automatic int ops(input int l);
      return (l == 0) ? IN : (l <= LV) ? terms(l - 1) / 2 : 1;
    endfunction

    logic [31:0] node [IN];             // the current level, in place
    logic [IN*32-1:0] h_q;
    logic busy, issuing;
    logic [IW-1:0] lvl, op;             // level (0: products) and its next op
    logic [3:0] wait_c;                 // cycles until the level's results land
    logic done_q;
    logic [LANES-1:0] lv_in;
    logic [31:0] la [LANES], lb [LANES], lc [LANES];
    logic [IW-1:0] ldst [LANES];
    logic [31:0] ly [LANES];
    logic [LANES-1:0] lvo;
    logic [IW-1:0] ldst_d [LANES];

    always_ff @(posedge clk) begin
      done_q <= 1'b0;
      if (valid_in) h_q <= h;
      for (int j = 0; j < LANES; j++)
        if (lvo[j]) node[ldst_d[j]] <= ly[j];
      if (!rst_n) begin
        busy <= 1'b0;
        issuing <= 1'b0;
      end else if (valid_in) begin
        busy <= 1'b1;
        issuing <= 1'b1;
        lvl <= '0;
        op <= '0;
      end else if (busy && issuing) begin
        if (int'(op) + LANES >= ops(int'(lvl))) begin
          issuing <= 1'b0;
          wait_c <= 4'(MACC_LATENCY);
        end else op <= op + IW'(LANES);
      end else if (busy) begin
        if (wait_c != 0) wait_c <= wait_c - 1'b1;
        else begin
          // An odd level passes its last term on unchanged.
          if (int'(lvl) >= 1 && int'(lvl) <= LV && terms(int'(lvl) - 1) % 2)
            node[terms(int'(lvl) - 1) / 2] <= node[terms(int'(lvl) - 1) - 1];
          if (int'(lvl) == LV + 1) begin
            busy <= 1'b0;
            done_q <= 1'b1;
          end else begin
            lvl <= lvl + 1'b1;
            op <= '0;
            issuing <= 1'b1;
          end
        end
      end
    end

    // Lane j takes op + j of the level.
    for (genvar j = 0; j < LANES; j++) begin : g_lane
      always_comb begin
        int k;
        k = int'(op) + j;
        lv_in[j] = busy && issuing && k < ops(int'(lvl));
        ldst[j] = IW'(k);
        if (lvl == '0) begin
          la[j] = h_q[(k % IN)*32 +: 32];
          lb[j] = wrow[(k % IN)*32 +: 32];
          lc[j] = FP_NEG_ZERO;
        end else if (int'(lvl) <= LV) begin
          la[j] = FP_ONE;
          lb[j] = node[(2*k) % IN];
          lc[j] = node[(2*k + 1) % IN];
        end else begin
          la[j] = FP_ONE;
          lb[j] = node[0];
          lc[j] = br;
        end
      end
      // One register stage before the DSPFP32. node takes the last results
      // of a level in the cycle that wait_c reaches 0; the next level issues
      // one cycle later and reads them, and the output register reads node[0]
      // after done_q.
      logic lv_q;
      logic [31:0] la_q, lb_q, lc_q;
      logic [IW-1:0] ldst_q;
      always_ff @(posedge clk) begin
        la_q <= la[j];
        lb_q <= lb[j];
        lc_q <= lc[j];
        ldst_q <= ldst[j];
        if (!rst_n) lv_q <= 1'b0; else lv_q <= lv_in[j];
      end
      fp32_macc_hw u_mac (.clk(clk), .rst_n(rst_n), .valid_in(lv_q),
        .a(la_q), .b(lb_q), .c(lc_q), .y(ly[j]), .valid_out(lvo[j]));
      delay_line #(.WIDTH(IW), .DELAY(MACC_LATENCY)) u_dst
        (.clk(clk), .din(ldst_q), .dout(ldst_d[j]));
    end

    assign res = node[0];
    assign vmac = done_q;
  end

  // registered logit and decision
  always_ff @(posedge clk) begin

    if (!rst_n) begin
      valid_out <= 1'b0; decision <= 1'b0; logit <= 32'h0;
    end else begin

      valid_out <= vmac;

      if (vmac) begin

        logit <= res;
        decision <= fp32_gt0(res);

      end
    end
  end

endmodule : linear_readout
