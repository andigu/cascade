// stream_pipe.sv — DEPTH register stages on a stream: valid, data and meta.
//
// Stage k registers {meta, data} in g_st[k].g_reg.d_q
// (data in the low bits) and the valid in g_st[k].g_reg.v_q. The register
// names are the same for every parameter set, so the floorplan scripts find
// stage k by its index.
//
// KEEP_MASK bit k sets the attributes of stage k:
//   1: DONT_TOUCH + KEEP (an SLR crossing stage);
//   0: SHREG_EXTRACT = "NO".
// The instances that need keep_hierarchy set it.
//
// The data registers have no reset; the valid registers reset to 0.
// META_W = 0 means no meta (in_meta and out_meta are then unused).

module stream_pipe #(
  parameter int W = 8,
  parameter int META_W = 0,
  parameter int DEPTH = 1,
  parameter int KEEP_MASK = 0
)(
  input  logic                                clk,
  input  logic                                rst_n,
  input  logic                                in_valid,
  input  logic [W-1:0]                        in_data,
  input  logic [(META_W > 0 ? META_W : 1)-1:0] in_meta,
  output logic                                out_valid,
  output logic [W-1:0]                        out_data,
  output logic [(META_W > 0 ? META_W : 1)-1:0] out_meta,
  output logic [DEPTH-1:0]                    stage_valid
);
  localparam int DW = W + META_W;
  initial if (DEPTH < 1)
    $error("stream_pipe: DEPTH must be at least 1");

  logic [DW-1:0] din;
  logic [DW-1:0] sd [DEPTH+1];
  logic          sv [DEPTH+1];

  if (META_W > 0) begin : g_meta
    assign din = {in_meta, in_data};
    assign {out_meta, out_data} = sd[DEPTH];
  end else begin : g_nometa
    assign din = in_data;
    assign out_meta = '0;
    assign out_data = sd[DEPTH];
  end
  assign sd[0] = din;
  assign sv[0] = in_valid;
  assign out_valid = sv[DEPTH];

  for (genvar k = 0; k < DEPTH; k++) begin : g_st
    if (((KEEP_MASK >> k) & 1) != 0) begin : g_reg
      (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic [DW-1:0] d_q;
      (* DONT_TOUCH = "TRUE", KEEP = "TRUE" *) logic v_q;
      always_ff @(posedge clk) begin
        d_q <= sd[k];
        if (!rst_n) v_q <= 1'b0;
        else v_q <= sv[k];
      end
      assign sd[k+1] = d_q;
      assign sv[k+1] = v_q;
    end else begin : g_reg
      (* SHREG_EXTRACT = "NO" *) logic [DW-1:0] d_q;
      (* SHREG_EXTRACT = "NO" *) logic v_q;
      always_ff @(posedge clk) begin
        d_q <= sd[k];
        if (!rst_n) v_q <= 1'b0;
        else v_q <= sv[k];
      end
      assign sd[k+1] = d_q;
      assign sv[k+1] = v_q;
    end
    assign stage_valid[k] = sv[k+1];
  end

endmodule : stream_pipe
