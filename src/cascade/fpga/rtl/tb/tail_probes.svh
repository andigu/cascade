// tail_probes.svh — the probes of the FP32 tail (fp32_tail) in the surface and
// color co-simulation testbenches (tb_decoder_cosim, tb_color_cosim). BB has
// its own tail (bb_tail), which tb_bb_cosim probes.
//
// The including module declares clk and rst_n and defines two macros before
// the `include:
//   TAIL                   the instance that holds the head and the tail;
//   TAIL_LINE(KEY, VALUE)  a statement that writes one trace line.
// The probes are pool, x0 (the dequant), m (the GRU input), h (the GRU state)
// and logit.
always @(posedge clk) if (rst_n) begin
  if (`TAIL.pv === 1'b1) `TAIL_LINE("pool", `TAIL.pooled)
  if (`TAIL.fv === 1'b1) `TAIL_LINE("x0", `TAIL.xf)
  if (`TAIL.g_head.u_tail.u_gru.m_done === 1'b1) `TAIL_LINE("m", `TAIL.g_head.u_tail.u_gru.m)
  if (`TAIL.rv === 1'b1) `TAIL_LINE("h", `TAIL.hs)
  if (`TAIL.ov === 1'b1) `TAIL_LINE("logit", `TAIL.lg)
end
