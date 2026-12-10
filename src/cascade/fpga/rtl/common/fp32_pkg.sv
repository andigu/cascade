// fp32_pkg.sv — FP32 constants and functions: conversions, soft operators
// for synthesis, and exact operators for simulation.
package fp32_pkg;

  // Cycles of one FP32 multiply-add (fp32_macc_hw): the C_Latency that
  // synthesis pins on fp_macc_ip (cascade/fpga/synth/common/common.tcl create_fp_ips).
  // Every DSPFP32 operation of the tail takes FP_LAT cycles.
  localparam int FP_LAT = 4;

  // signed integer -> fp32
  function automatic logic [31:0] fp32_from_int(input logic signed [31:0] x);

    logic s;
    logic [31:0] mag, sh;
    logic [7:0]  e;
    integer msb; 
    integer i;

    if (x == 0) return 32'h0000_0000;
    s = x[31];
    mag = s ? (-x) : x;                 // absolute value
    msb = 0;

    for (i = 0; i < 32; i = i + 1) if (mag[i]) msb = i;   // highest set bit
    if (msb >= 23) sh = mag >> (msb - 23);
    else sh = mag << (23 - msb);
    e = 8'(127 + msb);
    return {s, e, sh[22:0]};

  endfunction

  // fp32 multiply, truncating; zero or subnormal operands give signed 0
  function automatic logic [31:0] fp32_mul(input logic [31:0] a, input logic [31:0] b);

    logic sa, sb, sy;
    logic [7:0] ea, eb, ey;
    logic [22:0] ma, mb, my;
    logic [23:0] mant_a, mant_b;
    logic [47:0] prod;
    integer exp;

    sa = a[31]; 
    ea = a[30:23]; 
    ma = a[22:0];

    sb = b[31]; 
    eb = b[30:23]; 
    mb = b[22:0];

    sy = sa ^ sb;

    if (ea == 0 || eb == 0) return {sy, 31'b0}; // zero/denormal:signed 0

    mant_a = {1'b1, ma};
    mant_b = {1'b1, mb};
    prod = 48'(mant_a) * 48'(mant_b);                // [2^46, 2^48)
    exp = int'(ea) + int'(eb) - 127;

    if (prod[47]) begin my = prod[46:24]; exp = exp + 1; end // normalize (>=2)
    else begin my = prod[45:23]; end
    if (exp >= 255) return {sy, 8'hFE, 23'h7FFFFF}; // overflow -> max normal
    if (exp <= 0)   return {sy, 31'b0};  // underflow -> zero

    ey = 8'(exp);

    return {sy, ey, my};
  endfunction

  // fp32 add, truncating
  function automatic logic [31:0] fp32_add(input logic [31:0] a, input logic [31:0] b);
    
    logic sa, sb, sy;
    logic [7:0] ea, eb, e_big, e_small, ey, diff;
    logic [22:0] ma, mb, m_big, m_small, my;
    logic a_ge_b;
    logic [26:0] big_ext, small_ext, small_sh, diffm, norm;
    logic [27:0] sum28;
    integer exp_i, lead, i, sh;

    sa = a[31]; 
    ea = a[30:23]; 
    ma = a[22:0];

    sb = b[31]; 
    eb = b[30:23]; 
    mb = b[22:0];

    if (ea == 0 && eb == 0) return 32'h0; // both zero/denormal
    if (ea == 0) return b;
    if (eb == 0) return a;

    //larger magnitude operand 
    a_ge_b = (ea > eb) || ((ea == eb) && (ma >= mb));
    if (a_ge_b) begin sy=sa; e_big=ea; m_big=ma; e_small=eb; m_small=mb; end
    else begin sy=sb; e_big=eb; m_big=mb; e_small=ea; m_small=ma; end
    diff = e_big - e_small;

    big_ext = {1'b1, m_big,   3'b000}; // leading 1 at bit 26
    small_ext = {1'b1, m_small, 3'b000};
    small_sh = (diff >= 27) ? 27'b0 : (small_ext >> diff);

    if (sa == sb) begin // same sign: add
      sum28 = {1'b0, big_ext} + {1'b0, small_sh};

      if (sum28[27]) begin my = sum28[26:4]; exp_i = int'(e_big) + 1; end
      else begin my = sum28[25:3]; exp_i = int'(e_big);     end

      if (exp_i >= 255) return {sy, 8'hFE, 23'h7FFFFF};
      ey = 8'(exp_i);
      return {sy, ey, my};

    end else begin // opposite sign: subtract
      diffm = big_ext - small_sh;

      if (diffm == 0) return 32'h0;
      lead = 0;

      for (i = 0; i < 27; i = i + 1) if (diffm[i]) lead = i;
      sh = 26 - lead;
      norm = diffm << sh;
      exp_i = int'(e_big) - sh;

      if (exp_i <= 0) return {sy, 31'b0};
      ey = 8'(exp_i);
      return {sy, ey, norm[25:3]};

    end

  endfunction

  // The leaky activation of the tail, slope 2^-LEAKY_SHIFT: a negative value
  // drops its exponent by LEAKY_SHIFT, and a result below the normal range
  // flushes to signed zero (fp32_ftz of the exact product). Values with the
  // sign bit clear, +0 included, pass unchanged; -0 stays -0.
  localparam int LEAKY_SHIFT = 3;
  function automatic logic [31:0] fp32_leaky(input logic [31:0] a);
    if (!a[31]) return a;
    if (a[30:23] <= 8'(LEAKY_SHIFT)) return 32'h8000_0000;
    return {1'b1, a[30:23] - 8'(LEAKY_SHIFT), a[22:0]};
  endfunction

  // a > 0: sign clear and not +0
  function automatic logic fp32_gt0(input logic [31:0] a);
    return (a[31] == 1'b0) && (a[30:0] != 31'b0);
  endfunction

  // Flush a subnormal (exponent field 0) to signed zero, as the AMD
  // Floating-Point IP does.
  function automatic logic [31:0] fp32_ftz(input logic [31:0] x);
    return (x[30:23] == 8'd0) ? {x[31], 31'b0} : x;
  endfunction

  // ---- Simulation-only exact IEEE-754 single arithmetic ----------------------
  // The functions compute in `real` (double). A double holds an fp32 product
  // exactly, and one rounding of a
  // double sum to fp32 equals the correctly rounded fp32 sum (53 >= 2*24+2).
  // Rounding is to nearest, ties to even; fp32_ftz then flushes subnormals.

  function automatic real fp32_to_real(input logic [31:0] x);
    if (x[30:23] == 8'd0)                       // zero or subnormal
      return (x[31] ? -1.0 : 1.0) * $itor(x[22:0]) * (2.0 ** -149);
    if (x[30:23] == 8'hFF)                      // infinity or NaN
      return $bitstoreal({x[31], 11'h7FF, x[22:0], 29'b0});
    return $bitstoreal({x[31], 11'(x[30:23]) + 11'd896, x[22:0], 29'b0});
  endfunction

  // Shift sig right by `shift` bits and round to nearest, ties to even.
  function automatic logic [63:0] round_shift(input logic [63:0] sig, input int shift);
    logic [63:0] kept, rest, half;
    kept = sig >> shift;
    rest = sig & ((64'd1 << shift) - 1);
    half = 64'd1 << (shift - 1);
    return kept + 64'((rest > half) || (rest == half && kept[0]));
  endfunction

  function automatic logic [31:0] real_to_fp32(input real r);
    logic [63:0] d, sig, k;
    int exp32;
    d = $realtobits(r);
    if (d[62:52] == 11'h7FF)                    // infinity or NaN
      return {d[63], 8'hFF, (d[51:0] != 0) ? 23'h400000 : 23'h0};
    sig = {11'b0, (d[62:52] != 0), d[51:0]};    // 53-bit significand
    exp32 = int'(d[62:52]) - 896;               // fp32 exponent field if normal
    if (exp32 <= 0) begin
      // Subnormal: the value is k * 2^-149. A carry into bit 23 gives the
      // smallest normal number, which the same encoding represents.
      if (29 + 1 - exp32 > 54) return {d[63], 31'b0};
      k = round_shift(sig, 29 + 1 - exp32);
      return {d[63], k[30:0]};
    end
    k = round_shift(sig, 29);
    if (k[24]) begin k = k >> 1; exp32++; end
    if (exp32 >= 255) return {d[63], 8'hFF, 23'b0};
    return {d[63], 8'(exp32), k[22:0]};
  endfunction

  function automatic logic [31:0] fp32_mul_exact(input logic [31:0] a, input logic [31:0] b);
    return fp32_ftz(real_to_fp32(fp32_to_real(a) * fp32_to_real(b)));
  endfunction

  function automatic logic [31:0] fp32_add_exact(input logic [31:0] a, input logic [31:0] b);
    return fp32_ftz(real_to_fp32(fp32_to_real(a) + fp32_to_real(b)));
  endfunction

endpackage : fp32_pkg
