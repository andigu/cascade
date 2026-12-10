// The packages of the shared library (common/). Every flow reads the file lists in this order
// (paths relative to cascade/fpga/rtl):
//   1. common_pkg.f                       the shared packages (no import of the generated package)
//   2. the generated decoder_params_pkg.sv (imports decoder_pkg)
//   3. common.f                           the shared modules (they may import decoder_params_pkg)
//   4. surface.f, color.f or bb.f         the code's package first, then its modules
//   5. the generated cores/*/*.v
common/decoder_pkg.sv
common/fp32_pkg.sv
