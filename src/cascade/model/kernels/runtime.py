"""The runtime that the kernels share: device queries, and the NVRTC compile, driver-API
launch and operator registration of the CUDA kernels.

`num_sms`, `smem_limit` and `capability` read the properties of a CUDA device. Every CUDA C++
kernel of `kernels` compiles with NVRTC at first use and launches through the CUDA driver API on
the current PyTorch stream. The module also holds the device helpers that kernel families share
(`HDR`, `CONV_HDR`, `INT_HDR`) and `CTYPE`, the C type of each tensor dtype.
"""

import ctypes
import functools
import logging
import struct
from pathlib import Path

import torch

from cascade.model.quant.hardware import LEAKY_SHIFT, WIDE_SHIFT


@functools.cache
def _num_sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def num_sms(device: torch.device | int | None = None) -> int:
    """Return the number of SMs of a CUDA device (default: the current one)."""
    if isinstance(device, torch.device):
        device = device.index
    return _num_sms(torch.cuda.current_device() if device is None else device)


@functools.cache
def _smem_limit(index: int) -> int:
    return torch.cuda.get_device_properties(index).shared_memory_per_block_optin


def smem_limit(device: torch.device | int | None = None) -> int:
    """Return the opt-in shared memory per block, in bytes, of a CUDA device."""
    if isinstance(device, torch.device):
        device = device.index
    return _smem_limit(torch.cuda.current_device() if device is None else device)


@functools.cache
def _capability(index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(index)


def capability(device: torch.device | int | None = None) -> tuple[int, int]:
    """Return the compute capability (major, minor) of a CUDA device (default: the current one)."""
    if isinstance(device, torch.device):
        device = device.index
    return _capability(torch.cuda.current_device() if device is None else device)


log = logging.getLogger(__name__)
_modules = {}


def _lib(pattern: str, name: str):
    import nvidia

    for d in nvidia.__path__:
        for p in sorted(Path(d).glob(pattern)):
            return ctypes.CDLL(p)
    return ctypes.CDLL(name)


def _driver():
    lib = ctypes.CDLL("libcuda.so.1")
    u = ctypes.c_uint
    lib.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        u,
        u,
        u,
        u,
        u,
        u,
        u,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    return lib


@functools.cache
def _load():
    """(NVRTC, driver) libraries, loaded once. A failed load raises and is retried at the next call."""
    return _lib("cuda_nvrtc/lib/libnvrtc.so.*", "libnvrtc.so"), _driver()


def _check(res, what):
    if res != 0:
        raise RuntimeError(f"{what} failed with error {res}")


def _compile(src: str, defines: dict, arch: str) -> bytes:
    nvrtc = _load()[0]
    prog = ctypes.c_void_p()
    _check(
        nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"kernel.cu", 0, None, None),
        "nvrtcCreateProgram",
    )
    # -default-device compiles the generic lambdas of the kernels (templates) as device code.
    opts = [f"--gpu-architecture={arch}".encode(), b"-std=c++17", b"-default-device"]
    opts += [f"-D{k}={v}".encode() for k, v in defines.items()]
    res = nvrtc.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
    if res != 0:
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("NVRTC: " + log.value.decode())
    size = ctypes.c_size_t()
    _check(nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size)), "nvrtcGetCUBINSize")
    cubin = ctypes.create_string_buffer(size.value)
    _check(nvrtc.nvrtcGetCUBIN(prog, cubin), "nvrtcGetCUBIN")
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return cubin.raw


def function(device: torch.device, name: str, defines: dict, src: str, smem: int = 0):
    """Kernel `name` of `src` for these defines on `device`, compiled and loaded once.

    smem is the dynamic shared memory of each launch in bytes. The function
    allows that much, which may exceed the default limit of 48 KB.
    """
    key = (device.index, name, src, tuple(sorted(defines.items())), smem)
    fn = _modules.get(key)
    if fn is None:
        cuda = _load()[1]
        major, minor = capability(device)
        cubin = _compile(src, defines, f"sm_{major}{minor}")
        with torch.cuda.device(device):
            torch.cuda.current_stream().synchronize()  # the runtime makes the primary context current
            mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
            _check(cuda.cuModuleLoadData(ctypes.byref(mod), cubin), "cuModuleLoadData")
            _check(
                cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()),
                "cuModuleGetFunction",
            )
            if smem:
                # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                _check(cuda.cuFuncSetAttribute(fn, 8, smem), "cuFuncSetAttribute")
        _modules[key] = fn
    return fn


def launch(fn, grid, ptrs, ints, device, smem: int = 0, threads: int = 128):
    """Launch `fn` with `threads` threads per block and smem bytes of dynamic shared memory
    on the current stream. grid is (x, y) or (x, y, z). The arguments are the tensor
    pointers, then the ints, packed in one buffer.
    """
    buf = ctypes.create_string_buffer(
        struct.pack(f"{len(ptrs)}Q{len(ints)}i", *[p.data_ptr() for p in ptrs], *ints)
    )
    size = ctypes.c_size_t(len(buf) - 1)
    # CU_LAUNCH_PARAM_BUFFER_POINTER, buf, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 0)
    stream = torch._C._cuda_getCurrentRawStream(device.index)

    def run():
        return _load()[1].cuLaunchKernel(
            fn,
            grid[0],
            grid[1],
            grid[2] if len(grid) > 2 else 1,
            threads,
            1,
            1,
            smem,
            stream,
            None,
            extra,
        )

    res = run()
    if res == 201:
        # CUDA_ERROR_INVALID_CONTEXT: a thread that has made no CUDA runtime call yet (the autograd
        # engine's thread, for one) has no current context. A runtime call makes the primary
        # context current, as in `function`.
        torch.cuda.current_stream(device).query()
        res = run()
    _check(res, "cuLaunchKernel")


@functools.cache
def _available() -> bool:
    try:
        _load()
    except (OSError, ImportError) as e:
        log.warning("The CUDA kernels cannot run: %r", e)
        return False
    return True


@torch.compiler.assume_constant_result
def available() -> bool:
    """Return True when the kernels can run on the current CUDA device: its compute capability
    is 8.0 or newer, and NVRTC and the driver library load. Every dispatch of `kernels` checks it.

    The first call logs why the libraries do not load. torch.compile takes the
    result as a constant, so a call in a model's forward costs nothing.
    """
    return torch.cuda.is_available() and capability() >= (8, 0) and _available()


# The operators have no autograd; the fused block calls them in its forward and backward.
# A plain Library registration costs less CPU time per call than torch.library.custom_op.
_lib_ops = torch.library.Library("cascade", "FRAGMENT")


def op(schema: str, impl, fake):
    """Register `impl` (CUDA) and `fake` for `schema` in the cascade namespace; return the op."""
    name = schema[: schema.index("(")]
    _lib_ops.define(schema)
    _lib_ops.impl(name, impl, "CUDA")
    torch.library.register_fake(f"cascade::{name}", fake, lib=_lib_ops)
    return getattr(torch.ops.cascade, name).default


# The C type of each tensor dtype in a kernel source.
CTYPE = {torch.int8: "signed char", torch.bfloat16: "unsigned short", torch.float32: "float"}

# bf16 pair (lo, hi), round to nearest.
BF16_PACK = r"""
__device__ __forceinline__ unsigned pack(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
"""

# The device helpers that the stencil convolutions (`conv.grid`, `conv.tanner`) share: bf16
# conversions, the rounding to the output dtype, and the four-channel loads V4.
CONV_HDR = r"""
__device__ __forceinline__ float bf2f(unsigned h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ unsigned short f2bf(float f) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float rnd(unsigned short*, float v) { return bf2f(f2bf(v)); }
__device__ __forceinline__ float rnd(float*, float v) { return v; }

// Four consecutive channels: a raw load, a zero, then the conversion to fp32.
template <typename T> struct V4;
template <> struct V4<signed char> {
    typedef int raw;
    static __device__ __forceinline__ raw load(const signed char* p) { return __ldg((const int*)p); }
    static __device__ __forceinline__ raw zero() { return 0; }
    static __device__ __forceinline__ float4 cvt(raw r) {
        return make_float4((float)((r << 24) >> 24), (float)((r << 16) >> 24), (float)((r << 8) >> 24), (float)(r >> 24));
    }
};
template <> struct V4<unsigned short> {
    typedef uint2 raw;
    static __device__ __forceinline__ raw load(const unsigned short* p) { return __ldg((const uint2*)p); }
    static __device__ __forceinline__ raw zero() { return make_uint2(0u, 0u); }
    static __device__ __forceinline__ float4 cvt(raw r) {
        return make_float4(bf2f(r.x & 0xffffu), bf2f(r.x >> 16), bf2f(r.y & 0xffffu), bf2f(r.y >> 16));
    }
};
template <> struct V4<float> {
    typedef float4 raw;
    static __device__ __forceinline__ raw load(const float* p) { return __ldg((const float4*)p); }
    static __device__ __forceinline__ raw zero() { return make_float4(0.f, 0.f, 0.f, 0.f); }
    static __device__ __forceinline__ float4 cvt(raw r) { return r; }
};
"""

# The device helpers that the row kernels (`row_fwd`, `row_bwd`, `row_bwd_wide`) share: bf16
# mma.sync, ldmatrix, cp.async, packing and rounding. Each of their sources is HDR + its own text.
HDR = (
    r"""
__device__ __forceinline__ float rcp(float b) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(b));
    return r;
}
// a / b as Triton computes it (div.full.f32), with rb = rcp(b).
__device__ __forceinline__ float fdiv(float a, float rb) { return __fmul_rn(a, rb); }
// Round half to even for |v| < 2^22; a larger |v| keeps its sign and stays >= 2^22.
__device__ __forceinline__ float rnd(float v) { return __fsub_rn(__fadd_rn(v, 12582912.f), 12582912.f); }
__device__ __forceinline__ float clamp8(float r) { return fminf(fmaxf(r, -128.f), 127.f); }
"""
    + BF16_PACK
    + r"""
// Code p (0 or 1) of the packed pair cu as fp32, exactly: the byte, biased by 128, becomes the low
// mantissa byte of 2^23, and the subtraction removes 2^23 + 128. A permute and an add replace the
// conversion, which runs at a quarter of the FMA rate on the A100.
__device__ __forceinline__ float i8f(unsigned cu, int p) {
    return __uint_as_float(__byte_perm(cu ^ 0x8080u, 0x4B000000u, 0x7650 + p)) - 8388736.f;
}
__device__ __forceinline__ float lo16(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi16(unsigned u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// fp16 pairs: the LSQ terms that the backward kernels keep from the forward stages.
__device__ __forceinline__ unsigned packh(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ float loh(unsigned u) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short)(u & 0xffffu)));
    return f;
}
__device__ __forceinline__ float hih(unsigned u) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short)(u >> 16)));
    return f;
}
__device__ __forceinline__ void ldm(unsigned (&r)[4], const unsigned short* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldmt(unsigned (&r)[4], const unsigned short* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(d), "l"(src), "r"(valid ? 8 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
// B fragments of two n-blocks (n0, n0 + 8) for k-chunk k0 of B = S (row-major k x n, stride ld).
__device__ __forceinline__ void b_kn(unsigned (&r)[4], const unsigned short* s, int ld, int k0, int n0, int lane) {
    const int mat = lane >> 3, i = lane & 7;
    ldmt(r, s + (k0 + i + (mat & 1) * 8) * ld + n0 + (mat >> 1) * 8);
}
"""
)

# The shifts of the integer datapath (`quant.hardware`), the INT8 clamp and the leaky activation,
# which every integer kernel (`integer.surface`, `integer.color`, `integer.bb`) splices in.
INT_OPS = f"""
#define WIDE_SHIFT {WIDE_SHIFT}
#define LEAKY_SHIFT {LEAKY_SHIFT}
__device__ __forceinline__ int clamp8(int v) {{ return min(max(v, -128), 127); }}
// The leaky activation before the clamp: r >> LEAKY_SHIFT (a floor) where r < 0. max(r, r >> s)
// is r for r >= 0 and r >> s for r < 0.
__device__ __forceinline__ int leaky(int r) {{ return max(r, r >> LEAKY_SHIFT); }}
"""

# The device helpers that the integer kernels (`integer.surface`, `integer.color`) share: INT8
# mma.sync, loads, saturation, requant, the leaky activation, cp.async, A fragments and tile
# products. copy_words reads NT. Each source splices INT_HDR in after its defines.
INT_HDR = (
    INT_OPS
    + r"""
__device__ __forceinline__ void mma32(int (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16(int (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ unsigned ld32(const unsigned char* p) { return *(const unsigned*)p; }
__device__ __forceinline__ uint2 ld64(const unsigned char* p) { return *(const uint2*)p; }
// Saturate a and b to INT8 and pack them as b | a << 8 | c << 16.
__device__ __forceinline__ unsigned packsat(int a, int b, unsigned c) {
    unsigned d;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// A requant packed as offset * 256 + shift.
__device__ __forceinline__ int rshift(int acc, int q) { return (acc + (q >> 8)) >> (q & 0xff); }
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }

// A fragments of a 16-row tile with K columns; row r of the tile starts at buf + r * S.
template <int K, int S, int N>
__device__ __forceinline__ void load_a(unsigned (&a)[N], const unsigned char* buf, int gid, int tig) {
    const unsigned char* p = buf + gid * S + 4 * tig;
    #pragma unroll
    for (int kb = 0; kb < K / 32; kb++) {
        a[4 * kb] = ld32(p + 32 * kb);
        a[4 * kb + 1] = ld32(p + 8 * S + 32 * kb);
        a[4 * kb + 2] = ld32(p + 32 * kb + 16);
        a[4 * kb + 3] = ld32(p + 8 * S + 32 * kb + 16);
    }
    if (K % 32) {
        a[4 * (K / 32)] = ld32(p + 32 * (K / 32));
        a[4 * (K / 32) + 1] = ld32(p + 8 * S + 32 * (K / 32));
    }
}

// Accumulate one n-tile of A times B into d; b holds this lane's B words of the n-tile.
template <int K, int N, int R>
__device__ __forceinline__ void tile_mma(int (&d)[4], const unsigned (&a)[N], const unsigned (&b)[R]) {
    #pragma unroll
    for (int kb = 0; kb < K / 32; kb++)
        mma32(d, a[4 * kb], a[4 * kb + 1], a[4 * kb + 2], a[4 * kb + 3], b[2 * kb], b[2 * kb + 1]);
    if (K % 32) mma16(d, a[4 * (K / 32)], a[4 * (K / 32) + 1], b[2 * (K / 32)]);
}

__device__ __forceinline__ void copy_words(unsigned* dst, const unsigned* __restrict__ src, int n) {
    for (int i = threadIdx.x; i < n; i += NT) dst[i] = src[i];
}
"""
)
