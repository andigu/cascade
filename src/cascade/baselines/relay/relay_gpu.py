"""Relay-BP on the GPU (relay.cu), driven from a stim detector error model.

The decoder samples shots from the DEM in the kernel, or decodes given
syndromes. It uses the Relay-5 parameters of arXiv 2510.21600 by default.
"""

import sys
from pathlib import Path

import numpy as np
import stim

from cascade.extras import require

from .relay_tables import RELAY5, addtab, blocks, build_window, dem_arrays, gamma_table

if sys.platform != "linux":
    raise ImportError("Relay-BP on the GPU needs Linux and a CUDA GPU (cupy)")
cp = require("cupy", "baselines")

SRC = Path(__file__).with_name("relay.cu").read_text()


def dev(a, dtype):
    """Return a contiguous device copy of `a` as `dtype`."""
    return cp.asarray(np.ascontiguousarray(a, dtype=dtype))


def _pack(fields) -> bytes:
    """Pack (format, value) pairs with C struct alignment; P and Q are 8 bytes, f and i are 4."""
    out = bytearray()
    for fmt, v in fields:
        size = 8 if fmt in "PQ" else 4
        out += b"\0" * ((-len(out)) % size)
        out += np.array(
            v, dtype={"P": np.uint64, "Q": np.uint64, "f": np.float32, "i": np.int32}[fmt]
        ).tobytes()
    out += b"\0" * ((-len(out)) % 8)
    return bytes(out)


class RelayGPU:
    """Relay-BP decoder for one DEM, decoded globally.

    The decoder reads each detector's round from coordinate t of the DEM (`torus_coords`) and
    relabels checks and variables by torus translations (`build_window`). Column c of the
    memory-strength table goes to the relabeled variable of c-th lowest DEM index, so DEM
    variable c gets column c, as relay_ref.py does.
    """

    def __init__(self, dem: stim.DetectorErrorModel, **params):
        self.params = {**RELAY5, **params}
        H, prior, full = dem_arrays(dem)
        ncf, nvf = H.shape
        self.nc, self.nv = ncf, nvf
        P = self.params

        (det_of, gv, ctab, vtab), (l, m) = build_window(dem, H)
        G = l * m
        dr = max(map(len, ctab))
        dc = max(map(len, vtab))
        pad = lambda rows, width: np.array([r + [0] * (width - len(r)) for r in rows])
        gam = gamma_table(P["legs"], len(gv), P["gamma_lo"], P["gamma_hi"])[
            :, np.argsort(np.argsort(gv))
        ]
        arrs = [
            dev(det_of, np.int32),
            dev([len(r) for r in ctab], np.int32),
            dev(pad(ctab, dr), np.int32),
            dev([len(r) for r in vtab], np.int32),
            dev(pad(vtab, dc), np.int32),
            dev(gv, np.int32),
            dev(prior[gv], np.float32),
            dev(gam, np.float32),
        ]
        self._keep = arrs  # device arrays that the window struct points to
        # Must match struct Window in relay.cu.
        win_bytes = _pack(
            [("i", len(gv)), ("i", len(det_of)), ("i", len(ctab))]
            + [("P", a.data.ptr) for a in arrs]
        )
        self.addtab = cp.asarray(addtab(l, m))
        self.window = cp.asarray(np.frombuffer(win_bytes, dtype=np.uint8))
        self.buf = {k: cp.asarray(v) for k, v in full.items()}
        nvm, ncm = len(gv), len(det_of)
        sw = (dr + 31) // 32
        threads = self.threads = 512
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        limit = props["sharedMemPerBlockOptin"] - 1024
        words = lambda n: (n + 31) // 32
        # Smallest footprint that fits: packed state and float posteriors, then fp16,
        # then the check state in global memory (big). Packing needs <= 56 edges per check.
        # Modes (half, big, postg), fastest first.
        modes = [
            (False, False, False),
            (False, True, False),
            (True, True, False),
            (False, True, True),
        ]
        for half, auxg, postg in modes:
            if dr > 56 and not auxg:
                continue
            smem = (
                (0 if auxg else 16 * ncm)
                + 4 * (2 * words(nvm) + words(ncf))
                + (0 if postg else (2 if half else 4) * nvm)
                + G * G
            )
            if smem <= limit:
                break
        else:
            raise ValueError(f"problem needs {smem} B of shared memory")
        self.smem, self.half, self.auxg, self.postg = smem, half, auxg, postg
        if props["sharedMemPerMultiprocessor"] // (smem + 1024) < 2:
            threads = self.threads = 1024  # one block per SM: give it all the warps
        defs = {
            "NVM": nvm,
            "NCM": ncm,
            "NVF": nvf,
            "NCF": ncf,
            "NT": threads,
            "SW": sw,
            "DCM": dc,
            "DRM": dr,
            "GG": G,
        }
        opts = tuple(f"-D{k}={v}" for k, v in defs.items()) + ("-std=c++17", "-lineinfo")
        opts += ("-DHALF",) * half + ("-DBIG",) * auxg + ("-DPOSTG",) * postg
        mod = cp.RawModule(code=SRC, options=opts)
        self.kernel = mod.get_function("relay_kernel")
        self.kernel.max_dynamic_shared_size_bytes = self.smem
        self.blocks = blocks(props, self.smem, threads)
        aux_words = 2 * ncm + (ncm * sw + 1) // 2 + ((nvm + 1) // 2 if postg else 0)
        self.aux = cp.zeros(self.blocks * aux_words, dtype=cp.uint64) if auxg else None

    def run(
        self,
        shots: int,
        seed: int = 1,
        syndromes=None,
        true_obs=None,
        per_shot: bool = False,
    ):
        """Decode shots; return (counts, pred_obs, iterations).

        counts = failures, shots, iterations, shots without a converged leg.
        """
        counts = cp.zeros(4, dtype=cp.uint64)
        next_shot = cp.zeros(1, dtype=cp.int32)
        pred = cp.zeros(shots, dtype=cp.uint32) if per_shot else None
        iters = cp.zeros(shots, dtype=cp.int32) if per_shot else None
        if syndromes is not None:
            syndromes = cp.asarray(syndromes, dtype=cp.uint32)
            true_obs = cp.asarray(true_obs, dtype=cp.uint32)
        b, P = self.buf, self.params
        ptr = lambda a: 0 if a is None else a.data.ptr
        # Must match struct Params in relay.cu.
        params = _pack(
            [
                ("P", ptr(self.window)),
                ("P", ptr(b["f_col_ptr"])),
                ("P", ptr(b["f_col_row"])),
                ("P", ptr(b["prob"])),
                ("P", ptr(b["obs"])),
                ("f", P["gamma0"]),
                ("i", P["t0"]),
                ("i", P["tr"]),
                ("i", P["legs"]),
                ("i", P["stop_nconv"]),
                ("P", ptr(syndromes)),
                ("P", ptr(true_obs)),
                ("Q", seed),
                ("i", shots),
                ("P", ptr(next_shot)),
                ("P", ptr(pred)),
                ("P", ptr(iters)),
                ("P", ptr(counts)),
                ("P", ptr(self.aux)),
                ("P", ptr(self.addtab)),
            ]
        )
        params = cp.asarray(np.frombuffer(params, dtype=np.uint8))
        self.kernel((self.blocks,), (self.threads,), (params,), shared_mem=self.smem)
        cp.cuda.Device().synchronize()
        get = lambda a: None if a is None else a.get()
        return counts.get(), get(pred), get(iters)


def pack_bits(bits: np.ndarray) -> np.ndarray:
    """Pack (shots, n) bits into (shots, ceil(n / 32)) uint32, bit i of word i // 32 = bit i."""
    shots, n = bits.shape
    padded = np.zeros((shots, (n + 31) // 32 * 32), dtype=np.uint8)
    padded[:, :n] = bits
    return np.packbits(padded, axis=1, bitorder="little").view(np.uint32)
