"""Union-find decoder (uf.cpp, ported from Helios) as the sinter decoder uf_helios.

The decoding graph is the one pymatching builds from the detector error
model, so the union-find decoder sees the same edges, merged parallel edges
and observables as the MWPM baseline. Every edge has weight 2, as in Helios.
The library builds into $CASCADE_BUILD/baselines (default build/baselines).
"""

import ctypes as C
import os
import subprocess
from pathlib import Path

import numpy as np
import pymatching
import sinter
import stim

import cascade

SRC = Path(__file__).resolve().with_name("uf.cpp")
BUILD = cascade.BUILD / "baselines"
I32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
U64 = np.ctypeslib.ndpointer(np.uint64, flags="C_CONTIGUOUS")
U8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")


def build() -> Path:
    """Compile uf.cpp to a shared library if the library is older than the source."""
    lib = BUILD / "libuf.so"
    if not lib.exists() or lib.stat().st_mtime < SRC.stat().st_mtime:
        lib.parent.mkdir(parents=True, exist_ok=True)
        tmp = lib.with_suffix(f".{os.getpid()}.so")  # sinter workers may build at once
        cxx = os.environ.get("CXX", "g++")
        subprocess.run(
            [cxx, "-O3", "-shared", "-fPIC", "-std=c++17", str(SRC), "-o", str(tmp)], check=True
        )
        tmp.replace(lib)
    return lib


_lib = None


def lib() -> C.CDLL:
    """Return the loaded library and declare its functions."""
    global _lib
    if _lib is None:
        _lib = C.CDLL(str(build()))
        _lib.uf_create.restype = C.c_void_p
        _lib.uf_create.argtypes = [C.c_int, C.c_int, I32, I32, I32, U64]
        _lib.uf_free.argtypes = [C.c_void_p]
        _lib.uf_decode_batch.argtypes = [C.c_void_p, C.c_int, U8, C.c_int, U8, C.c_int]
    return _lib


class UnionFind:
    """One decoding graph: edges (a, b) with b = -1 at the boundary, integer weights, observable masks."""

    def __init__(self, n_nodes: int, a, b, w, obs):
        arrs = [
            np.ascontiguousarray(x, dtype=t)
            for x, t in ((a, np.int32), (b, np.int32), (w, np.int32), (obs, np.uint64))
        ]
        assert (arrs[2] >= 1).all()
        self.lib = lib()
        self.h = self.lib.uf_create(n_nodes, len(arrs[0]), *arrs)

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.uf_free(self.h)

    def decode_bit_packed(self, dets: np.ndarray, num_obs: int) -> np.ndarray:
        """Bit-packed observable predictions for bit-packed detection events."""
        dets = np.ascontiguousarray(dets, dtype=np.uint8)
        obs_bytes = (num_obs + 7) // 8
        pred = np.zeros((dets.shape[0], obs_bytes), dtype=np.uint8)
        self.lib.uf_decode_batch(self.h, dets.shape[0], dets, dets.shape[1], pred, obs_bytes)
        return pred


def from_dem(dem: stim.DetectorErrorModel) -> UnionFind:
    """Union-find on pymatching's graph of dem, with Helios's weight 2 on every edge."""
    m = pymatching.Matching.from_detector_error_model(dem)
    a, b, obs = [], [], []
    for u, v, data in m.edges():
        a.append(u)
        b.append(-1 if v is None else v)
        obs.append(sum(1 << f for f in data["fault_ids"]))
    return UnionFind(dem.num_detectors, a, b, np.full(len(a), 2), obs)


class UFDecoder(sinter.Decoder):
    """sinter decoder of Helios's union-find (unweighted)."""

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        return _Compiled(from_dem(dem), dem.num_observables)


class _Compiled(sinter.CompiledDecoder):
    def __init__(self, uf: UnionFind, num_obs: int):
        self.uf, self.num_obs = uf, num_obs

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        return self.uf.decode_bit_packed(bit_packed_detection_event_data, self.num_obs)


DECODERS = {"uf_helios": UFDecoder()}
