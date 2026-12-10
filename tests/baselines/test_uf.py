"""The union-find decoder (uf.cpp) against the true observable and pymatching."""

import numpy as np
import pymatching
import pytest
import stim

from cascade.baselines import uf
from cascade.simulate.circuits import memory
from cascade.simulate.codes import SurfaceCode


@pytest.fixture(autouse=True)
def _build(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(uf, "BUILD", tmp_path_factory.getbasetemp() / "uf")


def _easy_shots(dem: stim.DetectorErrorModel, weight: int, shots: int, seed: int):
    """Detection events and observable flips of `shots` sums of `weight` distinct graphlike errors."""
    errors = [e for e in dem.flattened() if e.type == "error"]
    rng = np.random.default_rng(seed)
    dets = np.zeros((shots, dem.num_detectors), dtype=np.uint8)
    obs = np.zeros((shots, dem.num_observables), dtype=np.uint8)
    for s in range(shots):
        for k in rng.choice(len(errors), size=weight, replace=False):
            for t in errors[k].targets_copy():
                if t.is_relative_detector_id():
                    dets[s, t.val] ^= 1
                elif t.is_logical_observable_id():
                    obs[s, t.val] ^= 1
    return dets, obs


def test_uf_corrects_every_error_within_half_the_distance():
    """On a code-capacity-like DEM (d = 5, one round, depolarizing), UF and MWPM both return the
    true observable for every sum of at most (d - 1) / 2 errors, and so agree with each other."""
    d = 5
    dem = memory(SurfaceCode(d), 1, "depolarizing", 1e-3).circuit.detector_error_model(
        decompose_errors=True
    )
    decoder = uf.from_dem(dem)
    matching = pymatching.Matching.from_detector_error_model(dem)
    for weight in range(1, (d - 1) // 2 + 1):
        dets, obs = _easy_shots(dem, weight, 200, seed=weight)
        packed = np.packbits(dets, axis=1, bitorder="little")
        pred = np.unpackbits(decoder.decode_bit_packed(packed, dem.num_observables), axis=1,
                             bitorder="little")[:, : dem.num_observables]  # fmt: skip
        assert np.array_equal(pred, obs), weight
        assert np.array_equal(matching.decode_batch(dets), obs), weight
