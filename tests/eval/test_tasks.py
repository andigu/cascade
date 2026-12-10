"""Sinter tasks: the task metadata and DEM, and matching on it."""

import numpy as np
import pymatching
import pytest
from helpers import CODES

from cascade.baselines.matching import CorrelatedMatching
from cascade.eval.tasks import task


def single_faults(dem):
    """Detection events (packed bits) and the observable flip of every fault of a flat DEM."""
    events, flips = [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        det = np.zeros(dem.num_detectors, dtype=bool)
        flip = False
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                det[target.val] ^= True
            elif target.is_logical_observable_id():
                flip ^= True
        events.append(det)
        flips.append(flip)
    return np.packbits(np.array(events), axis=1, bitorder="little"), np.array(flips)


@pytest.mark.parametrize("schedule", [None, "xzzx"], ids=["cx", "xzzx"])
def test_matching_on_the_task_dem_corrects_every_single_fault_at_distance_3(schedule):
    t = task(CODES["surface_d3"], 3, "si1000", 0.001, schedule, "pymatching")
    events, flips = single_faults(t.detector_error_model)
    assert flips.any()  # some faults flip the logical
    matcher = pymatching.Matching.from_detector_error_model(t.detector_error_model)
    predicted = matcher.decode_batch(events, bit_packed_shots=True, bit_packed_predictions=True)
    assert np.array_equal(predicted[:, 0] & 1, flips.astype(np.uint8))


def test_correlated_matching_unpacks_like_the_unpacked_decoder():
    t = task(CODES["surface_d3"], 3, "si1000", 0.01, None, "correlated_pymatching")
    det, _ = t.circuit.compile_detector_sampler(seed=5).sample(500, separate_observables=True)
    packed = np.packbits(det, axis=1, bitorder="little")
    decoder = CorrelatedMatching().compile_decoder_for_dem(dem=t.detector_error_model)
    predicted = decoder.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    matcher = pymatching.Matching.from_detector_error_model(
        t.detector_error_model, enable_correlations=True
    )
    unpacked = matcher.decode_batch(det, enable_correlations=True)
    assert unpacked[:, 0].any()
    assert np.array_equal(predicted[:, 0] & 1, unpacked[:, 0])
