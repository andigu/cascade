"""Correlated pymatching as a sinter decoder."""

import numpy as np
import pymatching
import sinter
import stim


class CorrelatedMatching(sinter.Decoder):
    """pymatching with correlated matching."""

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        return _CompiledCorrelatedMatching(
            pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
        )


class _CompiledCorrelatedMatching(sinter.CompiledDecoder):
    def __init__(self, matcher: pymatching.Matching):
        self.matcher = matcher

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        return self.matcher.decode_batch(
            bit_packed_detection_event_data,
            bit_packed_shots=True,
            bit_packed_predictions=True,
            enable_correlations=True,
        )
