"""relay_bp on DEM samples, with the parameters and memory strengths of the GPU decoder."""

import numpy as np
import stim

from cascade.extras import require

from .relay_tables import RELAY5, detector_error_model_to_check_matrices, gamma_table

relay_bp = require("relay_bp", "baselines")


def pack(bits: np.ndarray) -> np.ndarray:
    """Pack (shots, k <= 32) bits into one uint32 per shot, bit i = column i."""
    return (
        (bits.astype(np.uint64) << np.arange(bits.shape[1], dtype=np.uint64))
        .sum(1)
        .astype(np.uint32)
    )


def decode(dem: stim.DetectorErrorModel, dets: np.ndarray, f64: bool = False) -> tuple:
    """Decode (shots, detectors) bits with relay_bp; return (pred_obs, iterations) per shot.

    The decoder takes the Relay-BP parameters and memory strengths of RelayGPU, in fp32 (or fp64
    with `f64`).
    """
    cm = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
    P = RELAY5
    gammas = gamma_table(P["legs"], cm.check_matrix.shape[1], P["gamma_lo"], P["gamma_hi"])
    decoder = (relay_bp.RelayDecoderF64 if f64 else relay_bp.RelayDecoderF32)(
        cm.check_matrix,
        error_priors=cm.priors,
        alpha=0.0,
        gamma0=P["gamma0"],
        pre_iter=P["t0"],
        num_sets=P["legs"],
        set_max_iter=P["tr"],
        explicit_gammas=gammas,
        stop_nconv=P["stop_nconv"],
    )
    runner = relay_bp.ObservableDecoderRunner(
        decoder, cm.observables_matrix, include_decode_result=True
    )
    res = runner.decode_observables_detailed_batch(dets.astype(np.uint8), parallel=True)
    pred = pack(np.array([r.observables for r in res]))
    return pred, np.array([r.iterations for r in res], dtype=np.int32)
