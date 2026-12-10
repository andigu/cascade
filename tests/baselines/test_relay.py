"""Relay-BP on the GPU (relay.cu) against the CPU relay-bp package on the same DEM and shots.

Both decoders run the same algorithm with the same parameters and memory strengths. Relay-BP
amplifies a change in the last bit of a message, so two correct implementations that sum in a
different order part on some shots. relay_bp in fp32 and in fp64 measures that floor: the share
of shots on which their predictions or iteration counts differ. The GPU decoder must part from
relay_bp fp32 no more often than twice that floor. A changed parameter, memory strength or update
rule parts on most shots.
"""

import pytest
import torch

pytest.importorskip("cupy")
pytest.importorskip("relay_bp")
pytest.importorskip("beliefmatching")

from cascade.baselines.__main__ import relay_task
from cascade.baselines.relay.relay_gpu import RelayGPU, pack_bits
from cascade.baselines.relay.relay_ref import decode, pack

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


def test_gpu_decoder_matches_relay_bp():
    dem = relay_task("bb72", 2, "depolarizing", 0.003, False, "relay5_gpu").detector_error_model
    dets, obs, _ = dem.compile_sampler(seed=3).sample(2000)
    true = pack(obs)

    counts, pred, iters = RelayGPU(dem).run(
        len(dets), syndromes=pack_bits(dets), true_obs=true, per_shot=True
    )
    f32, f64 = decode(dem, dets), decode(dem, dets, f64=True)

    def parted(a, b) -> int:
        """Shots on which two decoders report a different prediction or iteration count."""
        return int(((a[0] != b[0]) | (a[1] != b[1])).sum())

    assert parted((pred, iters), f32) <= 2 * parted(f32, f64)
    # The failure count is that of the per-shot predictions, and below the trivial decoder's.
    assert int(counts[0]) == int((pred != true).sum()) < int((true != 0).sum())
    assert int(counts[1]) == len(dets)
