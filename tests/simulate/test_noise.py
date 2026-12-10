import numpy as np
import pytest
import stim
from hypothesis import example, given
from hypothesis import strategies as st

from cascade.simulate.noise import apply_noise

# Qubit 0 is the data qubit; qubits 1 and 2 are ancillas. I marks qubit 0 idle during M 1.
TINY = stim.Circuit("""
    R 0
    TICK
    R 1 2
    TICK
    H 1
    TICK
    CX 1 0
    TICK
    M 1
    I 0
    TICK
    R 1
    TICK
    M 0
    TICK
    DETECTOR rec[-1]
""")


SI1000 = stim.Circuit("""
    R 0
    X_ERROR(0.002) 0
    TICK
    R 1 2
    X_ERROR(0.002) 1 2
    TICK
    H 1
    DEPOLARIZE1(0.0001) 1
    DEPOLARIZE1(0.0001) 0 2
    TICK
    CX 1 0
    DEPOLARIZE2(0.001) 1 0
    DEPOLARIZE1(0.0001) 2
    TICK
    X_ERROR(0.005) 1
    M 1
    I 0
    DEPOLARIZE1(0.0001) 0 2
    DEPOLARIZE1(0.002) 0 2
    TICK
    R 1
    X_ERROR(0.002) 1
    DEPOLARIZE1(0.0001) 0 2
    DEPOLARIZE1(0.002) 0 2
    TICK
    X_ERROR(0.005) 0
    M 0
    TICK
    DETECTOR rec[-1]
""")

DEPOLARIZING = stim.Circuit("""
    R 0
    X_ERROR(0.001) 0
    TICK
    R 1 2
    X_ERROR(0.001) 1 2
    TICK
    H 1
    DEPOLARIZE1(0.001) 1
    TICK
    CX 1 0
    DEPOLARIZE2(0.001) 1 0
    TICK
    X_ERROR(0.001) 1
    M 1
    I 0
    DEPOLARIZE1(0.001) 0
    TICK
    R 1
    X_ERROR(0.001) 1
    TICK
    M 0
    TICK
    DETECTOR rec[-1]
""")

NA10 = stim.Circuit("""
    R 0
    TICK
    R 1 2
    X_ERROR(0.0073) 1 2
    TICK
    H 1
    PAULI_CHANNEL_1(0.0002, 0.0006, 0.0002) 1
    TICK
    CZ 1 0
    PAULI_CHANNEL_2(0.00011, 0.00011, 0.0011, 0.00011, 0, 0, 0, 0.00011, 0, 0, 0, 0.0011, 0, 0, 0.00225) 1 0
    TICK
    X_ERROR(0.008) 1
    M 1
    I 0
    TICK
    R 1
    X_ERROR(0.0073) 1
    TICK
    X_ERROR(0.008) 0
    M 0
    TICK
    DETECTOR rec[-1]
""")


# atol None asks for exact equality. si1000: rates such as p / 10 differ from their decimal
# literals by an ulp (about 1e-19). na10: p is the unscaled NA10 CZ error, so every rate takes
# its table value; the scale factor p / 4.89e-3 is 1 to within an ulp, so each rate is off by
# about 1e-18.
@pytest.mark.parametrize(
    ("noise", "gate", "p", "expected", "atol"),
    [
        ("si1000", "CX", 1e-3, SI1000, 1e-15),
        ("depolarizing", "CX", 1e-3, DEPOLARIZING, None),
        ("na10", "CZ", 4.89e-3, NA10, 1e-15),
    ],
    ids=["si1000", "depolarizing", "na10-cz"],
)
def test_rates_on_a_tiny_circuit(noise, gate, p, expected, atol):
    circuit = stim.Circuit(str(TINY).replace("CX", gate))
    noisy = apply_noise(circuit, noise, p, num_data=1)
    if atol is None:
        assert noisy == expected
    else:
        assert noisy.approx_equals(expected, atol=atol)


def _rates(circuit: stim.Circuit, name: str) -> dict[tuple[int, ...], float]:
    out = {}
    for inst in circuit:
        if inst.name == name:
            q = [t.value for t in inst.targets_copy()]
            out[tuple(q)] = out.get(tuple(q), 0.0) + inst.gate_args_copy()[0]
    return out


# p <= 5e-3 keeps p times a multiplier below the 0.5 cap unless the multiplier exceeds 100, a
# 6.6 sigma draw of the log-normal.
@given(p=st.floats(1e-4, 5e-3), seed=st.integers(0, 2**32 - 1))
@example(p=1e-3, seed=3)
def test_inhomogeneous_pair_rate_is_the_geometric_mean(p, seed):
    circuit = stim.Circuit("H 0 1 2 3\nTICK\nCX 0 1 2 3\nTICK\nH 0 1 2 3")
    noisy = apply_noise(circuit, "inhomogeneous", p, num_data=0, seed=seed)
    single = _rates(noisy, "DEPOLARIZE1")  # two H layers per qubit
    pair = _rates(noisy, "DEPOLARIZE2")
    assert len(set(single.values())) == 4  # every qubit has its own multiplier
    for (a, b), rate in pair.items():
        # Relative error: a few ulp from the products and the square root.
        assert rate == pytest.approx(np.sqrt(single[a,] * single[b,]) / 2, rel=1e-12, abs=0)
    assert noisy == apply_noise(circuit, "inhomogeneous", p, num_data=0, seed=seed)
    assert noisy != apply_noise(circuit, "inhomogeneous", p, num_data=0, seed=seed + 1)


# Qubit 0 is the data qubit. The block starts with a reset, so its first pass under si1000 runs
# before any gate and differs from the later passes.
REPEATED = stim.Circuit("""
    R 0
    TICK
    REPEAT 3 {
        R 1
        TICK
        H 1
        TICK
        CX 1 0
        TICK
        M 1
        TICK
        DETECTOR rec[-1]
    }
    M 0
""")


@pytest.mark.parametrize("noise", ["depolarizing", "si1000", "inhomogeneous"])
@given(p=st.floats(1e-4, 5e-3), seed=st.integers(0, 2**32 - 1))
@example(p=1e-3, seed=2)
def test_noise_in_a_repeat_block_matches_the_flat_circuit(noise, p, seed):
    blocked = apply_noise(REPEATED, noise, p, num_data=1, seed=seed)
    flat = apply_noise(REPEATED.flattened(), noise, p, num_data=1, seed=seed)
    assert blocked.flattened() == flat
