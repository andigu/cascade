import numpy as np
import pytest
import stim

from cascade.simulate.circuits import memory, moments
from cascade.simulate.codes import BB_CODES, ColorCode, SurfaceCode

ROUNDS = 4
CASES = [
    pytest.param(SurfaceCode(3), "cx", "depolarizing", id="surface-cx"),
    pytest.param(SurfaceCode(3), "cx", "si1000", id="surface-cx-si1000"),
    pytest.param(SurfaceCode(3), "cz", "na10", id="surface-cz"),
    pytest.param(SurfaceCode(5), "xzzx", "si1000", id="surface-xzzx"),
    pytest.param(SurfaceCode(3), "cx", "inhomogeneous", id="surface-inhomogeneous"),
    pytest.param(BB_CODES["bb72"], None, "si1000", id="bb72"),
    pytest.param(ColorCode(5), None, "si1000", id="color"),
]
# At p = 0 the noise model leaves the circuit alone: one case per code and schedule.
NOISELESS = [c for c in CASES if c.id not in ("surface-cx-si1000", "surface-inhomogeneous")]


@pytest.mark.parametrize(("code", "schedule", "noise"), NOISELESS)
def test_noiseless_circuit_is_deterministic(code, schedule, noise):
    mc = memory(code, ROUNDS, noise, 0.0, schedule)
    detection_events, observable_flips = mc.sampler(seed=1)(256)
    # A detector or observable that is not deterministic fires in half the shots.
    assert not detection_events.any()
    assert not observable_flips.any()


@pytest.mark.parametrize("rounds", [1, ROUNDS], ids=["one-round", "repeat-block"])
@pytest.mark.parametrize(("code", "schedule", "noise"), CASES)
def test_detectors_name_each_check_once_per_round(code, schedule, noise, rounds):
    mc = memory(code, rounds, noise, 1e-3, schedule)
    coords = mc.detector_coords
    z = code.check_basis == 1
    # First round and readout: the Z checks. Every other round: all checks.
    assert mc.circuit.num_detectors == len(coords) == 2 * z.sum() + (rounds - 1) * code.num_checks
    assert mc.circuit.num_observables == len(code.z_basis)
    assert len({tuple(c) for c in coords.tolist()}) == len(coords)
    sites = {(*xy, c) for xy, c in zip(code.check_coords.tolist(), code.check_basis.tolist())}
    for x, y, t, c in coords.tolist():
        assert (x, y, c) in sites
        assert 0 <= t <= rounds
        assert c == 1 or 0 < t < rounds  # first round and readout: Z checks only
    stim_coords = mc.circuit.get_detector_coordinates()
    assert np.array_equal(np.array([stim_coords[i] for i in range(len(coords))]), coords)
    # Every detector sees some error; a detector that compares a record with itself sees none.
    seen = {t.val for inst in mc.dem().flattened() if inst.type == "error"
            for t in inst.targets_copy() if t.is_relative_detector_id()}  # fmt: skip
    assert seen == set(range(len(coords)))


@pytest.mark.parametrize(("code", "schedule", "noise"), NOISELESS)
def test_readout_flip_fires_its_checks_and_logicals(code, schedule, noise):
    mc = memory(code, ROUNDS, noise, 0.0, schedule)
    circuit = mc.circuit.flattened()
    last_m = max(i for i, inst in enumerate(circuit) if inst.name == "M")
    z_checks = np.flatnonzero(code.check_basis == 1)
    for q in (0, code.num_data // 3, code.num_data - 2):
        # A certain X error on data qubit q just before its readout flips that readout alone.
        flipped = circuit[:last_m] + stim.Circuit(f"X_ERROR(1) {q}") + circuit[last_m:]
        events, flips = flipped.compile_detector_sampler().sample(1, separate_observables=True)
        fired = {tuple(mc.detector_coords[i]) for i in np.flatnonzero(events[0])}
        expected = {(*code.check_coords[c], ROUNDS, code.check_basis[c])
                    for c in z_checks if code.tanner[c, q]}  # fmt: skip
        assert fired == expected
        assert np.array_equal(flips[0], code.z_logicals[code.z_basis][:, q] == 1)


@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize(
    ("schedule", "noise"),
    [("cx", "depolarizing"), ("cz", "depolarizing"), ("xzzx", "si1000")],
)
def test_surface_graphlike_distance_is_d(d, schedule, noise):
    mc = memory(SurfaceCode(d), d, noise, 1e-3, schedule)
    assert len(mc.circuit.shortest_graphlike_error()) == d


def test_color_circuit_distance_is_d():
    circuit = memory(ColorCode(3), 3, "si1000", 1e-3).circuit
    error = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=4,
        dont_explore_edges_with_degree_above=4,
        dont_explore_edges_increasing_symptom_degree=False,
    )
    assert len(error) == 3


def test_sampler_is_seeded():
    mc = memory(SurfaceCode(3), 3, "depolarizing", 0.05)
    a, b, c = (mc.sampler(seed)(64) for seed in (7, 7, 8))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_moments_group_disjoint_layers_of_one_kind():
    layers = [
        ("R", np.array([0])),
        ("I", np.array([1, 2])),  # an idle marker joins a reset moment
        ("R", np.array([1])),  # overlaps the idle marker
        ("H", np.array([2])),  # a gate after a reset starts a moment
        ("CX", np.array([[3, 4]])),  # disjoint gates share a moment
        ("CX", np.array([[2, 3]])),  # overlap
        ("M", np.array([0])),  # a measurement after a gate starts a moment
        ("MX", np.array([1])),  # disjoint measurements share a moment
        ("R", np.array([2])),  # a reset after a measurement starts a moment
    ]
    expected = stim.Circuit("""
        R 0
        I 1 2
        TICK
        R 1
        TICK
        H 2
        CX 3 4
        TICK
        CX 2 3
        TICK
        M 0
        MX 1
        TICK
        R 2
        TICK
    """)
    assert moments(layers) == expected


@pytest.mark.parametrize(("code", "schedule", "noise"), NOISELESS)
def test_moments_touch_each_qubit_once(code, schedule, noise):
    circuit = memory(code, 2, noise, 0.0, schedule).circuit.flattened()
    touched: list[int] = []
    for inst in circuit:
        if inst.name == "TICK":
            assert len(touched) == len(set(touched))
            touched = []
        elif inst.name in ("H", "CX", "CZ", "M", "MX", "R", "RX", "I"):
            touched += [t.value for t in inst.targets_copy()]


def test_keep_detectors_drops_the_other_basis():
    mc = memory(BB_CODES["bb72"], ROUNDS, "depolarizing", 0.01)
    kept = mc.keep_detectors(1)
    z = mc.detector_coords[:, 3] == 1
    coords = kept.get_detector_coordinates()
    assert np.array_equal(np.array([coords[i] for i in range(z.sum())]), mc.detector_coords[z])
    # Detectors draw no randomness, so the same seed gives the same events on the kept ones.
    full, _ = mc.sampler(seed=3)(256)
    part, _ = kept.compile_detector_sampler(seed=3).sample(256, separate_observables=True)
    assert part.any()
    assert np.array_equal(part, full[:, z])


@pytest.mark.parametrize("check", [36, 37, 71], ids=lambda c: f"z-check-{c}")
def test_ancilla_flip_fires_its_check_in_two_rounds(check):
    """A flipped Z-check record in round t fires the check's detectors of rounds t and t + 1;
    after the last round, t + 1 is the readout."""
    # bb72 has redundant Z checks, so other records also give check 37; it must use its own.
    code = BB_CODES["bb72"]
    mc = memory(code, ROUNDS, "depolarizing", 0.0)
    circuit = mc.circuit.flattened()
    ancilla = code.num_data + check
    measured = [i for i, inst in enumerate(circuit)
                if inst.name == "M" and ancilla in [g.value for g in inst.targets_copy()]]  # fmt: skip
    assert len(measured) == ROUNDS
    x, y = code.check_coords[check]
    for t, m in enumerate(measured):
        flipped = circuit[:m] + stim.Circuit(f"X_ERROR(1) {ancilla}") + circuit[m:]
        events, _ = flipped.compile_detector_sampler().sample(1, separate_observables=True)
        fired = {tuple(mc.detector_coords[i]) for i in np.flatnonzero(events[0])}
        assert fired == {(x, y, t, 1), (x, y, t + 1, 1)}, t
