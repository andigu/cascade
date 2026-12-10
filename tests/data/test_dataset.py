from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import stim
from torch.utils.data import DataLoader

from cascade.data import Dataset, DecoderDataModule, write_curriculum
from cascade.simulate.circuits import MemoryCircuit, memory
from cascade.simulate.codes import BB_CODES, SurfaceCode

ROUNDS = 3
CODES = [SurfaceCode(3), BB_CODES["bb72"]]
IDS = ["surface", "bb72"]


def make_dataset(code, p, batch_size=64, rounds=ROUNDS, **kwargs):
    circuit = partial(memory, code, rounds, "depolarizing")
    return Dataset(code, circuit, batch_size, p, **kwargs)


def site(code, check, t):
    """Grid index of `check` in round t: [t, y, x]. Surface and BB checks have unique sites."""
    x, y = code.check_coords[check]
    return (t, y, x)


@pytest.mark.parametrize("code", CODES, ids=IDS)
def test_every_site_holds_its_detector_code(code):
    ds = make_dataset(code, 0.0)
    num_detectors = memory(code, ROUNDS, "depolarizing", 0.0).circuit.num_detectors

    # No events: code 1 at the site of each detector, 0 everywhere else. Round 0 and the
    # readout hold the Z checks only.
    x = ds.format(np.zeros((1, num_detectors), dtype=bool))[0]
    expected = np.zeros(ds.sample_shape, dtype=np.int8)
    for c in range(code.num_checks):
        for t in range(ROUNDS + 1):
            if code.check_basis[c] == 1 or 0 < t < ROUNDS:
                expected[site(code, c, t)] = 1
    assert np.array_equal(x, expected)

    # One event per shot: each detector owns one site, and no two detectors share one.
    x = ds.format(np.eye(num_detectors, dtype=bool))
    assert np.array_equal((x == 2).sum(axis=tuple(range(1, x.ndim))), np.ones(num_detectors))
    assert len({tuple(i) for i in np.argwhere(x == 2)[:, 1:]}) == num_detectors
    assert np.array_equal(
        (x > 0).sum(axis=tuple(range(1, x.ndim))), np.full(num_detectors, num_detectors)
    )
    # The grid comes from the code: one round, without X-check detectors, has the same grid.
    assert make_dataset(code, 0.0, rounds=1).sample_shape[1:] == ds.sample_shape[1:]


def test_bb_round_is_the_check_id_order():
    # memory() emits the detectors of a middle round in check-id order, X checks first.
    code = BB_CODES["bb144"]  # l != m, so a transposed site grid changes the order
    ds = make_dataset(code, 0.0)
    coords = memory(code, ROUNDS, "depolarizing", 0.0).detector_coords
    events = np.random.default_rng(0).random((8, len(coords))) < 0.5
    middle = np.flatnonzero(coords[:, 2] == 1)
    x = ds.format(events)[:, 1].reshape(8, -1)
    assert np.array_equal(x, events[:, middle] + 1)


@pytest.mark.parametrize("code", CODES, ids=IDS)
def test_readout_flip_fires_its_check_sites(code):
    z_checks = np.flatnonzero(code.check_basis == 1)
    for q in (0, code.num_data // 3, code.num_data - 2):

        def flipped(p, q=q, **kwargs):
            # A certain X error on data qubit q before its readout flips that readout alone.
            mc = memory(code, ROUNDS, "depolarizing", p, **kwargs)
            last_m = max(i for i, inst in enumerate(mc.circuit) if inst.name == "M")
            circuit = mc.circuit[:last_m] + stim.Circuit(f"X_ERROR(1) {q}") + mc.circuit[last_m:]
            return replace(mc, circuit=circuit)

        x, _, _ = next(iter(Dataset(code, flipped, 4, 0.0)))
        for shot in range(4):
            fired = {tuple(i) for i in np.argwhere(x[shot] == 2).tolist()}
            assert fired == {site(code, c, ROUNDS) for c in z_checks if code.tanner[c, q]}


@pytest.mark.parametrize("code", CODES, ids=IDS)
def test_labels_equal_the_observables_of_every_logical(code):
    ds = make_dataset(code, 0.02)
    circuit = ds.circuit(0.02).circuit
    # The basis circuit with one observable per logical, read from the data readout.
    direct = stim.Circuit()
    for inst in memory(code, ROUNDS, "depolarizing", 0.02).circuit:
        if inst.name != "OBSERVABLE_INCLUDE":
            direct.append(inst)
    n = code.num_data
    for k, logical in enumerate(code.z_logicals):
        targets = [stim.target_rec(q - n) for q in np.flatnonzero(logical)]
        direct.append("OBSERVABLE_INCLUDE", targets, k)
    measurements = circuit.compile_sampler(seed=3).sample(2000)
    events, labels = circuit.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True
    )
    events_direct, labels_direct = direct.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True
    )
    assert np.array_equal(events, events_direct)
    assert labels.any(axis=0).sum() > len(code.z_logicals) // 2  # the noise flips most logicals
    assert np.array_equal(labels, labels_direct)


def test_checks_of_a_shared_site_merge_as_3x_plus_z():
    # Site (0, 0) has an X and a Z check; site (1, 0) a Z check only.
    circuit = stim.Circuit("""
        M 0 1 2
        DETECTOR(0, 0, 0, 0) rec[-3]
        DETECTOR(0, 0, 0, 1) rec[-2]
        DETECTOR(1, 0, 0, 1) rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    coords = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 1]])
    code = SimpleNamespace(
        check_basis=np.array([0, 1, 1]),
        check_coords=np.array([[0, 0], [0, 0], [1, 0]]),
        tanner=np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1]], dtype=np.uint8),
        z_logicals=np.array([[1, 0, 0]], dtype=np.uint8),
        z_basis=np.array([0]),
    )
    mc = MemoryCircuit(circuit, coords, code.z_logicals)
    ds = Dataset(code, lambda p, observables: mc, 1, 0.0)
    events = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 0]], dtype=bool)
    # Codes (x, z): (2, 1) -> 7 and (0, 2) -> 2; (1, 2) -> 5 and (0, 1) -> 1; (1, 1) -> 4 and 1.
    assert np.array_equal(ds.format(events)[:, 0, 0, :], [[7, 2], [5, 1], [4, 1]])


def test_seeds_differ_per_rank_worker_restart_and_stream_and_repeat():
    code = SurfaceCode(3)

    def first_batches(num_workers=0, **kwargs):
        ds = make_dataset(code, 0.05, batch_size=32, **kwargs)
        if num_workers == 0:
            return [next(iter(ds))[0]]
        # fork starts the workers fast; the seeds read only the worker id.
        loader = DataLoader(
            ds, batch_size=None, num_workers=num_workers, multiprocessing_context="fork"
        )
        it = iter(loader)
        return [next(it)[0].numpy() for _ in range(num_workers)]  # worker 0, then worker 1

    base = first_batches()[0]
    worker0, worker1 = first_batches(num_workers=2)
    # Each pair differs, the swapped pairs (rank 1, worker 0) vs (rank 0, worker 1) included.
    batches = [
        base,
        first_batches(seed=1)[0],
        first_batches(rank=1)[0],
        worker1,
        first_batches(restart=1)[0],
        first_batches(stream=1)[0],
    ]
    for i in range(len(batches)):
        for j in range(i + 1, len(batches)):
            assert not np.array_equal(batches[i], batches[j]), (i, j)
    assert np.array_equal(first_batches()[0], base)
    assert np.array_equal(worker0, base)


@pytest.mark.parametrize("code", CODES, ids=IDS)
def test_event_rate_matches_the_detector_error_model(code):
    p, shots = 0.01, 20_000
    ds = make_dataset(code, p, batch_size=shots)
    dem = memory(code, ROUNDS, "depolarizing", p).dem()
    # A detector fires when an odd number of its independent error mechanisms fire.
    keep = np.ones(dem.num_detectors)
    for inst in dem.flattened():
        if inst.type == "error":
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    keep[t.val] *= 1 - 2 * inst.args_copy()[0]
    rate = (1 - keep) / 2
    x, _, _ = next(iter(ds))
    sites = np.argwhere(ds.format(np.eye(dem.num_detectors, dtype=bool)) == 2)[:, 1:]
    measured = (x[(slice(None), *sites.T)] == 2).mean(axis=0)
    # Binomial standard error per detector. 5 sigma (two-sided tail 5.7e-7) over at most 216
    # detectors leaves a false alarm chance below 2e-4.
    sigma = np.sqrt(rate * (1 - rate) / shots)
    assert np.all(np.abs(measured - rate) < 5 * sigma)


def test_dataset_follows_the_curriculum_file(tmp_path):
    path = tmp_path / "curriculum.json"
    ds = make_dataset(SurfaceCode(3), 0.05, curriculum=path)
    it = iter(ds)
    x, _, p = next(it)
    assert p == 0.05 and (x == 2).any()  # no file: the default rate
    write_curriculum(path, p=0.0)
    x, y, p = next(it)
    assert p == 0.0 and not (x == 2).any() and not y.any()
    path.write_text('{"p": ')  # a half-written file keeps the last rate
    x, _, p = next(it)
    assert p == 0.0 and not (x == 2).any()
    write_curriculum(path, p=0.05)
    x, _, p = next(it)
    assert p == 0.05 and (x == 2).any()


def test_validation_streams_differ_from_the_training_stream():
    code = SurfaceCode(3)
    dm = DecoderDataModule(
        partial(make_dataset, code),
        batch_size=32,
        p=0.05,
        val_p=[0.05, 0.05],
        val_batch_size=32,
        prefetch_factor=2,
    )
    train = next(iter(dm.train_dataloader()))[0]
    val = [next(iter(loader))[0] for loader in dm.val_dataloader()]
    assert not np.array_equal(train, val[0])
    assert not np.array_equal(val[0], val[1])
    # Each validation pass draws the same samples.
    assert np.array_equal(val[0], next(iter(dm.val_dataloader()[0]))[0])


def test_training_stream_takes_rank_and_start_step_from_the_trainer():
    code = SurfaceCode(3)
    dm = DecoderDataModule(
        partial(make_dataset, code), batch_size=32, p=0.05, val_batch_size=32, prefetch_factor=2
    )
    alone = next(iter(dm.train_dataloader()))[0]
    dm.trainer = SimpleNamespace(global_rank=1, global_step=500)
    attached = next(iter(dm.train_dataloader()))[0]
    expected = next(iter(make_dataset(code, 0.05, batch_size=32, rank=1, restart=500)))[0]
    assert np.array_equal(attached, expected)
    assert not np.array_equal(attached, alone)
