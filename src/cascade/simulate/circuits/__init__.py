"""Memory-experiment circuits."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import stim

from cascade.simulate.codes import Code, Op, Schedule
from cascade.simulate.noise import KIND, append, apply_noise, map_instructions


@dataclass(frozen=True, eq=False)
class MemoryCircuit:
    """A noisy Z-basis memory experiment.

    Every detector carries coordinates (x, y, t, c): the check's site (x, y), the round t and
    the check basis c (0 = X, 1 = Z). Round 0 holds the first-round Z checks, rounds 1 to R - 1
    compare each check with its previous value, and round R compares the Z checks with the data
    readout. Rounds 1 to R - 1 form one REPEAT block.
    """

    circuit: stim.Circuit
    detector_coords: np.ndarray  # (num_detectors, 4) int64
    observables: np.ndarray  # (k, num_data) uint8: the Z support of each observable

    def dem(self, decompose: bool = False) -> stim.DetectorErrorModel:
        """Return the detector error model; `decompose` splits errors into graph-like parts.

        The PAULI_CHANNEL_2 of the na10 model enters as independent errors.
        """
        return self.circuit.detector_error_model(
            decompose_errors=decompose, approximate_disjoint_errors=True
        )

    def sampler(self, seed: int) -> Callable[[int], tuple[np.ndarray, np.ndarray]]:
        """Return a circuit sampler: shots -> (detection events, observable flips)."""
        sampler = self.circuit.compile_detector_sampler(seed=seed)
        return lambda shots: sampler.sample(shots, separate_observables=True)

    def keep_detectors(self, basis: int) -> stim.Circuit:
        """Return the circuit with only the detectors of the checks of one basis (0 = X, 1 = Z).

        The Relay-BP baseline decodes the Z-check detectors of a BB circuit: `basis=1`.
        """

        def keep(out: stim.Circuit, op: stim.CircuitInstruction) -> None:
            if op.name != "DETECTOR" or op.gate_args_copy()[3] == basis:
                out.append(op)

        return map_instructions(self.circuit, keep)


def moments(layers: Sequence[Op]) -> stim.Circuit:
    """Return the layers as a circuit of moments, each followed by a TICK.

    A layer joins the current moment when its qubits are disjoint from the moment's qubits and
    the kinds agree. The kinds are gate (H, CX, CZ), measure (M, MX) and reset (R, RX). An I
    layer has no kind and joins any moment.
    """
    groups: list[tuple[str | None, set[int], list[Op]]] = []
    for name, targets in layers:
        kind, qubits = KIND[name], set(targets.reshape(-1).tolist())
        if groups:
            last_kind, last_qubits, last_layers = groups[-1]
            same_kind = kind is None or last_kind is None or kind == last_kind
            if same_kind and qubits.isdisjoint(last_qubits):
                last_layers.append((name, targets))
                groups[-1] = (last_kind or kind, last_qubits | qubits, last_layers)
                continue
        groups.append((kind, qubits, [(name, targets)]))
    circuit = stim.Circuit()
    for _, _, group in groups:
        for name, targets in group:
            append(circuit, name, targets.reshape(-1).tolist())
        circuit.append("TICK")
    return circuit


def _flows(code: Code, plan: Schedule, observables: np.ndarray) -> tuple[list, list, list]:
    """Find which measurements of one round fix each check and correct each observable.

    Returns, as indices into the round's measurements: for each check, the measurements whose
    parity is its value at the start of the round and at its end; and for each observable, the
    measurements that the round adds to it. The flows run through `prepare` and `readout`, so
    the check values are in the frame of the rounds.

    The simple answer comes first: each check is its own ancilla's measurement, and the
    observables need no correction. Only a schedule without these flows goes to stim's solver.
    The solver may combine redundant checks, so it would not keep the simple answer.
    """
    n, num_qubits = code.num_data, code.num_data + code.num_checks
    circuit = stim.Circuit()
    for name, targets in (*plan.prepare, ("R", np.arange(n, num_qubits)), *plan.round,
                          *plan.readout):  # fmt: skip
        append(circuit, name, targets.reshape(-1).tolist())

    def pauli(support: np.ndarray, letter: str) -> stim.PauliString:
        chars = np.full(num_qubits, "_")
        chars[np.flatnonzero(support)] = letter
        return stim.PauliString("".join(chars))

    identity = stim.PauliString(num_qubits)
    checks = [pauli(s, "XZ"[b]) for s, b in zip(code.tanner, code.check_basis)]
    logicals = [pauli(s, "Z") for s in observables]
    measured = [q for name, t in plan.round if KIND[name] == "measure" for q in t.tolist()]
    if set(range(n, num_qubits)) <= set(measured):
        own = [[measured.index(n + c)] for c in range(code.num_checks)]
        simple = [stim.Flow(input=c, output=identity, measurements=m) for c, m in zip(checks, own)]
        simple += [stim.Flow(input=identity, output=c, measurements=m) for c, m in zip(checks, own)]
        simple += [stim.Flow(input=z, output=z) for z in logicals]
        if circuit.has_all_flows(simple, unsigned=True):
            return own, own, [[] for _ in logicals]
    flows = [stim.Flow(input=c, output=identity) for c in checks]
    flows += [stim.Flow(input=identity, output=c) for c in checks]
    flows += [stim.Flow(input=z, output=z) for z in logicals]
    solutions = circuit.solve_flow_measurements(flows)
    if any(s is None for s in solutions):
        raise ValueError("The schedule does not measure every check")
    num_checks = code.num_checks
    return (
        solutions[:num_checks],
        solutions[num_checks : 2 * num_checks],
        solutions[2 * num_checks :],
    )


def memory(
    code: Code,
    rounds: int,
    noise: str,
    p: float,
    schedule: str | None = None,
    observables: np.ndarray | None = None,
) -> MemoryCircuit:
    """Build a Z-basis memory experiment of `rounds` syndrome rounds under `noise` at rate p.

    The circuit resets the data qubits, runs the schedule and measures the data qubits. The
    layers of the data reset, of `prepare`, of each round, of `readout` and of the data
    measurement form moments apart; see `moments`. Observable i is the Z operator on
    `observables[i]` (default: the logicals `code.z_logicals[code.z_basis]`).
    """
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    n = code.num_data
    plan = code.schedule(schedule)
    if observables is None:
        observables = code.z_logicals[code.z_basis]
    observables = np.asarray(observables, dtype=np.uint8)
    start, end, corrections = _flows(code, plan, observables)
    num_measured = sum(t.size for name, t in plan.round if KIND[name] == "measure")
    z_checks = np.flatnonzero(code.check_basis == 1)
    every_check = np.arange(code.num_checks)

    def rec(offsets) -> list[str]:
        return [f"rec[{int(o)}]" for o in offsets]

    def detector(circuit: stim.Circuit, check: int, offsets) -> None:
        coords = [*code.check_coords[check], 0, code.check_basis[check]]
        append(circuit, "DETECTOR", rec(offsets), coords)

    def round_circuit(checks: np.ndarray, compare: bool) -> stim.Circuit:
        circuit = moments(plan.round)
        for c in checks:
            offsets = np.array(start[c]) - num_measured
            if compare:
                offsets = np.concatenate([offsets, np.array(end[c]) - 2 * num_measured])
            detector(circuit, c, offsets)
        for i, measurements in enumerate(corrections):
            if measurements:
                append(circuit, "OBSERVABLE_INCLUDE", rec(np.array(measurements) - num_measured), i)
        return circuit

    circuit = moments([("R", np.arange(n))]) + moments(plan.prepare)
    circuit += round_circuit(z_checks, compare=False)
    if rounds > 1:
        body = stim.Circuit("SHIFT_COORDS(0, 0, 1)") + round_circuit(every_check, compare=True)
        circuit.append(stim.CircuitRepeatBlock(rounds - 1, body))
    circuit += moments(plan.readout) + moments([("M", np.arange(n))])
    circuit.append("SHIFT_COORDS", [], [0, 0, 1])
    for c in z_checks:
        data = np.flatnonzero(code.tanner[c]) - n
        detector(circuit, c, np.concatenate([data, np.array(end[c]) - num_measured - n]))
    for i, support in enumerate(observables):
        append(circuit, "OBSERVABLE_INCLUDE", rec(np.flatnonzero(support) - n), i)

    checks = np.concatenate([z_checks, np.tile(every_check, rounds - 1), z_checks])
    per_round = [len(z_checks), *[code.num_checks] * (rounds - 1), len(z_checks)]
    t = np.repeat(np.arange(rounds + 1), per_round)
    coords = np.column_stack([code.check_coords[checks], t, code.check_basis[checks]])
    return MemoryCircuit(
        circuit=apply_noise(circuit, noise, p, num_data=n),
        detector_coords=coords.astype(np.int64),
        observables=observables,
    )
