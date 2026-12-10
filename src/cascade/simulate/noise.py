"""Circuit-level noise models, each set by the physical error rate p.

`apply_noise` adds the channels of a model to a noiseless circuit, inside REPEAT blocks too.
Qubits below `num_data` are data qubits; the models treat the data reset and the data readout
apart.

- depolarizing: every gate, idle (I), reset and ancilla measurement fails with probability p.
  The data measurement is noiseless.
- si1000: the SI1000 model of Gidney et al. (arXiv:2108.10457), applied per moment. Two-qubit
  gates fail with p, H with p/10, measurements with 5p and resets with 2p. Qubits that a gate
  moment leaves untouched idle with p/10. During ancilla measurements, and during resets after
  the first gate, the other qubits idle with p/10 and 2p.
- na10: neutral-atom noise on a CZ circuit, after Bluvstein et al., Nature 649, 39 (2026).
  CZ errors are Z-biased. Ancilla resets and all measurements have X errors. The data reset is
  noiseless. The channels scale so that the total CZ error is p.
- inhomogeneous: the depolarizing model with a fixed log-normal multiplier per qubit.

Moments. TICKs separate the moments of a circuit. A moment holds operations of one kind: gates
(H, CX, CZ), measurements (M, MX) or resets (R, RX), each on its own qubits. I marks qubits that
idle: it may join a moment of any kind, and si1000 gives it the idle noise of that moment. The
memory builder forms moments greedily: a layer of the schedule joins the current moment when its
qubits are disjoint from the moment's qubits and the kinds agree. Moments never span the data
reset, `prepare`, a round, `readout` or the data measurement.
"""

from collections.abc import Callable

import numpy as np
import stim

NOISE_MODELS = ("depolarizing", "si1000", "na10", "inhomogeneous")

_ANNOTATIONS = ("TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS")
_FLIP = {"R": "X_ERROR", "M": "X_ERROR", "RX": "Z_ERROR", "MX": "Z_ERROR"}

# A rule appends one noiseless instruction and its noise to a circuit.
Rule = Callable[[stim.Circuit, stim.CircuitInstruction], None]


def apply_noise(
    circuit: stim.Circuit, noise: str, p: float, num_data: int, seed: int = 0
) -> stim.Circuit:
    """Return `circuit` with the channels of `noise` at rate p inserted.

    `seed` fixes the per-qubit multipliers of the inhomogeneous model; other models ignore it.
    """
    match noise:
        case "depolarizing":
            return map_instructions(circuit, _depolarizing(p, num_data))
        case "inhomogeneous":
            multipliers = np.exp(np.random.default_rng(seed).normal(0.0, 0.7, circuit.num_qubits))
            return map_instructions(
                map_instructions(circuit, _depolarizing(p, num_data)), _per_qubit(multipliers)
            )
        case "na10":
            return map_instructions(circuit, _na10(p, num_data))
        case "si1000":
            return _si1000(circuit, p, num_data, circuit.num_qubits, {"started": False})
    raise ValueError(f"noise must be one of {NOISE_MODELS}, got {noise!r}")


def append(circuit: stim.Circuit, name: str, targets, args: float | list[float] = ()) -> None:
    """Append one instruction as stim program text. Targets are qubits or record strings such
    as "rec[-1]". The repr of a float parses back to the same float.
    """
    args = [args] if np.isscalar(args) else args
    parens = f"({', '.join(repr(float(a)) for a in args)})" if args else ""
    circuit.append_from_stim_program_text(f"{name}{parens} {' '.join(map(str, targets))}")


def _qubits(inst: stim.CircuitInstruction) -> list[int]:
    return [t.value for t in inst.targets_copy()]


def map_instructions(circuit: stim.Circuit, rule: Rule) -> stim.Circuit:
    """Apply a per-instruction rule to every instruction, inside REPEAT blocks too."""
    out = stim.Circuit()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            out.append(
                stim.CircuitRepeatBlock(op.repeat_count, map_instructions(op.body_copy(), rule))
            )
        else:
            rule(out, op)
    return out


def _depolarizing(p: float, num_data: int) -> Rule:
    def rule(out: stim.Circuit, inst: stim.CircuitInstruction) -> None:
        q = _qubits(inst)
        match inst.name:
            case "CX" | "CZ":
                out.append(inst)
                append(out, "DEPOLARIZE2", q, p)
            case "H" | "I":
                out.append(inst)
                append(out, "DEPOLARIZE1", q, p)
            case "R" | "RX":
                out.append(inst)
                append(out, _FLIP[inst.name], q, p)
            case "M" | "MX":
                if min(q) >= num_data:
                    append(out, _FLIP[inst.name], q, p)
                out.append(inst)
            case name if name in _ANNOTATIONS:
                out.append(inst)
            case name:
                raise ValueError(f"The depolarizing model has no rule for {name}")

    return rule


def _per_qubit(multipliers: np.ndarray) -> Rule:
    """Scale each qubit's error rates by its multiplier, capped at 0.5.

    A DEPOLARIZE2 on qubits (a, b) scales by sqrt(m_a * m_b).
    """

    def rule(out: stim.Circuit, inst: stim.CircuitInstruction) -> None:
        if inst.name not in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR"):
            out.append(inst)
            return
        (p,) = inst.gate_args_copy()
        q = _qubits(inst)
        if inst.name == "DEPOLARIZE2":
            for a, b in zip(q[::2], q[1::2]):
                g = float(np.sqrt(float(multipliers[a]) * float(multipliers[b])))
                append(out, "DEPOLARIZE2", [a, b], min(p * g, 0.5))
        else:
            for a in q:
                out.append(inst.name, [a], min(p * float(multipliers[a]), 0.5))

    return rule


# NA10 channels before rescaling, in stim PAULI_CHANNEL_2 order.
_NA10_CZ = [
    1.1e-4, 1.1e-4, 1.1e-3,  # IX, IY, IZ
    1.1e-4, 0.0, 0.0, 0.0,  # XI, XX, XY, XZ
    1.1e-4, 0.0, 0.0, 0.0,  # YI, YX, YY, YZ
    1.1e-3, 0.0, 0.0, 2.25e-3,  # ZI, ZX, ZY, ZZ
]  # fmt: skip
_NA10_1Q = [2e-4, 6e-4, 2e-4]  # (pX, pY, pZ) after each H
_NA10_MEASUREMENT_X = 8e-3  # X error before each measurement
_NA10_RESET_X = 7.3e-3  # X error after each ancilla reset


def _na10(p: float, num_data: int) -> Rule:
    f = p / sum(_NA10_CZ)

    def rule(out: stim.Circuit, inst: stim.CircuitInstruction) -> None:
        q = _qubits(inst)
        match inst.name:
            case "CZ":
                out.append(inst)
                append(out, "PAULI_CHANNEL_2", q, [x * f for x in _NA10_CZ])
            case "H":
                out.append(inst)
                append(out, "PAULI_CHANNEL_1", q, [x * f for x in _NA10_1Q])
            case "R":
                out.append(inst)
                if min(q) >= num_data:
                    append(out, "X_ERROR", q, _NA10_RESET_X * f)
            case "M":
                append(out, "X_ERROR", q, _NA10_MEASUREMENT_X * f)
                out.append(inst)
            case name if name == "I" or name in _ANNOTATIONS:
                out.append(inst)
            case name:
                raise ValueError(f"The na10 model has no rule for {name}; it needs a CZ circuit")

    return rule


# The moment kind of each layer name. An I layer marks idle qubits and joins a moment of any kind.
KIND = {"I": None, "H": "gate", "CX": "gate", "CZ": "gate"}
KIND |= {"M": "measure", "MX": "measure", "R": "reset", "RX": "reset"}


def _si1000(
    circuit: stim.Circuit, p: float, num_data: int, num_qubits: int, state: dict
) -> stim.Circuit:
    """Apply si1000 moment by moment. `state["started"]` records whether a gate has run."""
    out = stim.Circuit()
    moment: list[stim.CircuitInstruction] = []
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            _si1000_moment(out, moment, p, num_data, num_qubits, state)
            moment = []
            body, count = op.body_copy(), op.repeat_count
            if not state["started"]:
                # The first pass may start the gates, so it can differ from the later passes.
                out += _si1000(body, p, num_data, num_qubits, state)
                count -= 1
            if count:
                noisy = _si1000(body, p, num_data, num_qubits, state)
                out.append(stim.CircuitRepeatBlock(count, noisy))
        elif op.name == "TICK":
            _si1000_moment(out, moment, p, num_data, num_qubits, state)
            out.append(op)
            moment = []
        else:
            moment.append(op)
    _si1000_moment(out, moment, p, num_data, num_qubits, state)
    return out


def _si1000_moment(
    out: stim.Circuit,
    moment: list[stim.CircuitInstruction],
    p: float,
    num_data: int,
    num_qubits: int,
    state: dict,
) -> None:
    kinds, touched = set(), set()
    for inst in moment:
        if inst.name in _ANNOTATIONS:
            continue
        if inst.name not in KIND:
            raise ValueError(f"The si1000 model has no rule for {inst.name}")
        if KIND[inst.name] is not None:
            kinds.add(KIND[inst.name])
            touched.update(_qubits(inst))
    if len(kinds) > 1:
        raise ValueError("The si1000 model needs one kind of operation per moment")
    kind = kinds.pop() if kinds else None
    state["started"] |= kind == "gate"
    for inst in moment:
        q = _qubits(inst)
        match inst.name:
            case "CX" | "CZ":
                out.append(inst)
                append(out, "DEPOLARIZE2", q, p)
            case "H":
                out.append(inst)
                append(out, "DEPOLARIZE1", q, p / 10)
            case "M" | "MX":
                append(out, _FLIP[inst.name], q, 5 * p)
                out.append(inst)
            case "R" | "RX":
                out.append(inst)
                append(out, _FLIP[inst.name], q, 2 * p)
            case _:
                out.append(inst)
    idle = sorted(set(range(num_qubits)) - touched)
    if not idle:
        return
    if kind == "gate":
        append(out, "DEPOLARIZE1", idle, p / 10)
    elif (kind == "measure" and min(touched) >= num_data) or (kind == "reset" and state["started"]):
        append(out, "DEPOLARIZE1", idle, p / 10)
        append(out, "DEPOLARIZE1", idle, 2 * p)
