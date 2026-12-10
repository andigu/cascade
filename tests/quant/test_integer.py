"""The integer model, the NumPy oracle, FastDecoder and the export agree bit for bit.

Every case is a random calibrated rapids decoder (`cascade.builders.random_model`) at the layout of
a recipe or an FPGA build, at depth 2.
"""

import io
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from helpers import bits_differ, quant_syndromes
from hypothesis import given
from hypothesis import strategies as st

from cascade.builders import random_model
from cascade.model.blocks import Features
from cascade.model.quant.fast import FastDecoder
from cascade.model.quant.integer import (
    IntegerConstants,
    QuantizedDecoder,
    QuantizedStep,
    _quantize_monarch,
    _quantize_step,
    expand_requant,
    leaky_fp32,
    requant,
)
from cascade.model.quant.reference import np_decoder, np_leaky
from cascade.simulate.codes import BB_CODES, ColorCode, SurfaceCode

# (code, width, Monarch blocks); None takes the balanced block count.
LAYOUTS = {
    "surface_d3_w16": (SurfaceCode(3), 16, None),
    "surface_d11_w32": (SurfaceCode(11), 32, None),
    "surface_d15_w48": (SurfaceCode(15), 48, 4),
    "color_d3_w16": (ColorCode(3), 16, None),
    "color_d7_w40": (ColorCode(7), 40, None),
    "color_d15_w128": (ColorCode(15), 128, None),
    "bb144_w32": (BB_CODES["bb144"], 32, 4),
    "bb144_w64": (BB_CODES["bb144"], 64, 8),
}
# The layouts of the bit-for-bit test: a small and a large width of each code.
BIT_FOR_BIT = ["surface_d3_w16", "surface_d15_w48", "color_d3_w16", "color_d15_w128",
               "bb144_w32", "bb144_w64"]  # fmt: skip
# Random models: bound on the 99th percentile of |QAT logit - integer logit|. The QAT model sums
# in a different order and applies the dequant scale and the pool weight separately, so a
# value within float error of a rounding boundary can take the other code; such a flip moves a
# logit by far less than this.
LOGIT_TOL = 0.05
# Bound on the mean signed difference of a block's output codes, integer minus QAT, with both
# fed the integer input codes. The two round exact ties differently (half up against half to
# even), which flips about 1% of the codes by one step and shifts the mean by under 0.01. A
# misplaced rounding offset shifts it by about 0.5.
CODE_BIAS_TOL = 0.05


@pytest.mark.parametrize("name", BIT_FOR_BIT)
def test_integer_paths_agree_bit_for_bit(name):
    """Integer model = NumPy oracle at every stage = FastDecoder = the decoder of the saved file."""
    code, width, nb = LAYOUTS[name]
    x = quant_syndromes(code, 4, seed=1)
    model = random_model(code, 0, width=width, depth=2, monarch_blocks=nb)
    q = QuantizedDecoder.from_qat(model, code)
    params = q.constants.to_arrays()
    buf = io.BytesIO()
    np.savez(buf, allow_pickle=False, **params)
    buf.seek(0)
    saved = dict(np.load(buf))
    with torch.no_grad():
        trace = {}
        pooled = q.pool(q.trunk(q.sites(x), trace), trace)
        trace["pooled"] = pooled
        logits = q.tail(pooled, trace)[0]
        ref_trace, ref_logits = np_decoder(saved, q.sites(x).numpy())
        mismatches = {
            stage: int((trace[stage].numpy().reshape(ref.shape) != ref).sum())
            for stage, ref in ref_trace.items()
        }
        assert set(ref_trace) == set(trace)
        mismatches["oracle logits"] = bits_differ(logits, ref_logits)
        mismatches["forward_rounds"] = bits_differ(q.forward_rounds(x), logits)
        mismatches["FastDecoder"] = bits_differ(
            FastDecoder(q, compile=False).forward_rounds(x), logits
        )
        exported = QuantizedDecoder(IntegerConstants.from_arrays(saved))
        mismatches["from_arrays"] = bits_differ(exported.forward_rounds(x), logits)
    assert not any(mismatches.values()), {k: v for k, v in mismatches.items() if v}


def test_fp32_leaky_lowers_the_exponent_and_flushes():
    """The pre-GRU leak: sign kept, exponent field less 3, -0 where the field is at most 3."""
    f = np.float32
    largest_flushed = np.frombuffer(np.uint32(0x81FFFFFF).tobytes(), f)[0]  # field 3
    cases = [
        (f(-1.5), f(-0.1875)),
        (f(-(2.0**-123)), f(-(2.0**-126))),  # field 4: the smallest that stays normal
        (largest_flushed, f(-0.0)),
        (f(-0.0), f(-0.0)),
        (f(0.0), f(0.0)),
        (f(2.5), f(2.5)),
    ]
    x = np.array([c for c, _ in cases], dtype=f)
    want = np.array([w for _, w in cases], dtype=f).view(np.uint32)
    assert np.array_equal(leaky_fp32(torch.from_numpy(x)).numpy().view(np.uint32), want)
    assert np.array_equal(np_leaky(x, 3).view(np.uint32), want)


@pytest.mark.parametrize(
    "name,tail",
    [
        ("surface_d11_w32", {}),
        ("color_d7_w40", {}),
        ("bb144_w32", {}),
        # A GRU width other than readout_base: the readout scale is 32 / 40.
        ("color_d7_w40", {"gru_hidden": 40}),
    ],
)
def test_qat_model_matches_the_integer_model(name, tail):
    """The QAT model in evaluation gives the integer logits of the basis logicals, within
    LOGIT_TOL, and each block, fed the integer input codes, gives its integer output codes up to
    unbiased rounding flips."""
    code, width, nb = LAYOUTS[name]
    x = quant_syndromes(code, 16, seed=2)
    model = random_model(code, 0, width=width, depth=2, monarch_blocks=nb, **tail)
    q = QuantizedDecoder.from_qat(model, code)
    with torch.no_grad():
        qat = model(x)[..., torch.tensor(code.z_basis.tolist())]
        err = (qat - q(x)).abs().flatten()
        assert float(err.quantile(0.99)) < LOGIT_TOL
        trace = {}
        q.pool(q.trunk(q.sites(x), trace), trace)
        n = q.steps_per_block
        outputs = [*q.step_names()[n - 1 :: n], "head"]
        codes, scale = q.embedding[q.sites(x)], model.embed_quant.scale
        for block, key in zip([*model.trunk, model.head], outputs):
            out = block(Features(codes.float() * scale, scale, codes.to(torch.int8)))
            bias = float((trace[key] - out.codes.long()).float().mean())
            assert abs(bias) < CODE_BIAS_TOL, (key, bias)
            codes, scale = trace[key], out.scale


def _round_half_up(y: Fraction) -> int:
    return math.floor(y + Fraction(1, 2))


def test_expand_requant_rounds_the_real_sum_half_up():
    """For every integer Monarch sum N, the expand constants give round-half-up of the real
    value (N * acc_scale + bias) / s_out exactly, ties included, clamped to INT8."""
    g = torch.Generator().manual_seed(0)
    w1, w2 = torch.randn(4, 4, 4, generator=g).double(), torch.randn(4, 8, 4, generator=g).double()
    bias = 0.3 * torch.randn(32, generator=g).double()
    s_in, s_out = 0.05, 0.08
    mon = _quantize_monarch(w1, w2, s_in, s_out, bias, "expand")
    for c in range(32):
        acc_scale, b = Fraction(float(mon["acc_scale"][c])), Fraction(float(bias[c]))
        # s_out / acc_scale is the power of two 2**n that the requant divides by; the sums
        # cover four periods of it.
        period = math.ceil(Fraction(s_out) / acc_scale)
        assert period >= 2
        sums = torch.arange(-2 * period, 2 * period + 1)
        got = requant(sums + mon["bias"][c], mon["rq"][c]).tolist()
        want = [
            min(max(_round_half_up((n * acc_scale + b) / Fraction(s_out)), -128), 127)
            for n in sums.tolist()
        ]
        assert got == want, c


def _residual_steps(model):
    """(integer step, accumulator scales of its contract, post-norm BatchNorm, s_skip, s_out)
    of every residual step of the model, quantized as `IntegerConstants.from_qat` does."""
    s, out = model.embed_quant.export_scale(), []
    for block in model.params().trunk:
        s_skip = s
        for p in block:
            c, s_out = _quantize_step(p, s, s_skip if p.residual else None, "step")
            acc_scale = c["contract"].pop("acc_scale")
            c["expand"].pop("acc_scale")
            if p.residual:
                step = QuantizedStep(p.stencil, c, p.snap_contract)
                out.append((step, acc_scale, p.post_norm, s_skip, s_out))
            s = s_out
    return out


# Bits of each residual multiplier: |M| has its leading 1 at bit 21 in the pre-adder form
# (surface, color) and at bit 15 in the two-mantissa form (BB), so M / 2**k is within a relative
# 2**-22 or 2**-16 of the real multiplier.
RESIDUAL_BITS = {"surface_d3_w16": 22, "bb144_w32": 16}


@pytest.mark.parametrize("name", list(RESIDUAL_BITS))
def test_residual_codes_round_the_real_post_norm_value(name):
    """Each residual code is the round-half-up of y = BN(x * s_skip + acc * acc_scale) / s_out,
    except within the multipliers' rounding error of a tie, and each multiplier is within that
    error of its real value. In the pre-adder form, a channel whose accumulator grid is 2**-20
    of the stream grid takes the largest skip shift, 18, and still rounds y."""
    code, width, nb = LAYOUTS[name]
    bits = RESIDUAL_BITS[name]
    model = random_model(code, 0, width=width, depth=2, monarch_blocks=nb)
    small = 3
    if bits == 22:
        step = _residual_steps(model)[0][0]
        e = int(step.skip_shift[small] - step.main_shift[small])
        with torch.no_grad():
            model.trunk[0].steps[0].gamma[small] *= 2.0 ** (e - 20)
    q = QuantizedDecoder.from_qat(model, code)
    if bits == 22:
        # 128 << 18 = 2**25: half the range of the 27-bit pre-adder.
        assert int(q.steps[0].skip_shift[small]) == 18
    rng = np.random.default_rng(0)
    for step, acc_scale, bn, s_skip, s_out in _residual_steps(model):
        var = bn.running_var.double() + bn.eps
        gain = bn.weight.detach().double() / var.sqrt()
        shift = bn.bias.detach().double() - bn.running_mean.double() * gain
        for c in range(width):
            g = Fraction(float(gain[c])) / Fraction(s_out)
            a = g * Fraction(s_skip)
            b = g * Fraction(float(acc_scale[c]))
            h = Fraction(float(shift[c])) / Fraction(s_out)
            k = int(step.shift[c])
            m_skip = Fraction(int(step.skip_mult[c]) << int(step.skip_shift[c]), 1 << k)
            m_main = Fraction(int(step.mult[c]) << int(step.main_shift[c]), 1 << k)
            assert abs(m_skip - a) <= abs(a) / 2**bits and abs(m_main - b) <= abs(b) / 2**bits
            # acc spans about twice the skip's range, within the reachable accumulator bound.
            reach = int(step.contract.bounds(128)[2][c])
            span = max(1, min(reach, math.floor(abs(256 * a / b))))
            x = rng.integers(-128, 128, 2000)
            acc = rng.integers(-span, span + 1, 2000)
            got = step.post(torch.from_numpy(x)[:, None], torch.from_numpy(acc)[:, None])
            for xi, ai, out in zip(x.tolist(), acc.tolist(), got[:, c].tolist(), strict=True):
                y = xi * a + ai * b + h
                want = min(max(_round_half_up(y), -128), 127)
                if out != want:
                    tie = abs(y + Fraction(1, 2) - round(y + Fraction(1, 2)))
                    band = (abs(xi * a) + abs(ai * b)) / 2**bits
                    assert abs(out - want) == 1 and tie <= band, (c, xi, ai)


def test_leaky_expand_requant_floors_negative_codes_and_saturates_at_both_rails():
    """The leaky expand requant rounds acc * rq / 2**28 half up to r, takes floor(r / 8) where
    r < 0, and clamps to [-128, 127]. At rq = 2**24 the sums reach both rails."""
    rq = 1 << 24
    acc = torch.arange(-17_800, 2_300)
    got = expand_requant(acc, torch.tensor(rq)).tolist()
    want = []
    for a in acc.tolist():
        r = math.floor(Fraction(a * rq, 1 << 28) + Fraction(1, 2))
        want.append(min(max(r if r >= 0 else r // 8, -128), 127))
    assert got == want
    assert min(want) == -128 and max(want) == 127


@st.composite
def requant_inputs(draw):
    """(acc, rq) with rq = 2**k, the multipliers that `_pow2_rq` makes. Each acc is a code times
    the period 2**(28 - k) plus an offset within half a period, so the bounds of the offset are
    ties. The codes pass both rails of the plain and of the leaky requant."""
    k = draw(st.integers(0, 28))
    half = 1 << (27 - k) if k < 28 else 0
    pairs = st.tuples(st.integers(-1100, 200), st.integers(-half, half))
    acc = [
        code * (1 << (28 - k)) + offset
        for code, offset in draw(st.lists(pairs, min_size=1, max_size=32))
    ]
    return acc, 1 << k


@given(requant_inputs())
def test_requants_round_half_up_at_every_power_of_two_multiplier(case):
    """requant gives round-half-up of acc * rq / 2**28 clamped to [-128, 127]; expand_requant
    takes floor(r / 8) of a negative r before the clamp."""
    acc, rq = case
    r = [math.floor(Fraction(a * rq, 1 << 28) + Fraction(1, 2)) for a in acc]
    acc, rq = torch.tensor(acc, dtype=torch.int64), torch.tensor(rq)
    assert requant(acc, rq).tolist() == [min(max(v, -128), 127) for v in r]
    leaky = [min(max(v if v >= 0 else v // 8, -128), 127) for v in r]
    assert expand_requant(acc, rq).tolist() == leaky
