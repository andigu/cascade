"""Per-round rates and the stopping rule against hand-derived formulas."""

import math
import sys

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cascade.eval import rates

R3 = 0.01


# (function, shot or round rate, rounds, hand value, relative tolerance)
@pytest.mark.parametrize(
    ("fn", "rate", "rounds", "expected", "tol"),
    [
        # One round: the shot rate is the round rate.
        pytest.param(rates.per_round, 0.1, 1, 0.1, 1e-12, id="per-round-1"),
        # Two rounds flip an odd number of times with probability 2 r (1 - r); at P = 0.1,
        # r = (1 - sqrt(0.8)) / 2.
        pytest.param(rates.per_round, 0.1, 2, (1 - math.sqrt(0.8)) / 2, 1e-12, id="per-round-2"),
        # Three rounds: P = 3 r (1 - r)^2 + r^3.
        pytest.param(
            rates.per_round, 3 * R3 * (1 - R3) ** 2 + R3**3, 3, R3, 1e-9, id="per-round-3"
        ),
        pytest.param(rates.shot_rate, 0.03, 2, 2 * 0.03 * 0.97, 1e-12, id="shot-rate-2"),
        pytest.param(
            rates.shot_rate, 0.03, 3, 3 * 0.03 * 0.97**2 + 0.03**3, 1e-12, id="shot-rate-3"
        ),
        # Two rounds fail with probability 1 - (1 - r)^2; at r = 0.1 that is 0.19.
        pytest.param(rates.per_round_any, 0.19, 2, 0.1, 1e-12, id="per-round-any-2"),
        pytest.param(rates.per_round_any, 0.2, 1, 0.2, 1e-12, id="per-round-any-1"),
    ],
)
def test_rate_conversions_match_the_hand_formulas(fn, rate, rounds, expected, tol):
    assert fn(rate, rounds) == pytest.approx(expected, rel=tol)


@st.composite
def round_rates(draw):
    """(r, R) with r <= 0.2 and 2 r R <= 6, so 1 - 2 P stays above 4e-4, away from P = 1/2
    where the inversion loses every digit."""
    rounds = draw(st.integers(1, 10_000))
    return draw(st.floats(1e-6, min(0.2, 3 / rounds))), rounds


# Each round trip loses eps / r to the rounding of 1 - r (or 1 - 2 r), and eps / (R y r) to the
# rounding of y = 1 - 2 P (or 1 - P) under the R-th root. The bound is twice their sum.
@pytest.mark.parametrize(
    ("to_shot", "to_round"),
    [
        pytest.param(rates.shot_rate, rates.per_round, id="parity"),
        pytest.param(lambda r, n: 1 - (1 - r) ** n, rates.per_round_any, id="any-round"),
    ],
)
@given(case=round_rates())
def test_per_round_rates_invert_the_shot_rate(to_shot, to_round, case):
    r, rounds = case
    shot = to_shot(r, rounds)
    y = 1 - 2 * shot if to_round is rates.per_round else 1 - shot
    tol = 2 * sys.float_info.epsilon * (1 + 1 / (rounds * y)) / r
    assert to_round(shot, rounds) == pytest.approx(r, rel=tol, abs=0)


def test_rel_error_is_the_propagated_binomial_error():
    # One round: r = P, so the relative error is sqrt(P (1 - P) / n) / P.
    n, e = 10_000, 100
    p = e / n
    assert rates.rel_error(n, e, 1) == pytest.approx(math.sqrt(p * (1 - p) / n) / p, rel=1e-12)
    # R rounds: |dr/dP| sqrt(P (1 - P) / n) / r, with dr/dP by central difference of the
    # closed form r(P) = (1 - (1 - 2 P)^(1 / R)) / 2.
    rounds = 7

    def r(q):
        return (1 - (1 - 2 * q) ** (1 / rounds)) / 2

    h = 1e-7
    slope = (r(p + h) - r(p - h)) / (2 * h)
    expected = slope * math.sqrt(p * (1 - p) / n) / r(p)
    assert rates.rel_error(n, e, rounds) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("shots,errors", [(100, 0), (100, 50)], ids=["no-errors", "half"])
def test_rel_error_is_infinite_without_information(shots, errors):
    assert math.isinf(rates.rel_error(shots, errors, 5))


# A tight precision target binds at rel = 0.1; a loose one leaves the 20 errors binding.
@pytest.mark.parametrize("target_rel", [0.1, 1.0], ids=["precision-binds", "errors-bind"])
def test_shots_for_meets_the_stopping_rule_at_the_expected_errors(target_rel):
    round_rate, rounds, target_errors = 1e-3, 10, 20
    n = rates.shots_for(round_rate, rounds, target_errors, target_rel)
    errors = n * rates.shot_rate(round_rate, rounds)
    assert errors >= target_errors * (1 - 1e-12)
    # At the expected error count the relative error is at most the target. It equals the
    # target when the precision bound sets n.
    rel = rates.rel_error(n, errors, rounds)
    assert rel <= target_rel * (1 + 1e-9)
    binding = errors == pytest.approx(target_errors) or rel == pytest.approx(target_rel)
    assert binding
    if target_rel == 1.0:
        assert errors == pytest.approx(target_errors)


def test_shots_for_is_infinite_at_saturation():
    assert math.isinf(rates.shots_for(0.2, 1000, 10, 0.1))


# rel_error(10_000, 100, 1) = sqrt(0.99 / 100), about 0.0995.
@pytest.mark.parametrize(
    ("errors", "target_rel", "expected"),
    [(9, math.inf, False), (10, math.inf, True), (100, 0.1, True), (100, 0.099, False)],
    ids=["too-few-errors", "errors-only", "precise", "imprecise"],
)
def test_done_needs_both_errors_and_precision(errors, target_rel, expected):
    assert rates.done(10_000, errors, 1, 10, target_rel) == expected
