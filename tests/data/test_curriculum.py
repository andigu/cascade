"""The noise curriculum."""

from dataclasses import replace
from itertools import groupby, pairwise

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from cascade.data.curriculum import Curriculum


def test_rate_holds_steps_and_holds():
    c = Curriculum(start=1e-3, end=5e-3, stage1_steps=100, stage2_steps=40, levels=5)
    # Five levels 1e-3, 2e-3, ..., 5e-3; each lasts 40 / 5 = 8 steps.
    got = [c.p(s) for s in (0, 99, 100, 107, 108, 120, 131, 132, 139, 140, 10_000)]
    expected = [1e-3, 1e-3, 1e-3, 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 5e-3, 5e-3, 5e-3]
    assert got == pytest.approx(expected, rel=1e-12)
    assert [c.stage(s) for s in (99, 100, 139, 140)] == [1, 2, 2, 3]


@st.composite
def curricula(draw):
    """A curriculum whose stage 1 may have ended early."""
    stage1 = draw(st.integers(1, 50))
    c = Curriculum(
        start=draw(st.floats(1e-4, 2e-3)),
        end=draw(st.floats(3e-3, 1e-2)),
        stage1_steps=stage1,
        stage2_steps=draw(st.integers(1, 300)),
        levels=draw(st.integers(2, 64)),
        inacc_target=0.1,
    )
    early = draw(st.none() | st.integers(0, stage1 - 1))
    if early is not None:
        c.end_stage1(early)
    return c


@given(curricula())
@example(Curriculum(start=1.5e-3, end=4e-3, stage1_steps=100, stage2_steps=5000, levels=64))
def test_ramp_rises_through_evenly_spaced_levels_from_start_to_end(c):
    """Stage 1 holds start, and stage 3 holds end. Stage 2 rises from start through
    min(levels, stage-2 steps) levels of the even grid. Its runs differ in length by at most
    one. With a step per level, stage 2 ends on end. A restored state gives the same rates."""
    s1 = c.stage1_steps if c.stage1_end is None else c.stage1_end
    s3 = s1 + c.stage2_steps
    assert {c.p(s) for s in range(s1)} <= {c.start}
    ramp = [c.p(s) for s in range(s1, s3)]
    assert {c.p(s) for s in range(s3, s3 + 50)} == {c.end}
    assert ramp[0] == c.start and max(ramp) <= c.end
    assert all(a <= b for a, b in pairwise(ramp))
    runs = [len(list(run)) for _, run in groupby(ramp)]
    assert len(runs) == min(c.levels, c.stage2_steps)
    # Each level is start + k (end - start) / (levels - 1) for an integer k; the grid points
    # carry a few fp64 roundings, far below 1e-9 of a grid step.
    step = (c.end - c.start) / (c.levels - 1)
    assert all(abs(k - round(k)) < 1e-9 for k in ((p - c.start) / step for p in ramp))
    if c.stage2_steps >= c.levels:
        assert ramp[-1] == c.end and max(runs) - min(runs) <= 1
    restored = replace(c, stage1_end=None)
    restored.load_state_dict(c.state_dict())
    assert [restored.p(s) for s in range(s3)] == [c.p(s) for s in range(s3)]


@pytest.fixture
def early():
    """Five levels over 40 stage-2 steps; stage 1 may end early."""
    return Curriculum(1e-3, 5e-3, stage1_steps=100, stage2_steps=40, levels=5, inacc_target=0.1)


def test_early_end_of_stage1_moves_the_ramp(early):
    assert early.can_end_stage1(30)
    early.end_stage1(30)
    assert [early.p(s) for s in (29, 30, 50, 70)] == pytest.approx([1e-3, 1e-3, 3e-3, 5e-3])
    assert not early.can_end_stage1(31)
    with pytest.raises(RuntimeError):
        early.end_stage1(31)


def test_state_restores_the_early_end_and_rejects_other_settings(early):
    same, other = replace(early), replace(early, end=6e-3)
    early.end_stage1(30)
    state = early.state_dict()
    same.load_state_dict(state)
    assert same.p(50) == early.p(50)
    with pytest.raises(ValueError):
        other.load_state_dict(state)
