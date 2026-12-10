"""The `finalize` and `integer` commands of `cascade.export` on saved training checkpoints."""

import warnings
from pathlib import Path

import pytest
import torch
from helpers import save_checkpoint

from cascade.builders import build_code, random_model
from cascade.checkpoints import load_run
from cascade.config import compose
from cascade.export import main

COMMON = ["--device", "cpu", "--shots", "128", "--batch-size", "64", "--passes", "1"]
KEYS = ("width", "depth", "monarch_blocks", "gru_hidden")


def _state(code, cfg, seed: int) -> dict:
    """The checkpoint weights of a seeded random calibrated decoder of `cfg`."""
    model = random_model(code, seed, **{k: cfg.decoder[k] for k in KEYS})
    return {f"model.{k}": v for k, v in model.state_dict().items()}


@pytest.mark.parametrize("recipe", ["rapids_surface_d3", "rapids_color_d3"])
def test_finalize_recalibrates_the_last_checkpoint_that_it_exports(recipe, tmp_path: Path):
    """`finalize` of a run directory takes `checkpoints/last.ckpt`, not a checkpoint of a higher
    step. The result differs from it only in BatchNorm statistics, which follow --p. `integer` of
    the run directory then takes its `final.ckpt` and writes the bytes that `finalize --export`
    wrote. `integer` warns on the checkpoint that `finalize` did not write, and only on it."""
    cfg = compose(f"+recipe={recipe}", "decoder.depth=1")
    code = build_code(cfg.code)
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    for name, seed in (("step=10", 1), ("last", 0)):
        state = _state(code, cfg, seed)
        save_checkpoint(run / "checkpoints" / f"{name}.ckpt", cfg, state, global_step=10)
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    main(["finalize", str(run), "--export", str(a), *COMMON])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        main(["integer", str(run), str(b)])
    assert a.read_bytes() == b.read_bytes()
    with pytest.warns(UserWarning, match="not finalized"):
        main(["integer", str(run / "checkpoints" / "last.ckpt"), str(tmp_path / "raw.npz")])
    final = torch.load(run / "final.ckpt", weights_only=True)["state_dict"]
    # `state` is the checkpoint last.ckpt.
    changed = {k for k in state if not torch.equal(state[k], final[k])}
    assert changed and all(
        k.endswith(("running_mean", "running_var", "num_batches_tracked")) for k in changed
    )
    loaded = load_run(run).model
    assert all(torch.equal(v, final[f"model.{k}"]) for k, v in loaded.state_dict().items())
    # The run directory now holds final.ckpt; finalize still takes checkpoints/last.ckpt.
    main(["finalize", str(run), str(tmp_path / "other.ckpt"), "--p", "0.05", *COMMON])
    other = torch.load(tmp_path / "other.ckpt", weights_only=True)
    assert other["finalization"]["source"] == "last.ckpt"
    assert any(not torch.equal(other["state_dict"][k], final[k]) for k in changed)


def test_a_run_that_trains_on_after_finalize_reads_its_newer_last_checkpoint(tmp_path: Path):
    """Training that resumes after `finalize` leaves `final.ckpt` at an earlier step than
    `checkpoints/last.ckpt`. The run directory then loads `last.ckpt` with a warning, so `eval`
    and `integer` read the weights that training reached, not the older finalized ones."""
    cfg = compose("+recipe=rapids_surface_d3", "decoder.depth=1")
    code = build_code(cfg.code)
    run, last = tmp_path / "run", tmp_path / "run" / "checkpoints" / "last.ckpt"
    last.parent.mkdir(parents=True)
    save_checkpoint(last, cfg, _state(code, cfg, 0), global_step=10)
    main(["finalize", str(run), *COMMON])
    state = _state(code, cfg, 1)
    save_checkpoint(last, cfg, state, global_step=20)
    with pytest.warns(UserWarning, match="step 10"):
        loaded = load_run(run)
    assert loaded.path == last
    assert all(torch.equal(v, state[f"model.{k}"]) for k, v in loaded.model.state_dict().items())
    with pytest.warns(UserWarning, match="step 10"):
        main(["integer", str(run), str(tmp_path / "run.npz")])
    with pytest.warns(UserWarning, match="not finalized"):
        main(["integer", str(last), str(tmp_path / "last.npz")])
    assert (tmp_path / "run.npz").read_bytes() == (tmp_path / "last.npz").read_bytes()
