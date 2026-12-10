"""The training loop (EMA, resume and the presets end to end, on the CPU with stand-ins) and the
learning-rate schedule."""

import json

import lightning as L
import pytest
import torch
from helpers import TinyDecoder, ToyStream, make_config, metric, save_checkpoint
from torch.utils.data import DataLoader

from cascade.builders import build_model
from cascade.checkpoints import load_run
from cascade.config import compose
from cascade.train.ema import EMA
from cascade.train.module import DecoderModule, lr_schedule
from cascade.train.run import train


class Recorder(L.Callback):
    """Keep the model's state after every optimizer step."""

    def __init__(self):
        self.states = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.states.append({k: v.clone() for k, v in pl_module.model.state_dict().items()})


def _fit_with_ema(tmp_path, max_steps, start_step, decay):
    cfg = make_config("cascade_surface_d7", tmp_path, "curriculum.enabled=false")
    torch.manual_seed(0)
    module = DecoderModule(cfg, TinyDecoder())
    recorder = Recorder()
    trainer = L.Trainer(
        accelerator="cpu", max_steps=max_steps, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False,
        callbacks=[EMA(start_step, decay), recorder],
    )  # fmt: skip
    trainer.fit(module, DataLoader(ToyStream(32, 5e-3, seed=1), batch_size=None))
    return module.model.state_dict(), recorder.states


def test_ema_weights_replace_the_model_at_the_end(tmp_path):
    """The final weights are the EMA of the weights after steps start_step + 1 .. max_steps,
    seeded with the first of them; integer buffers take the last value."""
    final, states = _fit_with_ema(tmp_path, max_steps=15, start_step=5, decay=0.8)
    average = {k: v.double() for k, v in states[5].items()}  # after step 6, the first update
    for state in states[6:]:
        for k, v in state.items():
            average[k] = (
                average[k] + 0.2 * (v.double() - average[k]) if v.is_floating_point() else v
            )
    assert not torch.equal(final["inp.weight"], states[-1]["inp.weight"])
    for k, v in final.items():
        # fp32 lerp against an fp64 recursion: a few fp32 ulps per step.
        torch.testing.assert_close(v.double(), average[k].double(), rtol=1e-5, atol=1e-6)


def test_ema_without_an_update_keeps_the_trained_weights(tmp_path):
    final, states = _fit_with_ema(tmp_path, max_steps=5, start_step=10, decay=0.8)
    for k, v in final.items():
        torch.testing.assert_close(v, states[-1][k], rtol=0, atol=0)


RESUME = (
    "+toy_fixed=true",  # every batch the same, so the weights depend only on the steps
    "train.lr_floor=1.0",  # no decay: the rate after the warmup does not depend on max_steps
    "ema.start_step=25",
    "ema.decay=0.9",
    "curriculum.stage1_steps=30",
    "curriculum.stage2_steps=10",
    "curriculum.inacc_target=0.9",  # reached at the first check: stage 1 ends at step 10
)


def _same_weights(a, b):
    for (k, v), w in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        torch.testing.assert_close(w, v, rtol=0, atol=0, msg=k)


def _interrupted(tmp_path, overrides):
    """Train 40 steps whole, and 20 steps then 20 more resumed. Return the three modules.

    `load_run` of the 20-step checkpoint must give the 20-step weights. The resumed run must
    end on the weights of the whole run."""
    run = lambda out, steps: train(
        make_config("rapids_surface_d3", tmp_path / out, f"train.max_steps={steps}", *overrides)
    )
    whole, first = run("a", 40), run("b", 20)
    loaded = load_run(tmp_path / "b" / "checkpoints" / "last.ckpt").model
    _same_weights(first.model, loaded)
    resumed = run("b", 40)
    _same_weights(whole.model, resumed.model)
    return whole, first, resumed


def test_resume_matches_an_uninterrupted_run(tmp_path, standins):
    """Before the EMA's first update, the EMA weights of a checkpoint are the trained ones."""
    whole, first, resumed = _interrupted(tmp_path, RESUME)
    assert resumed.global_step == whole.global_step == 40
    assert resumed.curriculum.state_dict() == whole.curriculum.state_dict()
    assert whole.curriculum.stage1_end == 10
    # The resumed run's first batch already has the rate of step 20, the end of the ramp.
    assert standins[-1].first_p == resumed.curriculum.p(20) == resumed.curriculum.end
    # The QAT hook runs on the first batch of a fresh run only.
    assert [m.model.init_scales_calls for m in (whole, first, resumed)] == [1, 1, 0]


def test_resume_after_the_ema_started_continues_from_the_trained_weights(tmp_path, standins):
    """A run that ends after the EMA started, then resumes, matches an uninterrupted run. Its
    last checkpoint gives `load_run` the average (the model ends on it) and the resumed run
    the trained weights."""
    _interrupted(tmp_path, [o if not o.startswith("ema.start_step") else "ema.start_step=10"
                            for o in RESUME])  # fmt: skip


def test_validation_runs_on_the_ema_and_leaves_training_alone(tmp_path, standins):
    """Validation swaps the EMA weights in and back out: the trained weights equal those of a
    run without validation, and the validation metrics are logged."""
    finals = []
    for val in (True, False):
        cfg = make_config(
            "cascade_surface_d7", tmp_path / str(val), "train.max_steps=30", "+toy_fixed=true",
            "ema.start_step=5", "ema.decay=0.8", f"val.enabled={val}", "val.p=[5.0e-3]",
            "val.every_n_steps=10", "val.num_batches=2",
        )  # fmt: skip
        finals.append(train(cfg).model.state_dict())
    for k, v in finals[0].items():
        torch.testing.assert_close(v, finals[1][k], rtol=0, atol=0, msg=k)
    metrics = tmp_path / "True" / "logs" / "version_0" / "metrics.csv"
    assert len(metric(metrics, "val/p=0.005/loss")) == 3


@pytest.mark.parametrize("recipe", ["cascade_surface_d7", "rapids_surface_d3"])
def test_preset_trains(recipe, tmp_path, standins):
    """On the CPU, the loss falls, the curriculum file reaches the target rate, and the final
    checkpoint loads the trained weights."""
    cfg = make_config(
        recipe, tmp_path, "train.max_steps=150", "train.muon_lr=0.05", "train.lion_lr=0.01",
        "curriculum.stage1_steps=20", "curriculum.stage2_steps=20", "curriculum.inacc_target=null",
        "ema.start_step=100", "ema.decay=0.9",
    )  # fmt: skip
    module = train(cfg)
    metrics = tmp_path / "logs" / "version_0" / "metrics.csv"
    first, last = metric(metrics, "stage1/loss")[0], metric(metrics, "stage3/loss")[-1]
    assert last < 0.5 * first
    assert json.loads((tmp_path / "curriculum.json").read_text())["p"] == cfg.noise.p
    loaded = load_run(tmp_path / "checkpoints" / "last.ckpt").model
    for k, v in module.model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[k], v, rtol=0, atol=0, msg=k)


@pytest.mark.parametrize("recipe", ["cascade_surface_d7", "rapids_surface_d3"])
def test_preset_trains_the_real_decoder(recipe, tmp_path):
    """With the real decoder and dataset at a tiny size, every parameter trains."""
    cfg = make_config(
        recipe, tmp_path, "train.max_steps=3", "train.shots_per_step=16", "code.d=3",
        "circuit.rounds=3", "decoder.width=16", "decoder.depth=1", "ema.start_step=1",
    )  # fmt: skip
    torch.manual_seed(0)
    initial = build_model(cfg).state_dict()
    module = train(cfg)
    for name, p in module.model.named_parameters():
        assert not torch.equal(p.detach().cpu(), initial[name]), f"{name} did not train"


def test_a_noise_group_trains_and_stage_1_starts_at_0_3_p(tmp_path):
    """The base config with the na10 noise group (which also sets the cz schedule) trains, and
    stage 1 runs at 0.3 noise.p."""
    cfg = make_config(
        None, tmp_path, "noise=na10", "train.max_steps=2", "train.shots_per_step=16", "code.d=3",
        "circuit.rounds=3", "decoder.width=16", "decoder.depth=1",
    )  # fmt: skip
    train(cfg)
    p = json.loads((tmp_path / "curriculum.json").read_text())["p"]
    assert p == pytest.approx(0.3 * cfg.noise.p, rel=1e-12)


def test_a_rerun_with_a_changed_config_refuses_to_resume(tmp_path, standins):
    """The rerun names the changed key, and a fresh start into the same folder refuses to mix
    with the old checkpoints. A longer run of the same config resumes, in its own folder or from
    an explicit checkpoint in another one, with keys under the free groups changed."""
    run = lambda *o: train(make_config("cascade_surface_d7", tmp_path, *o))
    run("train.max_steps=3", "curriculum.enabled=false")
    with pytest.raises(ValueError):
        run("train.max_steps=6", "curriculum.enabled=false", "train.muon_lr=2e-3")
    with pytest.raises(FileExistsError):
        run("train.max_steps=2", "curriculum.enabled=false", "ckpt_path=null")
    (tmp_path / "f").mkdir()
    (tmp_path / "f" / "final.ckpt").touch()  # a finalized checkpoint alone
    with pytest.raises(FileExistsError):
        run_f = make_config("cascade_surface_d7", tmp_path / "f", "ckpt_path=null",
                            "train.max_steps=1", "curriculum.enabled=false")  # fmt: skip
        train(run_f)
    assert run("train.max_steps=6", "curriculum.enabled=false").global_step == 6
    other = make_config(
        "cascade_surface_d7", tmp_path / "other", "train.max_steps=9", "curriculum.enabled=false",
        f"ckpt_path={tmp_path / 'checkpoints' / 'last.ckpt'}", "hardware.benchmark=false",
        "bench.batch_size=8",
    )  # fmt: skip
    resumed = train(other)
    assert resumed.global_step == 9
    # The QAT hook runs on the first batch of a fresh run only.
    assert resumed.model.init_scales_calls == 0


@pytest.mark.parametrize("n_averaged,loads", [(0, "current"), (1, "averaged")])
def test_load_run_takes_the_average_from_the_first_ema_update(tmp_path, n_averaged, loads):
    """A checkpoint holds the averaged weights in `state_dict` and the trained ones in
    `current_model_state`. `load_run` takes the averaged weights once the EMA has averaged one
    step, and the trained weights before."""
    cfg = compose("+recipe=rapids_surface_d3", "decoder.width=16", "decoder.depth=1")
    weights = {}
    for seed, name in enumerate(("averaged", "current")):
        torch.manual_seed(seed)
        weights[name] = {f"model.{k}": v for k, v in build_model(cfg).state_dict().items()}
    path = tmp_path / "ema.ckpt"
    save_checkpoint(path, cfg, weights["averaged"], current_model_state=weights["current"],
                    averaging_state={"n_averaged": torch.tensor(n_averaged)})  # fmt: skip
    model = load_run(path).model
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, weights[loads][f"model.{k}"], rtol=0, atol=0, msg=k)


def test_wsd_schedule_by_hand():
    f = lr_schedule(warmup=10, total=1000, floor=0.2, cooldown_frac=0.5)
    assert f(4) == pytest.approx(0.5)
    assert f(9) == f(498) == 1.0
    assert f(499) == pytest.approx(1.0)  # s = 500: the decay starts
    assert f(749) == pytest.approx(0.6)  # s = 750: halfway down to the floor
    assert f(999) == pytest.approx(0.2)
    assert f(1500) == pytest.approx(0.2)
