"""End-to-end runs of `python -m cascade.eval` on tiny random checkpoints on the CPU."""

import copy
import csv
import dataclasses

import numpy as np
import pytest
import sinter
import torch
from helpers import CODES, moved_norms, save_checkpoint

from cascade.builders import dataset_factory
from cascade.checkpoints import load_run
from cascade.eval.__main__ import main
from cascade.eval.forms import form
from cascade.eval.sample import EVAL_STREAM, Stop, evaluate
from cascade.eval.streaming import Streamer
from cascade.model.quant.fold import prepare_for_inference
from cascade.model.quant.integer import QuantizedDecoder

SEED = 3  # the training seed in the checkpoint config; evaluation samples with SEED + 1


def checkpoint(tmp_path, model, code, rounds: int, bias: float | None = None, schedule=None):
    """Save a training checkpoint of `model`. With `bias`, every logit equals the bias."""
    if bias is not None:
        with torch.no_grad():
            model.tail.readout.weight.zero_()
            model.tail.readout.bias.fill_(bias)
    if "_" in code.name:
        family, d = code.name.split("_d")
        code_cfg = {"family": family, "d": int(d), "name": code.name}
    else:
        code_cfg = {"family": "bb", "name": code.name}
    cfg = {
        "code": code_cfg,
        "circuit": {"rounds": rounds, "schedule": schedule},
        "noise": {"model": "depolarizing", "p": 0.01},
        "decoder": dataclasses.asdict(model.config),
        "seed": SEED,
    }
    return save_checkpoint(tmp_path / f"{code.name}_{bias}.ckpt", cfg, model)


def run(*argv):
    main([str(a) for a in argv])


def sampling(out, rank=0):
    return ["--out", out, "--rank", rank, "--device", "cpu", "--workers", 0, "--flush-seconds", 0]


def rows(out, rank=0):
    return sinter.read_stats_from_csv_files(out / f"rank_{rank}.csv")


def raw_rows(out, rank=0):
    """(shots, errors) of each CSV row, unmerged: sinter's reader sums rows of one task."""
    with (out / f"rank_{rank}.csv").open() as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        reader.fieldnames = [k.strip() for k in reader.fieldnames]
        return [(int(r["shots"]), int(r["errors"])) for r in reader]


def totals(stats):
    return sum(s.shots for s in stats), sum(s.errors for s in stats)


def test_sweep_counts_the_errors_of_constant_decoders(tmp_path, random_decoder):
    """The "always flipped" and "never flipped" decoders split the same shots between them."""
    code = CODES["surface_d3"]
    stats = {}
    for bias in (4.0, -4.0):
        path = checkpoint(tmp_path, random_decoder("rapids", code), code, 3, bias)
        out = tmp_path / f"out_{bias}"
        run("sweep", path, "--p", "0,0.03", "--batch-size", 16, "--max-shots", 64,
            "--target-errors", 10**6, *sampling(out))  # fmt: skip
        stats |= {(s.json_metadata["p"], bias): s for s in rows(out)}
    for s in stats.values():
        assert s.shots == 64
    # Without noise no observable flips: "always flipped" fails every shot, "never" none.
    assert (stats[0.0, 4.0].errors, stats[0.0, -4.0].errors) == (64, 0)
    # With noise some observables flip; each shot fails under exactly one of the two decoders.
    assert stats[0.03, 4.0].errors + stats[0.03, -4.0].errors == 64
    assert 0 < stats[0.03, -4.0].errors < 64


# A random decoder on 12 BB observables fails almost every shot, so BB runs the "never flipped"
# decoder at low p: it fails exactly the shots in which some basis observable flips. The train
# form decodes with the training module; the deployed form of the rapids preset with the integer
# reference `QuantizedDecoder`, whose logits cover the basis observables only. Each point of the
# sweep, a pair of p and rounds, samples its own stream, so two points do not decode the same
# shots.
@pytest.mark.parametrize("name,bias,ps,schedule", [("surface_d3", None, (0.02, 0.03), "xzzx"),
                                                   ("bb72", -4.0, (0.001, 0.002), None),
                                                   ("color_d3", None, (0.02, 0.03), None)],
                         ids=["surface-xzzx", "bb72-never-flipped", "color"])  # fmt: skip
@pytest.mark.parametrize("form", ["train", "deployed"])
def test_sweep_errors_equal_a_direct_decode_of_the_same_shots(
    tmp_path, random_decoder, name, bias, ps, schedule, form
):
    code = CODES[name]
    model = random_decoder("rapids", code, seed=7)
    path = checkpoint(tmp_path, model, code, 4, bias, schedule)
    args = ["sweep", path, "--p", ",".join(map(str, ps)), "--rounds", "4,5", "--batch-size", 8,
            "--max-shots", 24,
            "--target-errors", 10**6, "--form", form, *sampling(tmp_path / "out", rank=2)]  # fmt: skip
    if form == "train":
        run(*args)
    else:
        with pytest.warns(UserWarning):  # only the integer form warns
            run(*args)
    per_row = raw_rows(tmp_path / "out", rank=2)
    errors = sum(e for _, e in per_row)
    assert 0 < errors < 96
    assert {s.decoder.rsplit("_", 1)[1] for s in rows(tmp_path / "out", rank=2)} == {
        "train" if form == "train" else "int"
    }
    if form == "train":
        logits = basis_logits(model, code)
    else:
        logits = QuantizedDecoder.from_qat(model, code)
    # The same streams: the training seed, rank 2, the evaluation stream of each point. With
    # --flush-seconds 0 each batch gives one row.
    expected = []
    for i, (p, rounds) in enumerate((p, r) for p in ps for r in (4, 5)):
        expected += direct_errors(logits, code, rounds, p, schedule, rank=2, restart=0, batches=3,
                                  stream=EVAL_STREAM + i)  # fmt: skip
    assert per_row == expected


def basis_logits(model, code):
    """The logits of the basis observables of a training module."""
    return lambda x: model(x)[:, list(code.z_basis)]


def direct_errors(logits, code, rounds, p, schedule, rank, restart, batches, stream=EVAL_STREAM):
    """(shots, failed shots) of each batch of 8 of an evaluation stream, decoded directly by
    `logits`, which maps syndrome codes to the logits of the basis observables."""
    stream = iter(dataset_factory(code, rounds, "depolarizing", schedule)(
        batch_size=8, p=p, seed=SEED, rank=rank, restart=restart, stream=stream))  # fmt: skip
    out = []
    for _ in range(batches):
        x, labels, _ = next(stream)
        with torch.no_grad():
            final = logits(torch.from_numpy(x).long()).numpy()
        fails = np.zeros(len(x), dtype=bool)
        for j, i in enumerate(code.z_basis):  # a shot fails when any observable is wrong
            fails |= (final[:, j] > 0) != labels[:, i].astype(bool)
        out.append((8, int(fails.sum())))
    return out


def test_a_rerun_refuses_a_saved_point_and_resume_adds_new_shots(tmp_path, random_decoder):
    """A rerun stops on a point that the rows hold. With --resume it adds the shots of a new
    sampler stream (restart = rows saved) until the point holds --max-shots."""
    code = CODES["surface_d3"]
    model = random_decoder("rapids", code, seed=7)
    path = checkpoint(tmp_path, model, code, 4)
    args = ["sweep", path, "--p", 0.02, "--batch-size", 8, "--target-errors", 10**6,
            "--form", "train", *sampling(tmp_path / "out")]  # fmt: skip
    run(*args, "--max-shots", 16)
    with pytest.raises(SystemExit):
        run(*args, "--max-shots", 32)
    run(*args, "--max-shots", 32, "--resume")
    per_row = raw_rows(tmp_path / "out")
    logits = basis_logits(model, code)
    assert per_row[:2] == direct_errors(logits, code, 4, 0.02, None, 0, restart=0, batches=2)
    assert per_row[2:] == direct_errors(logits, code, 4, 0.02, None, 0, restart=2, batches=2)
    assert per_row[2:] != per_row[:2]


@pytest.mark.parametrize("block", ["inverted", "bottleneck"])
def test_deployed_cascade_form_is_the_folded_decoder_in_bf16(random_decoder, syndromes, block):
    """The deployed cascade form is a copy of the decoder with its BatchNorms folded, under bf16
    autocast; the decoder keeps its BatchNorms. Its logits equal, bit for bit, those of a copy
    that `prepare_for_inference` folds and that runs under bf16 autocast. Unfolded BatchNorms
    round otherwise in bf16. Training-mode passes first move the BatchNorm statistics, and a
    gamma of order 1 gives the folded residual branches weight in the logits."""
    code = CODES["bb72"]
    x = syndromes(code, 4, 32, p=0.02, seed=3)
    model = moved_norms(random_decoder("cascade", code, seed=4, block=block), x)
    folded = copy.deepcopy(model)
    prepare_for_inference(folded)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        want = folded(x)[:, list(code.z_basis)].float()
    decode = form(model, code)
    assert decode.name == "bf16"
    assert any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    assert torch.equal(decode(x), want)


def test_long_sample_streams_the_errors_of_the_whole_shot_sweep(tmp_path, random_decoder):
    code = CODES["surface_d3"]
    path = checkpoint(tmp_path, random_decoder("rapids", code, seed=5, depth=3), code, 3)
    common = ["--p", "0.02", "--batch-size", 8, "--max-shots", 32, "--target-errors", 10**6]
    run("sweep", path, "--rounds", 30, "--form", "train", *common, *sampling(tmp_path / "whole"))
    with pytest.warns(UserWarning, match="not finalized"):  # the integer form of a raw checkpoint
        run("long", "sample", path, "--rounds", 30, "--chunk-rounds", 4, *common,
            *sampling(tmp_path / "streamed"))  # fmt: skip
    whole, streamed = totals(rows(tmp_path / "whole")), totals(rows(tmp_path / "streamed"))
    assert whole == streamed
    assert whole[0] == 32 and whole[1] > 0


# The decoder always predicts a flip, and at p = 0 no observable flips, so every shot fails and
# the first batch reaches 5 errors. On the surface code the precision rule is off. BB has twelve
# observables: the precision rule of one observable does not apply, so a point with the target
# errors stops even though its parity-form relative error is undefined.
@pytest.mark.parametrize(
    "name,rounds,target_rel",
    [pytest.param("surface_d3", 6, "inf", id="surface-precision-off"),
     pytest.param("bb72", 4, 0.2, id="bb-errors-alone")],
)  # fmt: skip
def test_long_sample_stops_at_the_target_errors(tmp_path, random_decoder, name, rounds, target_rel):
    code = CODES[name]
    path = checkpoint(tmp_path, random_decoder("rapids", code), code, 2, bias=4.0)
    run("long", "sample", path, "--p", "0", "--rounds", rounds, "--batch-size", 8,
        "--target-errors", 5, "--target-rel", target_rel, "--max-shots", 64,
        *sampling(tmp_path / "out"))  # fmt: skip
    assert totals(rows(tmp_path / "out")) == (8, 8)


def test_evaluate_in_python_counts_the_errors_of_a_direct_decode(tmp_path, random_decoder):
    """`evaluate` from Python, without a rows file, decodes the shots of the training seed, its
    rank and evaluation stream, and returns their failures: those of a direct decode of the same
    stream. It writes nothing."""
    code = CODES["surface_d3"]
    path = checkpoint(tmp_path, random_decoder("rapids", code, seed=7), code, 4)
    run = load_run(path)
    stats = evaluate(run.form("train"), run, 0.03, 4, batch_size=8, stop=Stop(max_shots=24),
                     rank=1, stream=5)  # fmt: skip
    want = direct_errors(basis_logits(run.model, code), code, 4, 0.03, None, rank=1, restart=0,
                         batches=3, stream=EVAL_STREAM + 5)  # fmt: skip
    assert (stats.shots, stats.errors) == (24, sum(e for _, e in want))
    assert 0 < stats.errors < 24
    assert stats.decoder.endswith("_train")
    assert list(tmp_path.iterdir()) == [path]


def test_long_sample_and_sweep_score_the_same_cascade_form(tmp_path, random_decoder):
    """`eval long sample` and `eval sweep` score the same form by default: the folded bf16
    decoder for the cascade preset. Each command's failures equal those of a direct decode of
    the same shots by that form, whole (`sweep`) or streamed in windows (`long sample`)."""
    code = CODES["surface_d3"]
    path = checkpoint(tmp_path, random_decoder("cascade", code, seed=5, depth=2), code, 3)
    common = ["--p", "0.02", "--rounds", 12, "--batch-size", 8, "--max-shots", 32,
              "--target-errors", 10**6]  # fmt: skip
    run("sweep", path, *common, *sampling(tmp_path / "whole"))
    run("long", "sample", path, "--chunk-rounds", 4, *common, *sampling(tmp_path / "streamed"))
    names = {s.decoder for d in ("whole", "streamed") for s in rows(tmp_path / d)}
    assert len(names) == 1 and names.pop().endswith("_bf16")
    form = load_run(path).form()
    for out, decode in (("whole", form), ("streamed", Streamer(form, code, 4))):
        want = direct_errors(decode, code, 12, 0.02, None, rank=0, restart=0, batches=4)
        assert raw_rows(tmp_path / out) == want, out
        assert 0 < sum(e for _, e in want) < 32
