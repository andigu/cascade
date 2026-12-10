"""One path from training to the FPGA at d = 3, through the commands of docs/guide.md.

The chain trains rapids_surface_d3 for 3 steps on the CPU, finalizes and exports the checkpoint,
and generates the RTL of build surface_compact_d3 from the export into its default directory. The cosim tier
(`pytest -m cosim`) also co-simulates the generated RTL against the NumPy integer oracle.
"""

import json
import shutil

import numpy as np
import pytest
import torch
from fpga_tools import environment, run_module

from cascade.checkpoints import load_run
from cascade.model.quant.reference import np_decoder

BUILD = "surface_compact_d3"
# A 3-step CPU run of the recipe: small batches, no compilation, fp32.
TRAIN = ["+recipe=rapids_surface_d3", "train.max_steps=3", "train.shots_per_step=16",
         "train.precision=32-true", "compile.enabled=false", "hardware.num_workers=0", "hardware.devices=1"]  # fmt: skip


def ok(done) -> None:
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Run train, finalize --export and flow gen; return the folder of their outputs."""
    pytest.importorskip("da4ml", reason="needs the fpga extra")
    tmp = tmp_path_factory.mktemp("chain")
    env = environment(tmp / "build")
    ok(run_module("cascade.train", *TRAIN, f"output_dir={tmp / 'run'}", env=env))
    ok(run_module("cascade.export", "finalize", tmp / "run", "--export", "--shots", "256",
                  "--batch-size", "64", "--passes", "1", env=env))  # fmt: skip
    ok(run_module("cascade.fpga.flow", "gen", BUILD, "--export", tmp / "run" / "export.npz",
                  env=env))  # fmt: skip
    return tmp


def test_chain_generates_the_build_of_the_decoder_that_eval_scores(chain):
    """The generated RTL holds the parameters of the export unchanged, and the deployed form that
    `eval sweep` scores gives the logits of the NumPy integer oracle on that export, bit for
    bit."""
    gen = chain / "build" / "fpga" / "gen" / BUILD
    with np.load(chain / "run" / "export.npz") as e, np.load(gen / "params.npz") as g:
        export = {k: e[k] for k in e.files}
        assert "expand_w1" in g.files
        assert all(np.array_equal(g[k], export[k]) for k in g.files)
    run = load_run(chain / "run")
    assert run.path == chain / "run" / "final.ckpt" and run.finalized
    decode = run.form()
    x, _, _ = next(iter(run.dataset(batch_size=64, p=0.01, seed=5)))
    x = torch.from_numpy(x).long()
    _, oracle = np_decoder(export, x.flatten(2)[:, :, run.model.input_index].numpy())
    assert decode.name == "int"
    assert np.array_equal(decode(x).numpy(), oracle[:, -1])


@pytest.mark.cosim
def test_chain_cosim_matches_the_oracle(chain, tmp_path):
    """The RTL of the trained decoder matches the NumPy integer oracle on every probe."""
    if shutil.which("verilator") is None:
        pytest.skip("verilator is not on PATH: the chain stopped after fpga.gen")
    out = tmp_path / "cosim"
    ok(run_module("cascade.fpga.flow", "cosim", BUILD, "--out", out,
                  env=environment(chain / "build")))  # fmt: skip
    comparison = json.loads((out / "comparison.json").read_text())
    assert comparison["status"] == "PASS" and comparison["failed_probes"] == []
    assert comparison["probes"]["logit"]["expected_rows"] > 0
