"""Training under DDP: two CPU processes on the gloo backend."""

import os
import socket
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).parents[1]

# One rank of a two-rank run of the stand-in decoder. Rank zero signals itself SIGTERM after
# step `signal_step`; the SIGTERM check runs every `every` steps.
WORKER = """
import os, signal, sys
from datetime import timedelta
from pathlib import Path

import lightning as L
import torch
from helpers import TinyDecoder, ToyStream, make_config
from lightning.pytorch.strategies import DDPStrategy
from torch.utils.data import DataLoader

from cascade.train import module as m

out, every, signal_step = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rank = int(os.environ["RANK"])
m.SIGTERM_CHECK_EVERY = every


class Signal(L.Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if rank == 0 and trainer.global_step == signal_step:
            os.kill(os.getpid(), signal.SIGTERM)


cfg = make_config("cascade_surface_d7", out, "curriculum.enabled=false")
torch.manual_seed(0)
module = m.DecoderModule(cfg, TinyDecoder())
trainer = L.Trainer(
    accelerator="cpu", devices=2, strategy=DDPStrategy(timeout=timedelta(seconds=20)),
    max_steps=100, logger=False, enable_checkpointing=False, enable_progress_bar=False,
    enable_model_summary=False, callbacks=[Signal()],
)
try:
    trainer.fit(module, DataLoader(ToyStream(32, 5e-3, seed=rank), batch_size=None))
finally:
    (out / f"rank{rank}").write_text(str(trainer.global_step))
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_sigterm_on_rank_zero_stops_every_rank_at_the_same_check(tmp_path):
    """A SIGTERM on rank zero after step 5 stops both ranks after step 8, the next check of
    every 4 steps, and neither rank waits on the other."""
    env = os.environ | {
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(_free_port()),
        "WORLD_SIZE": "2",
        "PYTHONPATH": os.pathsep.join([str(TESTS), os.environ.get("PYTHONPATH", "")]),
    }
    if sys.platform == "darwin":
        env["GLOO_SOCKET_IFNAME"] = "lo0"
    ranks = [
        subprocess.Popen(
            [sys.executable, "-c", WORKER, str(tmp_path), "4", "5"],
            env=env | {"RANK": str(r), "LOCAL_RANK": str(r), "NODE_RANK": "0"},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        for r in range(2)
    ]
    try:
        logs = [p.communicate(timeout=120)[1].decode() for p in ranks]
    finally:
        for p in ranks:
            p.kill()
    steps = [f.read_text() if (f := tmp_path / f"rank{r}").exists() else None for r in range(2)]
    assert steps == ["8", "8"], "\n".join(logs)
