"""Helpers that tests in several directories share: codes, decoders, stand-ins and oracles."""

import csv
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import IterableDataset

from cascade.config import compose
from cascade.data import CurriculumReader
from cascade.layout import input_layout
from cascade.model.decoder import Decoder
from cascade.model.presets import DecoderConfig
from cascade.simulate.codes import BB_CODES, ColorCode, SurfaceCode

# ---------------------------------------------------------------------------
# Codes and decoders


CODES = {
    "surface_d3": SurfaceCode(3),
    "bb72": BB_CODES["bb72"],
    "color_d3": ColorCode(3),
}
FRAMES = 4


def stencil_tables(stencil) -> tuple[torch.Tensor, torch.Tensor]:
    """The neighbor and target-type tables of a stencil, as `stencil_conv` takes them."""
    return torch.from_numpy(stencil.neighbors), torch.from_numpy(stencil.target_type)


def build(preset: str, code, seed: int = 0, depth: int = 2, **kw):
    """A small decoder of `preset` on `code`, a code or a key of `CODES`: width 16 and, unless
    `kw` sets it, GRU state size 16."""
    torch.manual_seed(seed)
    code = CODES[code] if isinstance(code, str) else code
    return Decoder(code, DecoderConfig(preset, width=16, depth=depth, **{"gru_hidden": 16, **kw}))


@torch.no_grad()
def moved_norms(model: nn.Module, x: torch.Tensor) -> nn.Module:
    """Give a cascade decoder gammas of order 1 and BatchNorm statistics moved by three
    training-mode passes on `x`; return it in evaluation mode."""
    for name, p in model.trunk.named_parameters():
        if name.endswith("gamma"):
            p.uniform_(0.5, 1.5)
    model.train()
    for _ in range(3):
        model(x)
    return model.eval()


def save_checkpoint(path: Path, cfg, model, **extra) -> Path:
    """Save a training checkpoint at `path`: the config `cfg` (a DictConfig or a dict) and the
    weights of `model` (a module, or a state dict with the "model." prefix), with `extra` keys."""
    if isinstance(cfg, DictConfig):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    state = (
        model
        if isinstance(model, dict)
        else {f"model.{k}": v for k, v in model.state_dict().items()}
    )
    torch.save({"hyper_parameters": {"cfg": cfg}, "state_dict": state, **extra}, path)
    return path


def random_syndromes(code, batch: int, seed: int) -> torch.Tensor:
    """Random codes (batch, FRAMES, *grid) on the check cells; cells without a check hold 0."""
    rng = np.random.default_rng(seed)
    layout = input_layout(code)
    x = np.zeros((batch, FRAMES, *layout.shape), dtype=np.int8)
    cells = np.unique(layout.cells)
    x.reshape(batch, FRAMES, -1)[:, :, cells] = rng.integers(
        1, layout.embed_rows, (batch, FRAMES, len(cells))
    )
    return torch.from_numpy(x)


# ---------------------------------------------------------------------------
# Training stand-ins

FEATURES, HIDDEN = 8, 16


class TinyDecoder(nn.Module):
    """A learnable stand-in with the decoder's training interface.

    The input is (B, T, FEATURES) of +-1; the output is (B, 1), read from the last round.
    """

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(FEATURES, 2 * HIDDEN)  # Muon: two stacked (HIDDEN, FEATURES) maps
        self.norm = nn.BatchNorm1d(2 * HIDDEN)
        self.out = nn.Linear(2 * HIDDEN, 1)
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.register_buffer("scales_initialized", torch.tensor(False))
        self.init_scales_calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x.float() * self.log_scale.exp())
        h = self.norm(h.flatten(0, 1)).view_as(h)
        return self.out(torch.relu(h[:, -1]))

    def optimizer_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "muon": {self.inp.weight: (2, HIDDEN, FEATURES)},
            "lion": [self.inp.bias, self.norm.weight, self.norm.bias, self.out.weight,
                     self.out.bias],
            "scales": [self.log_scale],
        }  # fmt: skip

    @torch.no_grad()
    def init_scales(self, x: torch.Tensor) -> None:
        self.log_scale.fill_(-torch.log(x.float().abs().max()))
        self.scales_initialized.fill_(True)
        self.init_scales_calls += 1


class ToyStream(IterableDataset):
    """Batches (x, y, p): y is the sign of feature 0 in the last round.

    With `fixed`, every batch is the same, so a run's trajectory depends only on its steps.
    With `curriculum_path`, p comes from the curriculum file, as `cascade.data.Dataset` reads it.
    """

    def __init__(self, batch_size, p, seed=0, curriculum=None, fixed=False, **_):
        self.p, self.batch_size, self.seed, self.fixed = p, batch_size, seed, fixed
        self.curriculum = curriculum

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed)
        reader = self.curriculum and CurriculumReader(self.curriculum, self.p)
        batch = None
        self.first_p = reader.current_p() if reader else self.p
        while True:
            if batch is None or not self.fixed:
                x = torch.randint(0, 2, (self.batch_size, 3, FEATURES), generator=gen) * 2 - 1
                y = (x[:, -1, :1] > 0).float()
                batch = (x, y)
            yield (*batch, reader.current_p() if reader else self.p)


def make_config(recipe: str | None, tmp_path: Path, *overrides: str) -> DictConfig:
    """Compose `recipe`, or the base config for None, for a short CPU run in `tmp_path`."""
    return compose(
        *([f"+recipe={recipe}"] if recipe else []),
        f"output_dir={tmp_path}",
        "train.shots_per_step=64",
        "train.warmup_steps=5",
        "train.log_every_n_steps=5",
        "train.precision=32-true",
        "compile.enabled=false",
        "hardware.num_workers=0",
        # On a multi-GPU node, more devices make Lightning relaunch pytest once per rank.
        "hardware.devices=1",
        *overrides,
    )


def metric(path: Path, name: str) -> list[float]:
    """The logged values of `name` in a CSVLogger metrics file."""
    with open(path) as f:
        return [float(r[name]) for r in csv.DictReader(f) if r.get(name)]


# ---------------------------------------------------------------------------
# Muon oracle

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def rel(x: torch.Tensor, ref: torch.Tensor) -> float:
    """The relative Frobenius error of x against ref, in fp64."""
    return ((x.double() - ref.double()).norm() / ref.double().norm()).item()


def quintic_oracle(g: torch.Tensor) -> torch.Tensor:
    """Newton-Schulz in fp64 through the SVD: each singular value s of g / |g| goes through
    s -> a s + b s^3 + c s^5 five times; the singular vectors stay."""
    u, s, vh = torch.linalg.svd(g.double(), full_matrices=False)
    s = s / (g.double().norm(dim=(-2, -1), keepdim=True).squeeze(-1) + 1e-7)
    a, b, c = NS_COEFFS
    for _ in range(5):
        s = a * s + b * s**3 + c * s**5
    return u @ torch.diag_embed(s) @ vh


def normuon_oracle(g, mom, sec, betas=(0.95, 0.95)):
    """One NorMuon step in fp64, with Newton-Schulz through the SVD (`quintic_oracle`).

    Returns the update and the new momentum and second moment, all fp64.
    """
    mom = mom.double().lerp(g.double(), 1 - betas[0])
    x = quintic_oracle(g.double().lerp(mom, betas[0]))
    rows, cols = x.shape[-2:]
    norm = x.norm(dim=(-2, -1), keepdim=True)
    sec = sec.double().lerp((x * x).mean(-1, keepdim=True), 1 - betas[1])
    x = x / (sec.sqrt() + 1e-10)
    return x * (norm / x.norm(dim=(-2, -1), keepdim=True)) * max(1, rows / cols) ** 0.5, mom, sec


# ---------------------------------------------------------------------------
# The integer datapath

QUANT_FRAMES = 5


def quant_syndromes(code, shots: int, seed: int) -> torch.Tensor:
    """Random syndrome codes on the decoder's input cells; other cells hold 0.

    A check code is 0 (no detector) with probability 0.1, 2 (a detection event) with
    probability 0.1, and 1 otherwise. Color tiles hold the merged code 3 x + z.
    """
    rng = np.random.default_rng(seed)
    layout = input_layout(code)
    cells = np.unique(layout.cells)
    x = np.zeros((shots, QUANT_FRAMES, *layout.shape), dtype=np.int64)
    fires = lambda: rng.choice(3, (shots, QUANT_FRAMES, len(cells)), p=[0.1, 0.8, 0.1])
    x.reshape(shots, QUANT_FRAMES, -1)[:, :, cells] = (
        3 * fires() + fires() if layout.merged else fires()
    )
    return torch.from_numpy(x)


def bits_differ(a: torch.Tensor, b) -> int:
    """The number of float32 entries of a and b whose bits differ."""
    b = torch.as_tensor(np.ascontiguousarray(b))
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum())


# ---------------------------------------------------------------------------
# Kernel tests

# Unit roundoff of each dtype, and the relative error bound of one fp32 add. 2^-23 also bounds a
# truncating tensor-core add.
UNIT_ROUNDOFF = {torch.float32: 2.0**-24, torch.bfloat16: 2.0**-9}
FP32_ADD = 2.0**-23


def kernel_names(step, steps: int = 2, attempts: int = 3) -> set[str]:
    """The names of the CUDA kernels that `steps` calls of step() launch.

    The profiler starts after a device synchronize and records more than one call. A profile
    can hold the runtime calls but no kernel records at all (CUPTI drops them); a step that
    launches anything has kernel records, so such a profile repeats, up to `attempts` times.
    """
    for _ in range(attempts):
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(steps):
                step()
            torch.cuda.synchronize()
        events = prof.events()
        if any(e.device_type == torch.autograd.DeviceType.CUDA for e in events):
            break
    return {e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA}
