"""Arguments that several command lines share."""

import argparse
from pathlib import Path

import torch


def add_ckpt(parser, **kwargs) -> None:
    """Add the CKPT argument of the commands that load a trained decoder."""
    parser.add_argument("ckpt", type=Path, metavar="CKPT", **kwargs,
                        help="a run directory (its final.ckpt if present, else "
                        "checkpoints/last.ckpt), or a training checkpoint")  # fmt: skip


def add_device(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", help="cuda or cpu; the default is cuda when available")


def device_of(name: str | None) -> torch.device:
    """`name`, else cuda when available, else cpu."""
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))
