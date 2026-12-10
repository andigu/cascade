"""Exponential moving average (EMA) of the model weights."""

import itertools

import lightning as L
import torch
from lightning.pytorch.callbacks import WeightAveraging

from cascade.cuda_graph import GraphedCall


def _averaged_tensors(module: torch.nn.Module) -> list[torch.Tensor]:
    """Return the parameters and persistent buffers of `module`, the tensors the EMA averages.

    Non-persistent buffers are constants built from the config, such as index tables.
    """
    buffers = {
        id(b): b
        for m in module.modules()
        for name, b in m._buffers.items()
        if b is not None and name not in m._non_persistent_buffers_set
    }
    return list(itertools.chain(module.parameters(), buffers.values()))


class EMA(WeightAveraging):
    """EMA of the weights from optimizer step `start_step` on.

    Each update sets avg = avg + (1 - decay) * (current - avg) for floating-point tensors, and
    copies integer buffers such as BatchNorm counters. The first update copies the weights.
    Validation runs on the averaged weights. When training reaches `max_steps`, the averaged
    weights replace the model's. With `cuda_graph`, the update replays as a CUDA graph when the
    weights are on CUDA.

    Checkpoints hold the averaged weights in `state_dict` and the trained weights in
    `current_model_state`, as Lightning's `WeightAveraging` stores them. The final checkpoint
    also holds the trained weights there, so a resumed run continues from them. Before the first
    update, `state_dict` holds the initial weights; `averaging_state["n_averaged"]` is then 0.
    """

    def __init__(self, start_step: int, decay: float, cuda_graph: bool = False):
        super().__init__(use_buffers=True)
        self.start_step = start_step
        self.decay = decay
        self.cuda_graph = cuda_graph
        self._step = None  # the update function, built at the first update
        self._trained: dict | None = None  # the trained weights, once the average replaces them

    def should_update(self, step_idx: int | None = None, epoch_idx: int | None = None) -> bool:
        return step_idx is not None and step_idx >= self.start_step

    def _has_average(self) -> bool:
        return self._average_model is not None and bool(self._average_model.n_averaged > 0)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if trainer.global_step > self._latest_update_step and self.should_update(
            step_idx=trainer.global_step - 1
        ):
            self._update(pl_module)
            self._latest_update_step = trainer.global_step

    @torch.no_grad()
    def _update(self, pl_module: L.LightningModule) -> None:
        """Update the average. Only the first update of a launch reads `n_averaged` on the host."""
        average = self._average_model
        assert average is not None
        if self._step is None:
            mine = _averaged_tensors(average.module)
            theirs = [t.detach() for t in _averaged_tensors(pl_module)]
            floats = [(a, b) for a, b in zip(mine, theirs) if a.is_floating_point()]
            others = [(a, b) for a, b in zip(mine, theirs) if not a.is_floating_point()]
            self._pairs = [list(zip(*pairs)) if pairs else ([], []) for pairs in (floats, others)]

            def step():
                (fa, fb), (ia, ib) = self._pairs
                torch._foreach_lerp_(fa, fb, 1 - self.decay)
                if ia:
                    torch._foreach_copy_(ia, ib)

            graphed = self.cuda_graph and mine[0].is_cuda
            self._step = GraphedCall(step, 1) if graphed else step
            if not self._has_average():
                torch._foreach_copy_(mine, theirs)
                average.n_averaged += 1
                return
        self._step()
        average.n_averaged += 1

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """At `max_steps`, copy the averaged weights into the model, once an update has run."""
        if trainer.global_step >= trainer.max_steps and self._has_average():
            self._trained = {k: v.detach().clone() for k, v in pl_module.state_dict().items()}
            self._copy_average_to_current(pl_module)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        super().on_save_checkpoint(trainer, pl_module, checkpoint)
        if self._trained is not None and "current_model_state" in checkpoint:
            checkpoint["current_model_state"] = self._trained

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        if self._has_average():
            self._swap_models(pl_module)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if self._has_average():
            self._swap_models(pl_module)
