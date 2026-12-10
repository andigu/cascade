"""The checkpoint callback of training."""

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

# Steps between two checks of the checkpoint timer.
CHECKPOINT_CHECK_EVERY = 50


class Checkpoint(ModelCheckpoint):
    """Save `step=<n>.ckpt` and `last.ckpt` on a wall-clock timer and at the end of every launch.

    A timed save comes up to CHECKPOINT_CHECK_EVERY steps late. The class saves the final step
    itself, because Lightning saves at the end of training only if the launch has saved nothing.
    """

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if trainer.global_step % CHECKPOINT_CHECK_EVERY == 0:
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._last_global_step_saved != trainer.global_step:
            candidates = self._monitor_candidates(trainer)
            self._save_topk_checkpoint(trainer, candidates)
            self._save_last_checkpoint(trainer, candidates)
