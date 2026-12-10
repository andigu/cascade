"""Lightning module that trains a decoder with binary cross-entropy, Muon and the noise curriculum."""

import logging
from collections.abc import Callable
from pathlib import Path

import lightning as L
import torch
import torch.nn.functional as F
from lightning.pytorch.utilities.exceptions import SIGTERMException
from omegaconf import DictConfig, OmegaConf
from torch import nn

from cascade.cuda_graph import GraphedCall
from cascade.data.curriculum import Curriculum, curriculum_from_config, write_curriculum
from cascade.train.optim import Muon

log = logging.getLogger(__name__)

# The logged loss and inaccuracy are means over this many recent steps.
METRIC_WINDOW = 100
# Steps between two checks for the early end of stage 1, and between two writes of the
# curriculum file. An early end of stage 1 takes effect at the check after the one that saw it.
CURRICULUM_CHECK_EVERY = 10
# Eager steps before the forward and backward are recorded in a CUDA graph.
STEP_GRAPH_WARMUP = 3
# Steps between two broadcasts of the SIGTERM flag under DDP; see `_sparse_sigterm_check`.
SIGTERM_CHECK_EVERY = 50


def lr_schedule(
    warmup: int, total: int, floor: float, cooldown_frac: float
) -> Callable[[int], float]:
    """Return the warmup-stable-decay learning-rate factor of the 0-based scheduler step.

    With s = step + 1, the factor rises as s / warmup while s < warmup. It then holds 1 until
    the last `cooldown_frac` of the `total` steps, and decays linearly to `floor` at step `total`.
    """
    cooldown = int(cooldown_frac * total)

    def factor(step: int) -> float:
        s = step + 1
        if s < warmup:
            return s / warmup
        if s < total - cooldown:
            return 1.0
        return floor + (1 - floor) * max(total - s, 0) / max(cooldown, 1)

    return factor


def loss_and_stats(logits: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the binary cross-entropy and [loss, inaccuracy] in fp64, detached."""
    loss = F.binary_cross_entropy_with_logits(logits, y.float())
    inacc = ((logits > 0) != y.bool()).float().mean()
    return loss, torch.stack([loss.detach(), inacc]).double()


def _sparse_sigterm_check(trainer: L.Trainer, every: int) -> None:
    """Under DDP, stop every rank at the same step after a SIGTERM; check every `every` steps.

    Lightning broadcasts rank zero's SIGTERM flag at every step, and the host waits for the
    device to read it. Its signal handler also runs a broadcast, and each rank stops at the end
    of the step in which its own handler ran. A rank that stops alone, or a handler broadcast
    that pairs with another collective, leaves the other ranks waiting forever. Here the handler
    only records the signal. Every `every` steps, rank zero broadcasts its record, and all ranks
    stop together. This patches two private Lightning methods.
    """
    if trainer.world_size == 1:
        return
    signalled = False

    def notify(signum, frame) -> None:
        nonlocal signalled
        launcher = trainer.strategy.launcher
        if not signalled and launcher is not None:
            launcher.kill(signum)  # a launcher that started the other ranks passes the signal on
        signalled = True

    def sparse() -> None:
        if trainer.global_step % every:
            return
        flag = torch.tensor([int(signalled)], device=trainer.strategy.root_device)
        torch.distributed.broadcast(flag, src=0)
        if flag.item():
            trainer._signal_connector.received_sigterm = True
            raise SIGTERMException

    trainer._signal_connector._sigterm_notifier_fn = notify
    trainer.fit_loop.epoch_loop._broadcast_sigterm_tensor = sparse


def _distributed() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


class GraphedStep:
    """Forward and backward of one batch, replayed as one CUDA graph.

    The first STEP_GRAPH_WARMUP steps run eagerly; the next step records the graph. The gradients of all parameters are views
    of one flat buffer at fixed addresses. Under DDP, one all-reduce averages that buffer over the
    ranks in place of DDP's bucketed all-reduce, and the step broadcasts rank zero's buffers
    before the forward, as DDP does.
    """

    def __init__(self, module: "DecoderModule", x: torch.Tensor, y: torch.Tensor):
        self.loss_and_stats = module.loss_and_stats
        # All buffers at the first step, then the floating-point ones (the BatchNorm statistics).
        # The others are index tables or counters that every rank changes alike.
        self.buffers = list(module.buffers())
        self.float_buffers = [b for b in self.buffers if b.is_floating_point()]
        self.buffers_synced = False
        self.x = torch.empty_like(x)
        self.y = torch.empty_like(y)
        params = self.params = [p for p in module.parameters() if p.requires_grad]
        if len({p.dtype for p in params}) != 1:
            raise ValueError("the flat gradient buffer needs one parameter dtype")
        self.flat_grad = torch.zeros(
            sum(p.numel() for p in params), device=x.device, dtype=params[0].dtype
        )
        views = self.flat_grad.split([p.numel() for p in params])
        for p, v in zip(params, views):
            p.grad = v.view_as(p)
        self.graph = GraphedCall(self._forward_backward, STEP_GRAPH_WARMUP, side_stream=True)

    def _forward_backward(self):
        # autograd.grad runs no AccumulateGrad node and no DDP hook; one cat fills the buffer.
        # The step runs inside Lightning's autocast. The backward runs outside it, as Lightning's
        # eager backward does: autocast would recast the backward's own products.
        loss, stats = self.loss_and_stats(self.x, self.y)
        with torch.autocast(self.x.device.type, enabled=False):
            grads = torch.autograd.grad(loss, self.params)
        torch.cat([g.reshape(-1) for g in grads], out=self.flat_grad)
        return loss.detach(), stats

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        distributed = _distributed()
        if distributed:
            torch.distributed._broadcast_coalesced(
                torch.distributed.distributed_c10d._get_default_group(),
                self.float_buffers if self.buffers_synced else self.buffers,
                250 * 1024 * 1024,
                0,
            )
            self.buffers_synced = True
        self.x.copy_(x)
        self.y.copy_(y)
        outputs = self.graph()
        if distributed:
            torch.distributed.all_reduce(self.flat_grad, op=torch.distributed.ReduceOp.AVG)
        return outputs


class DecoderModule(L.LightningModule):
    """Trains `model` on batches (x, y, p) from `cascade.data.Dataset`.

    The model maps x to logits (B, K); the loss scores them against the labels y (B, K). The
    model provides `optimizer_groups()` ("muon", a map from each Muon parameter to its shape,
    and the "lion" and "scales" lists), `init_scales(x)` and the `scales_initialized` buffer.

    The module logs the running means of the loss and the inaccuracy, prefixed `stage<n>/`
    under a curriculum, and the curriculum rate `curriculum_p`. With `curriculum_path`, rank
    zero publishes the curriculum rate there for the data workers.
    """

    def __init__(self, cfg: DictConfig, model: nn.Module, curriculum_path: Path | None = None):
        super().__init__()
        self.save_hyperparameters({"cfg": OmegaConf.to_container(cfg, resolve=True)})
        self.cfg = cfg
        self.model = model
        self.curriculum: Curriculum | None = curriculum_from_config(cfg)
        self.curriculum_path = curriculum_path
        self._written_p: float | None = None
        self._start_step = 0  # the step a resumed run starts from
        self._loss_fn = loss_and_stats
        self.graphed = False  # set in `setup`, once the device is known
        self._graphed_step: GraphedStep | None = None
        self._metric_window: torch.Tensor | None = None
        self._metric_count = 0
        self._stage1_pending = None  # (host copy, CUDA event) of the last stage-1 decision
        self._scales_ready = False

    def setup(self, stage: str) -> None:
        # torch.compile and CUDA graphs run on CUDA only.
        cfg = self.cfg
        cuda = self.trainer.strategy.root_device.type == "cuda"
        if not cuda and (cfg.compile.enabled or cfg.train.cuda_graph):
            log.info("Not on CUDA: torch.compile and CUDA graphs are off")
        if cfg.compile.enabled and cuda:
            self._loss_fn = torch.compile(loss_and_stats)
            self.model.compile()
        self.graphed = bool(cfg.train.cuda_graph) and cuda
        _sparse_sigterm_check(self.trainer, SIGTERM_CHECK_EVERY)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def loss_and_stats(self, x: torch.Tensor, y: torch.Tensor):
        return self._loss_fn(self.model(x), y)

    # Curriculum.

    def publish_p(self, step: int) -> None:
        """On rank zero, write the curriculum rate of `step` to the curriculum file if it changed."""
        if self.curriculum is None or self.curriculum_path is None:
            return
        if not self.trainer.is_global_zero:
            return
        p = self.curriculum.p(step)
        if p != self._written_p:
            write_curriculum(self.curriculum_path, p)
            self._written_p = p

    def _poll_stage1(self, inacc: torch.Tensor) -> None:
        """End stage 1 once the running inaccuracy reaches the target.

        Every CURRICULUM_CHECK_EVERY steps, rank zero compares the running inaccuracy with the
        target on the device and broadcasts the result. The host reads the result at the next
        check, when its copy has finished, so the check never waits for the device. Every rank
        then ends stage 1 at the same step.
        """
        assert self.curriculum is not None and self.curriculum.inacc_target is not None
        step = self.global_step
        if step % CURRICULUM_CHECK_EVERY:
            return
        if self._stage1_pending is not None:
            host, event = self._stage1_pending
            self._stage1_pending = None
            if event is not None:
                event.synchronize()
            if host[0] > 0:
                self.curriculum.end_stage1(step)
                if self.trainer.is_global_zero:
                    log.info("Stage 1 ended at step %d (inaccuracy %.6f)", step, float(host[1]))
                return
        decision = torch.stack([(inacc <= self.curriculum.inacc_target).double(), inacc])
        if _distributed():
            torch.distributed.broadcast(decision, src=0)
        event = None
        if decision.is_cuda:
            host = torch.empty(2, dtype=torch.float64, pin_memory=True)
            host.copy_(decision, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            host = decision
        self._stage1_pending = (host, event)

    # Training.

    def _running_means(self, stats: torch.Tensor) -> torch.Tensor:
        """Return the means of the last METRIC_WINDOW (loss, inaccuracy) pairs, on the device."""
        if self._metric_window is None:
            self._metric_window = stats.new_zeros(2, METRIC_WINDOW)
        self._metric_window[:, self._metric_count % METRIC_WINDOW] = stats
        self._metric_count += 1
        return self._metric_window.sum(1) / min(self._metric_count, METRIC_WINDOW)

    def backward(self, loss, *args, **kwargs) -> None:
        # The graphed step has already run the backward.
        if not self.graphed:
            super().backward(loss, *args, **kwargs)

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer) -> None:
        # The graphed step overwrites the gradients, which must keep their addresses.
        if not self.graphed:
            super().optimizer_zero_grad(epoch, batch_idx, optimizer)

    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        if self.graphed:
            if self._graphed_step is None:
                self._graphed_step = GraphedStep(self, x, y)
            loss, stats = self._graphed_step(x, y)
        else:
            loss, stats = self.loss_and_stats(x, y)
        if _distributed():
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.AVG)
        loss_mean, inacc_mean = self._running_means(stats)
        prefix = ""
        if self.curriculum is not None:
            if self.curriculum.can_end_stage1(self.global_step):
                self._poll_stage1(inacc_mean)
            if self.global_step % CURRICULUM_CHECK_EVERY == 0:
                self.publish_p(self.global_step)
            prefix = f"stage{self.curriculum.stage(self.global_step)}/"
        # Lightning writes step metrics every log_every_n_steps steps; skip the other calls.
        if self.trainer._logger_connector.should_update_logs:
            self.log(f"{prefix}loss", loss_mean)
            self.log(f"{prefix}inacc", inacc_mean)
            if self.curriculum is not None:
                p = torch.tensor(self.curriculum.p(self.global_step))
                self.log("curriculum_p", p, rank_zero_only=True)
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0) -> None:
        x, y, p = batch
        loss, stats = self.loss_and_stats(x, y)
        name = f"val/p={float(p):.4g}"
        self.log(f"{name}/loss", loss, add_dataloader_idx=False, sync_dist=True)
        self.log(f"{name}/inacc", stats[1].float(), add_dataloader_idx=False, sync_dist=True)

    def configure_optimizers(self):
        t = self.cfg.train
        optimizer = Muon.from_config(self.model, t, cuda_graph=self.graphed)
        factor = lr_schedule(t.warmup_steps, t.max_steps, t.lr_floor, t.cooldown_frac)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_fit_start(self) -> None:
        # Lightning restores a checkpoint before this hook and starts the data workers after it.
        # The barrier holds every rank's workers until the file holds the right rate.
        self.publish_p(self._start_step)
        self.trainer.strategy.barrier()

    def on_train_start(self) -> None:
        if self.graphed:
            # The graphed step averages the gradients and broadcasts the buffers itself.
            ddp = self.trainer.strategy.model
            if hasattr(ddp, "require_backward_grad_sync"):
                ddp.require_backward_grad_sync = False
                ddp.require_forward_param_sync = False

    def on_train_batch_start(self, batch, batch_idx) -> None:
        """Set the activation scales from the first batch, unless the model's
        `scales_initialized` flag says they are set. The flag is read once per launch.

        Under DDP the ranks average the scales, so all replicas start alike.
        """
        if self._scales_ready:
            return
        self._scales_ready = True
        if bool(self.model.scales_initialized):
            return
        shots = self.cfg.train.init_scale_shots
        x = batch[0] if shots is None else batch[0][:shots]
        self.model.init_scales(x)
        scales = self.model.optimizer_groups()["scales"]
        if _distributed():
            for p in scales:
                torch.distributed.all_reduce(p.data, op=torch.distributed.ReduceOp.AVG)
        log.info("Set %d activation scales", len(scales))

    def on_save_checkpoint(self, checkpoint) -> None:
        if self.curriculum is not None:
            checkpoint["curriculum"] = self.curriculum.state_dict()

    def on_load_checkpoint(self, checkpoint) -> None:
        self._start_step = checkpoint["global_step"]
        if self.curriculum is not None:
            self.curriculum.load_state_dict(checkpoint["curriculum"])
