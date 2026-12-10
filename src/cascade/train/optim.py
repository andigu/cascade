"""Muon: NorMuon on matrix parameters, Lion on the rest, with fp32 updates.

The Newton-Schulz iteration, the Muon update and the optimizer structure are adapted from
Muon (https://github.com/KellerJordan/Muon). The NorMuon update is adapted from NorMuon
(https://github.com/zichongli5/NorMuon). NOTICE holds their license.

NorMuon divides each row of the orthogonalized update by the square root of its running mean
square: Li et al., "NorMuon: Making Muon more efficient and scalable", arXiv:2510.05491 (2025).
Lion follows Chen et al., "Symbolic Discovery of Optimization Algorithms", arXiv:2302.06675.
"""

from collections.abc import Mapping, Sequence

import torch

from cascade.cuda_graph import GraphedCall
from cascade.model.kernels import TRITON
from cascade.model.kernels.optim import NORMUON_EPS, NS_COEFFS, NS_EPS, NS_STEPS

# The fused kernel needs Triton, which CPU-only hosts lack.
if TRITON:
    from cascade.model.kernels.optim import muon as muon_kernel
else:
    muon_kernel = None

MUON_BETAS = (0.95, 0.95)  # momentum, second-moment decay
LION_BETAS = (0.9, 0.99)
# Eager steps before the CUDA graph capture of the update.
UPDATE_GRAPH_WARMUP = 2


@torch.no_grad()
def newton_schulz(g: torch.Tensor) -> torch.Tensor:
    """Approximately orthogonalize the last two dimensions of `g` with a quintic iteration.

    Each of NS_STEPS steps maps each singular value s of g / |g| through a + b s^2 + c s^4 times s. It
    runs in bf16 and returns bf16.
    """
    a, b, c = NS_COEFFS
    x = g.bfloat16()
    tall = g.size(-2) > g.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + NS_EPS)
    for _ in range(NS_STEPS):
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + (poly @ x)
    if tall:
        x = x.mT
    return x


@torch.no_grad()
def normuon_update(
    grad: torch.Tensor,
    momentum: torch.Tensor,
    second_moment: torch.Tensor,
    betas: tuple[float, float] = MUON_BETAS,
) -> torch.Tensor:
    """Return the bf16 NorMuon update of a stack of matrices (..., rows, cols).

    The update applies Nesterov momentum (betas[0]) and orthogonalizes the result. It then
    divides each row by the square root of its running mean square (betas[1]), restores the
    Frobenius norm and scales by sqrt(max(1, rows / cols)). It overwrites `grad`, `momentum`
    and `second_moment`.
    """
    momentum.lerp_(grad, 1 - betas[0])
    update = newton_schulz(grad.lerp_(momentum, betas[0]))
    rows, cols = update.shape[-2:]
    norm = update.norm(dim=(-2, -1), keepdim=True)
    row_mean_square = torch.mean(update * update, dim=-1, keepdim=True)
    second_moment.lerp_(row_mean_square.to(second_moment.dtype), 1 - betas[1])
    update.mul_(1 / second_moment.sqrt().add_(NORMUON_EPS))
    update.mul_(norm / update.norm(dim=(-2, -1), keepdim=True).add_(NORMUON_EPS))
    update *= max(1.0, rows / cols) ** 0.5
    return update


class Muon(torch.optim.Optimizer):
    """NorMuon for matrices, Lion for the other parameters and for the activation scales.

    The optimizer has up to three parameter groups: "muon", "lion" and "scales". `muon` maps
    each Muon parameter to its shape (groups, rows, cols), a reshape of the parameter into the
    matrices Muon orthogonalizes, rows being outputs; the optimizer infers no shape.
    The scales group trains at the Lion rate without weight decay. Every update adds to the
    parameters in fp32.

    The step first clips the global gradient norm to `max_grad_norm`, as `clip_grad_norm_` does,
    by scaling the gradients as it reads them; `p.grad` keeps its values. Muon parameters whose
    matrices share a shape update in one batch. With `cuda_graph`, one CUDA graph replays the
    whole update. On CUDA with Triton, the fused kernels run the Muon update and the clip when the
    gradients keep their addresses: under the graph, or with `fixed_grads`.
    """

    def __init__(
        self,
        muon: Mapping[torch.nn.Parameter, tuple[int, int, int]],
        lion: Sequence[torch.nn.Parameter],
        scales: Sequence[torch.nn.Parameter] = (),
        *,
        muon_lr: float,
        lion_lr: float,
        weight_decay: float,
        max_grad_norm: float | None = None,
        cuda_graph: bool = False,
    ):
        for p, shape in muon.items():
            if len(shape) != 3 or torch.Size(shape).numel() != p.numel():
                raise ValueError(
                    f"Muon shape {tuple(shape)} does not view a {tuple(p.shape)} tensor"
                )
        self.muon_shapes = {p: tuple(shape) for p, shape in muon.items()}
        groups = [
            {"name": "muon", "params": list(muon),
             "lr": muon_lr, "weight_decay": weight_decay, "betas": MUON_BETAS},
            {"name": "lion", "params": list(lion), "lr": lion_lr, "weight_decay": weight_decay,
             "betas": LION_BETAS},
            {"name": "scales", "params": list(scales), "lr": lion_lr, "weight_decay": 0.0,
             "betas": LION_BETAS},
        ]  # fmt: skip
        super().__init__([g for g in groups if g["params"]], {})
        self.max_grad_norm = max_grad_norm
        self.cuda_graph = cuda_graph
        # The training module sets this when every p.grad keeps its address from step to step.
        # The graph then reads p.grad in place.
        self.fixed_grads = False
        self._rates: torch.Tensor | None = None  # (1 - lr * wd, -lr) of each group, on the device
        self._grads: list[torch.Tensor] | None = None  # fixed gradient buffers of the graph
        self._gscale: torch.Tensor | None = None  # clip factor of the current step
        self._reset_graph()

    @classmethod
    def from_config(cls, model: torch.nn.Module, train, cuda_graph: bool = False) -> "Muon":
        """The optimizer of `model.optimizer_groups()` with the rates of the `train` config.

        With `cuda_graph`, one CUDA graph replays the update and the gradients keep their
        addresses (`fixed_grads`).
        """
        groups = model.optimizer_groups()
        opt = cls(
            groups["muon"], groups["lion"], groups["scales"], muon_lr=train.muon_lr,
            lion_lr=train.lion_lr, weight_decay=train.weight_decay,
            max_grad_norm=train.gradient_clip, cuda_graph=cuda_graph,
        )  # fmt: skip
        opt.fixed_grads = cuda_graph
        return opt

    def _reset_graph(self) -> None:
        self._graph = GraphedCall(self._update, UPDATE_GRAPH_WARMUP) if self.cuda_graph else None

    def load_state_dict(self, state_dict) -> None:
        # The loaded state tensors replace the ones a captured graph reads.
        super().load_state_dict(state_dict)
        self._reset_graph()

    @torch.no_grad()
    def step(self, closure=None):
        """Apply one update to every parameter. A missing gradient counts as zero."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        params = [p for group in self.param_groups for p in group["params"]]
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        self._upload_rates()
        if self._graph is None:
            self._update()
        elif self.fixed_grads:
            self._graph()
        else:
            grads = [p.grad for p in params]
            if self._grads is None:
                self._grads = [torch.empty_like(g) for g in grads]
            torch._foreach_copy_(self._grads, grads)
            for p, g in zip(params, self._grads):
                p.grad = g
            self._graph()
            for p, g in zip(params, grads):
                p.grad = g
        return loss

    def _upload_rates(self) -> None:
        """Copy 1 - lr * wd and -lr of each group to the device, where a CUDA graph reads them."""
        flat = [v for g in self.param_groups for v in (1 - g["lr"] * g["weight_decay"], -g["lr"])]
        if self._rates is None:
            device = self.param_groups[0]["params"][0].device
            self._rates = torch.empty(len(flat), device=device)
        host = torch.tensor(flat, dtype=torch.float32)
        if self._rates.is_cuda:
            host = host.pin_memory()
        self._rates.copy_(host, non_blocking=True)

    def _update(self) -> None:
        """Clip the gradients, then update every group."""
        assert self._rates is not None
        self._gscale = self._clip_scale() if self.max_grad_norm else None
        joins: list = []  # side streams of the fused kernel, which overlap the Lion update
        for i, group in enumerate(self.param_groups):
            decay, neg_lr = self._rates[2 * i], self._rates[2 * i + 1]
            if group["name"] == "muon":
                self._muon_group(group, decay, neg_lr, joins)
            else:
                self._lion_group(group, decay, neg_lr)
        for stream in joins:
            torch.cuda.current_stream().wait_stream(stream)

    def _kernels(self) -> bool:
        """Return whether the fused kernels run. Their pointer tables need fixed gradients."""
        return muon_kernel is not None and (self.fixed_grads or self._graph is not None)

    def _clip_scale(self) -> torch.Tensor:
        """Return min(1, max_grad_norm / (|g| + 1e-6)) as a device scalar."""
        assert self.max_grad_norm is not None
        grads = [p.grad for group in self.param_groups for p in group["params"]]
        if self._kernels() and muon_kernel.supported(*grads):
            return muon_kernel.clip_scale(grads, self.max_grad_norm)
        total = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        return (self.max_grad_norm / (total + 1e-6)).clamp(max=1.0)

    def _muon_group(self, group, decay, neg_lr, joins) -> None:
        """NorMuon update. Parameters whose matrices share a shape update as one batch.

        Each step of `normuon_update` acts on each matrix alone, so a batch gives the same update
        as one call per parameter.
        """
        buckets: dict[tuple[int, int], list] = {}
        fused = []
        for p in group["params"]:
            grad = p.grad.reshape(self.muon_shapes[p])
            state = self.state[p]
            if "momentum" not in state:
                state["momentum"] = torch.zeros_like(grad, dtype=p.dtype)
                state["second_moment"] = torch.zeros_like(grad[..., :1], dtype=p.dtype)
            item = (p, grad, state["momentum"], state["second_moment"])
            if self._kernels() and muon_kernel.supported(p, grad):
                fused.append(item)
            else:
                buckets.setdefault(tuple(grad.shape[-2:]), []).append(item)
        if fused:
            assert muon_kernel is not None
            muon_kernel.fused_muon(
                fused, group["betas"], decay, neg_lr, joins=joins, gscale=self._gscale
            )
        params, updates = [], []
        for items in buckets.values():
            ps, grads, moms, seconds = zip(*items)
            sizes = [g.shape[0] for g in grads]
            mom, second = torch.cat(moms), torch.cat(seconds)
            grad = torch.cat(grads)
            if self._gscale is not None:
                grad.mul_(self._gscale)
            update = normuon_update(grad, mom, second, group["betas"])
            torch._foreach_copy_(list(moms), list(mom.split(sizes)))
            torch._foreach_copy_(list(seconds), list(second.split(sizes)))
            # fp32: -lr times the bf16 update, rounded once.
            update = update.float().mul_(neg_lr)
            for p, u in zip(ps, update.split(sizes)):
                params.append(p)
                updates.append(u.reshape(p.shape))
        if params:
            torch._foreach_mul_(params, decay)
            torch._foreach_add_(params, updates)

    def _lion_group(self, group, decay, neg_lr) -> None:
        """Lion update, with the gradient g scaled by the clip factor:

        p = p * (1 - lr * wd) - lr * sign(beta1 * m + (1 - beta1) * g)
        m = beta2 * m + (1 - beta2) * g
        """
        beta1, beta2 = group["betas"]
        params, grads, exp_avgs = [], [], []
        for p in group["params"]:
            state = self.state[p]
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(p)
            params.append(p)
            grads.append(p.grad)
            exp_avgs.append(state["exp_avg"])
        if self._gscale is not None:
            grads = torch._foreach_mul(grads, self._gscale)
        torch._foreach_mul_(params, decay)
        update = torch._foreach_mul(exp_avgs, beta1)
        torch._foreach_add_(update, grads, alpha=1 - beta1)
        torch._foreach_sign_(update)
        torch._foreach_mul_(update, neg_lr)
        torch._foreach_add_(params, update)
        torch._foreach_mul_(exp_avgs, beta2)
        torch._foreach_add_(exp_avgs, grads, alpha=1 - beta2)
