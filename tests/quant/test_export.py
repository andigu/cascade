"""BatchNorm recalibration of `cascade.export`."""

from collections import defaultdict

import torch
from helpers import quant_syndromes

from cascade.builders import random_model
from cascade.export import recalibrate
from cascade.model.quant import qat
from cascade.simulate.codes import SurfaceCode


def test_recalibration_sets_the_mean_of_the_batch_statistics(monkeypatch):
    """Each running mean is the mean of its batch means, and each running variance the mean of
    its unbiased batch variances. Only those statistics change, and the model ends in
    evaluation mode."""
    code = SurfaceCode(3)
    x = quant_syndromes(code, 8, seed=3)
    model = random_model(code, 0, width=16)
    learned = {k: v.clone() for k, v in model.named_parameters()}
    seen = defaultdict(list)
    update = qat.update_running_stats

    def record(bn, mean, var, n):
        seen[bn].append((mean.double(), var.double() * n / (n - 1)))
        update(bn, mean, var, n)

    monkeypatch.setattr(qat, "update_running_stats", record)
    recalibrate(model, [x[:4], x[4:], x[2:6]])
    assert len(seen) == sum(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules())
    for bn, stats in seen.items():
        assert len(stats) == 3
        mean = torch.stack([m for m, _ in stats]).mean(0)
        var = torch.stack([v for _, v in stats]).mean(0)
        # fp32 running statistics, updated in three steps: a few fp32 rounding errors.
        torch.testing.assert_close(bn.running_mean.double(), mean, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(bn.running_var.double(), var, rtol=1e-6, atol=1e-6)
    assert all(torch.equal(v, learned[k]) for k, v in model.named_parameters())
    assert not model.training
