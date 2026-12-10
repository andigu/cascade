import pytest
import torch
from helpers import CODES, build, moved_norms, random_syndromes

from cascade.model.quant.fold import prepare_for_inference


@pytest.mark.parametrize("block", ["inverted", "bottleneck"])
@pytest.mark.parametrize("name", ["surface_d3", "bb72"])
def test_inference_form_keeps_the_evaluation_logits(name, block):
    """Folding every BatchNorm leaves the eval logits unchanged. A gamma of order 1 gives the
    folded residual branches weight in the logits."""
    x = random_syndromes(CODES[name], 4, seed=6)
    model = moved_norms(build("cascade", name, block=block), x)
    with torch.no_grad():
        before = model(x)
        prepare_for_inference(model)
        after = model(x)
    torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-5)  # fp32 refolding
