"""fold: the bf16 inference form of a trained decoder with dense maps."""

import torch
from torch import nn


@torch.no_grad()
def prepare_for_inference(decoder: nn.Module) -> None:
    """Convert a trained decoder in place into its inference form.

    The function switches to eval mode and moves the decoder to the CPU. There it folds every
    BatchNorm of the blocks into a neighboring linear layer (`fold_batchnorm_` of the block
    type), and the post-add BatchNorm into a per-channel affine. It then moves the decoder back. Folding on the CPU gives the same
    weights on every device. The folded decoder runs under bf16 autocast.
    """
    c = decoder.config
    if c.monarch:
        raise TypeError("prepare_for_inference folds blocks with dense 1x1 maps only")
    device = decoder.embedding.weight.device
    decoder.eval()
    decoder.cpu()
    for block in [*decoder.trunk, decoder.head]:
        block.fold_batchnorm_()
    decoder.to(device)
