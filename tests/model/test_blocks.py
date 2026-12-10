import pytest
import torch
from helpers import CODES, stencil_tables

from cascade.model.blocks import Features, conv_muon_shape
from cascade.model.blocks.bottleneck import Bottleneck
from cascade.model.blocks.inverted import Inverted, Step
from cascade.model.blocks.pointwise import Linear, Monarch
from cascade.model.presets import DecoderConfig
from cascade.model.stencil import code_stencils, stencil_conv
from cascade.simulate.codes import SurfaceCode


@pytest.mark.parametrize(
    ("fin", "fout", "nb"),
    [
        pytest.param(96, 192, None, id="expand-default-blocks"),
        pytest.param(32, 16, 4, id="contract"),
    ],
)
def test_monarch_dense_is_block_diagonal_shuffle_block_diagonal(fin, fout, nb):
    """x @ dense equals the first block-diagonal factor, the Monarch shuffle, then the second."""
    torch.manual_seed(0)
    m = Monarch(fin, fout, nb, quant=False).double()
    nb = m.nblocks
    x = torch.randn(5, fin, dtype=torch.float64)
    h = torch.einsum("boi,nbi->nbo", m.w1, x.view(5, nb, -1))  # (n, nb, mid/nb)
    h = h.transpose(1, 2).reshape(5, nb, -1)  # channel c * nb + b -> block c // (mid/nb) ...
    y = torch.einsum("boi,nbi->nbo", m.w2, h).reshape(5, fout)
    torch.testing.assert_close(m(x), y, rtol=0, atol=1e-12)  # fp64, at most 2 products per entry


def test_dense_pointwise_scales_the_rows_of_a_plain_matmul():
    """The dense map with row_scale r gives (x @ W^T) * r, with no bias."""
    torch.manual_seed(0)
    m = Linear(6, 4).double()
    x = torch.randn(5, 6, dtype=torch.float64)
    r = torch.randn(4, dtype=torch.float64)
    expected = torch.einsum("ni,oi->no", x, m.weight) * r
    torch.testing.assert_close(m(x, row_scale=r), expected, rtol=0, atol=1e-12)  # fp64, 6 terms


def test_conv_muon_view_holds_one_group_per_matrix():
    """Muon matrix t * groups + j of a stencil conv weight (types, C, kt, taps, g) holds the
    outputs of group j on target type t by its inputs; a depthwise weight has no Muon view."""
    types, c, kt, taps, g = 2, 6, 2, 3, 2
    w = torch.randn(types, c, kt, taps, g, generator=torch.Generator().manual_seed(0))
    view = w.reshape(conv_muon_shape(w))
    for t in range(types):
        for j in range(c // g):
            assert torch.equal(view[t * (c // g) + j], w[t, j * g : (j + 1) * g].flatten(1))
    assert conv_muon_shape(w[..., :1]) is None


def _config(preset: str, width: int = 16, **fields) -> DecoderConfig:
    return DecoderConfig(preset, width=width, depth=1, **fields)


def _train_stats(block: torch.nn.Module, x: Features, steps: int = 3) -> None:
    """Move every BatchNorm's running statistics away from (0, 1)."""
    block.train()
    with torch.no_grad():
        for _ in range(steps):
            block(x)


def test_bottleneck_conv3d_path_matches_stencil_reference():
    """On the surface grid, the cuDNN Conv3d path (with folded biases) equals stencil_conv."""
    torch.manual_seed(0)
    trunk = code_stencils(SurfaceCode(3)).trunk
    block = Bottleneck(
        _config("cascade", width=8, expansion=2, block="bottleneck"), trunk, residual=True
    )
    h = torch.randn(2, 5, 16, 8)
    tables = stencil_tables(trunk[0])
    ref = stencil_conv(h, block.convs[0], trunk[0], *tables)
    torch.testing.assert_close(block.conv(0, h), ref, rtol=0, atol=1e-5)  # fp32, 72-term sums
    _train_stats(block, Features(torch.randn(2, 5, 16, 16)))
    block.eval()
    block.fold_batchnorm_()
    bias = block.conv_biases[0][torch.from_numpy(trunk[0].target_type)]
    ref = stencil_conv(h, block.convs[0], trunk[0], *tables) + bias
    torch.testing.assert_close(block.conv(0, h), ref, rtol=0, atol=1e-5)


@pytest.mark.parametrize("kind", ["bottleneck", "inverted"])
def test_zero_gamma_block_is_the_norm_of_its_input(kind):
    """x' = BN(x + gamma * f(x)): with gamma = 0 a block normalizes its input."""
    st = code_stencils(CODES["bb72"])
    torch.manual_seed(2)
    if kind == "bottleneck":
        block = Bottleneck(_config("cascade", width=8, block="bottleneck"), st.trunk, residual=True)
        gammas, post = [block.gamma], block.post_norm
    else:
        block = Inverted(_config("rapids", act="silu", integer=False), st.trunk, residual=True)
        gammas, post = [block.steps[-1].gamma], block.steps[-1].post_norm
    x = Features(torch.randn(3, 4, len(st.input_index), 16))
    _train_stats(block, x)
    block.eval()
    with torch.no_grad():
        for g in gammas:
            g.zero_()
    expected = (x.values - post.running_mean) / torch.sqrt(post.running_var + post.eps)
    expected = expected * post.weight + post.bias
    torch.testing.assert_close(block(x).values, expected, rtol=1e-5, atol=1e-5)


def _qat_step(residual: bool) -> tuple[Step, Features]:
    torch.manual_seed(3)
    st = code_stencils(SurfaceCode(3)).trunk[0]
    step = Step(_config("rapids"), st, residual)
    with torch.no_grad():
        for q in (step.dw_quant, step.expand_quant):
            q.log_scale.fill_(-2.5)
        # A fine output grid: about 10 to 55 percent of the output codes saturate at -128 or 127.
        step.out_quant.log_scale.fill_(-4.5)
    s = torch.tensor(0.05)
    codes = torch.randint(-128, 128, (4, 5, 16, 16), dtype=torch.int8)
    return step, Features(codes.float() * s, s, codes)


@pytest.mark.parametrize("residual", [True, False], ids=["residual", "head"])
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_qat_step_output_lies_on_its_int8_grid(residual, training):
    """The output values are the int8 codes times the scale; outputs past the grid saturate."""
    step, x = _qat_step(residual)
    _train_stats(step, x)
    step.train(training)
    y = step(x)
    assert torch.equal(y.values, y.codes.float() * y.scale)
    # The int8 codes do not wrap: they are the rounded, clamped quotient.
    torch.testing.assert_close(y.values / y.scale, y.codes.float(), rtol=0, atol=1e-4)
    assert ((y.codes == 127) | (y.codes == -128)).any()


def test_folded_requant_agrees_with_the_unfolded_residual():
    """The folded evaluation requant equals round(BN(skip + m) / s_out) up to float ties."""
    step, x = _qat_step(True)
    _train_stats(step, x)
    step.eval()
    folded = step(x).codes.float()
    # The unfolded form: the training formula with the running statistics.
    step.post_norm.train(False)
    pn, s_out = step.post_norm, step.out_quant.scale
    captured = {}
    step.contract.register_forward_hook(lambda m, i, o: captured.update(m=o))
    step(x)
    y = x.values + captured["m"]
    unfolded = torch.round(pn(y.reshape(-1, 16)).view_as(y) / s_out).clamp(-128, 127)
    diff = (folded - unfolded).abs()
    assert diff.max() <= 1 and (diff > 0).float().mean() < 1e-3
