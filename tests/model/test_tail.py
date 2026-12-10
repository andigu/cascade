import pytest
import torch

from cascade.model.tail import GRU, Tail


def test_exact_gru_matches_torch_gru():
    torch.manual_seed(0)
    gru = GRU(6, 5, lut=False).double()
    ref = torch.nn.GRU(6, 5, batch_first=True).double()
    with torch.no_grad():
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(ref, f"{name}_l0").copy_(getattr(gru, name))
    x = torch.randn(3, 7, 6, dtype=torch.float64)
    torch.testing.assert_close(gru(x), ref(x)[0], rtol=0, atol=1e-12)


def test_tail_reads_out_the_last_state_with_the_muP_multiplier():
    """logit = (128 / hidden) w . h_T + b, with h_T the GRU state after the last round."""
    torch.manual_seed(4)
    hidden = 32
    tail = Tail(8, hidden, "silu", lut=False, readout_base=128).double()
    x = torch.randn(3, 5, 2, 8, dtype=torch.float64)
    logits, h = tail(x)
    states = tail.gru(tail.act(tail.pre(x.permute(0, 2, 1, 3).reshape(6, 5, 8))))
    torch.testing.assert_close(h, states[:, -1], rtol=1e-12, atol=1e-12)
    w, b = tail.readout.weight[0], tail.readout.bias
    expected = (128 / hidden) * (states[:, -1] @ w) + b
    torch.testing.assert_close(logits, expected.view(3, 2), rtol=1e-12, atol=1e-12)


def test_streamed_state_continues_the_whole_sequence():
    """Two windows with the first window's state as h0 give the logits of one call."""
    torch.manual_seed(5)
    tail = Tail(8, 8, "silu", lut=False, readout_base=128).double()
    x = torch.randn(2, 7, 3, 8, dtype=torch.float64)
    _, h = tail(x[:, :4])
    torch.testing.assert_close(tail(x[:, 4:], h0=h)[0], tail(x)[0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "act, lut, gru_input",
    [("silu", False, 4), ("silu", False, None), ("leaky", True, None)],
    ids=["cascade", "cascade-full", "rapids"],
)
def test_tail_on_sites_equals_the_tail_on_pooled_features(act, lut, gru_input):
    """The tail on site features u with pool weights equals the tail written as pool, then
    Linear: pre = (pool @ u) W^T + b, then the activation and `down` to the GRU input size. The
    tail runs the Linear before the pool instead.

    Both run in fp64 and differ by the rounding of sums in another order, about 1e-15.
    """
    torch.manual_seed(6)
    tail = Tail(8, 5, act, lut=lut, readout_base=128, gru_input=gru_input).double()
    assert (tail.down is None) == (gru_input is None)
    u = torch.randn(3, 4, 7, 8, dtype=torch.float64)
    pool = torch.rand(5, 7, dtype=torch.float64) * (torch.rand(5, 7) < 0.5)
    pooled = torch.einsum("ks,btsc->bktc", pool, u).flatten(0, 1)
    x = tail.act(pooled @ tail.pre.weight.T + tail.pre.bias)
    if gru_input is not None:
        x = x @ tail.down.weight.T
    states = tail.gru(x)[:, -1]
    logits = states @ tail.readout_weight()[0] + tail.readout.bias
    got_logits, got_states = tail(u, pool)
    torch.testing.assert_close(got_states, states, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_logits, logits.view(3, 5), rtol=1e-12, atol=1e-12)
