"""The NumPy reference of the integer datapath: the one oracle of the integer model and the RTL.

The model reads only the exported constants (`IntegerConstants.to_arrays`, docs/integer_spec.md),
so it checks the export and the integer model at once. It shares no code with
`integer.py` and uses only NumPy. `np_decoder(params, codes)` takes the syndrome codes on the
trunk sites, in model order, and returns the trace of every stage and the logits. The trace
keys are `block{i}_depthwise`, `_expand`, `_main` (the contract accumulator), `block{i}` (the
output codes; BB `block{i}_to_data` and `block{i}_to_check`), the same for `head`, `pooled`, and
the fp32 tail values `x0`, `m` and `h`, each (B, T, K, n).
"""

import numpy as np


def np_requant(v, rq, shift):
    v = v.astype(np.int64) * np.asarray(rq, dtype=np.int64)
    return np.clip((v + (1 << (shift - 1))) >> shift, -128, 127)


def np_monarch(x, w1, w2, bias):
    nb = w1.shape[0]
    blocks = x.reshape(*x.shape[:-1], nb, -1)
    h1 = np.stack([blocks[..., i, :] @ w1[i].T for i in range(nb)], axis=-2)
    flat = np.swapaxes(h1, -1, -2).reshape(*x.shape[:-1], -1)
    blocks2 = flat.reshape(*x.shape[:-1], nb, -1)
    h2 = np.stack([blocks2[..., i, :] @ w2[i].T for i in range(nb)], axis=-2)
    return h2.reshape(*x.shape[:-1], -1) + bias


def np_post(p, b, x, acc):
    """Residual stage of residual step b, per channel.

    p = ((x * M_skip) << j_skip) + ((acc * M_main) << j_main) + C; code = clamp(p >> k, -128, 127).
    """
    r = {
        k: p[f"residual_{k}"][b].astype(np.int64)
        for k in ("skip_mult", "skip_shift", "mult", "main_shift", "offset", "shift")
    }
    v = (x * r["skip_mult"]) << r["skip_shift"]
    v = v + ((acc * r["mult"]) << r["main_shift"]) + r["offset"]
    return np.clip(v >> r["shift"], -128, 127)


def np_step(p, i, acc_dw, skip, res_index, rq_index, trace, name):
    """Run the requants and Monarch maps of step i on its depthwise sums acc_dw.

    skip is the residual input of a residual step (residual row res_index), or None for a step
    that ends in the contract requant (row rq_index of contract_rq).
    """
    dw_shift, wide = (int(v) for v in p["shifts"])
    z = np_requant(acc_dw, p["depthwise_rq"][i], dw_shift)
    w = lambda k: p[k][i].astype(np.int64)
    e = np_monarch(z, w("expand_w1"), w("expand_w2"), w("expand_bias"))
    # The leaky activation: the requant without a clamp, a negative code >> 3, then the clamp.
    r = (e * p["expand_rq"][i].astype(np.int64) + (1 << (wide - 1))) >> wide
    r = np.where(r < 0, r >> int(p["negative_slope_shift"][0]), r)
    e = np.clip(r, -128, 127)
    m = np_monarch(e, w("contract_w1"), w("contract_w2"), 0)
    if skip is None:
        out = np_requant(m, p["contract_rq"][rq_index], wide)
    else:
        out = np_post(p, res_index, skip, m)
    trace[f"{name}_depthwise"], trace[f"{name}_expand"] = z, e
    trace[f"{name}_main"], trace[name] = m, out
    return out


def np_ftz(x):
    x = np.asarray(x, dtype=np.float32)
    return np.where(np.abs(x) < np.float32(2.0**-126), np.copysign(np.float32(0), x), x).astype(
        np.float32
    )


def np_dot(w, v, b):
    """Products, balanced pairwise tree, then the bias; fp32 with FTZ after every op.

    A level of odd length passes its last term on unchanged.
    """
    p = np_ftz(v[..., None, :] * w)
    while p.shape[-1] > 1:
        last = p[..., p.shape[-1] - 1 :] if p.shape[-1] % 2 else p[..., :0]
        p = np.concatenate([np_ftz(p[..., 0:-1:2] + p[..., 1::2]), last], -1)
    return np_ftz(p[..., 0] + b)


def np_chain_dot(w, v, b):
    """BB chain: the bias, then each product in column order; fp32 with FTZ after every op."""
    p = np_ftz(v[..., None, :] * w)
    s = np.broadcast_to(np.asarray(b, dtype=np.float32), p.shape[:-1])
    for i in range(p.shape[-1]):
        s = np_ftz(s + p[..., i])
    return s


def np_leaky(x, shift):
    """fp32 leaky activation on the float bits.

    A negative value keeps its sign and loses `shift` from its exponent field; a field of at
    most `shift` flushes to -0. Zeros and positive values pass unchanged.
    """
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    field = (bits >> 23) & 0xFF
    sign = bits & np.uint32(0x80000000)
    lowered = np.where(field <= shift, sign, bits - np.uint32(shift << 23))
    negative = (sign != 0) & ((bits & np.uint32(0x7FFFFFFF)) != 0)
    return np.where(negative, lowered, bits).astype(np.uint32).view(np.float32)


def np_lut(x, fn, step):
    table = fn((np.arange(1024, dtype=np.float64) - 512) / step).astype(np.float32)
    return table[np.clip(np.rint(x * np.float32(step)), -512, 511).astype(np.int64) + 512]


def np_tail(params, sums, trace=None):
    """FPGA fp32 tail from integer pool sums (N, T, C), one chain per row. Returns logits (N, T).

    BB: x0 = fp32(sum), the dequant scale folds into the pre-GRU weight, and every dot product is
    a chain (np_chain_dot). Surface and color: x0 = sum * scale and pairwise trees (np_dot).
    With `trace`, it records x0, m (the pre-GRU output after the activation) and h, each
    (N, T, n).
    """
    sig = lambda x: np_lut(x, lambda u: 1 / (1 + np.exp(-u)), 64)
    tanh = lambda x: np_lut(x, np.tanh, 128)
    scale = params["dequant_scale"].astype(np.float32)[0]
    if str(params["decoder"]) == "bb":
        dot = np_chain_dot
        x0 = sums.astype(np.float32)
        w_p = np_ftz(params["pre_gru_weight"] * scale)
    else:
        dot = np_dot
        x0 = np_ftz(sums.astype(np.float32) * scale)
        w_p = params["pre_gru_weight"]
    m = np_leaky(dot(w_p, x0, params["pre_gru_bias"]), int(params["negative_slope_shift"][0]))
    states = []
    a = np.split(dot(params["gru_weight_ih"], m, params["gru_bias_ih"]), 3, axis=-1)
    h = np.zeros((sums.shape[0], params["gru_weight_hh"].shape[1]), dtype=np.float32)
    logits = []
    for t in range(sums.shape[1]):
        c = np.split(dot(params["gru_weight_hh"], h, params["gru_bias_hh"]), 3, axis=-1)
        r = sig(np_ftz(a[0][:, t] + c[0]))
        z = sig(np_ftz(a[1][:, t] + c[1]))
        n = tanh(np_ftz(a[2][:, t] + np_ftz(r * c[2])))
        h = np_ftz(n + np_ftz(z * np_ftz(h - n)))
        states.append(h)
        logits.append(dot(params["readout_weight"][None], h, params["readout_bias"])[..., 0])
    if trace is not None:
        trace["x0"], trace["m"], trace["h"] = x0, m, np.stack(states, axis=1)
    return np.stack(logits, axis=1)


def np_pool_tail(p, pooled, trace):
    """Run the tail of each logical on the pool sums (B, T, K, C). Return logits (B, T, K)."""
    trace["pooled"] = pooled
    b, t, k, c = pooled.shape
    tail = {}
    logits = np_tail(p, pooled.transpose(0, 2, 1, 3).reshape(b * k, t, c), tail)
    for key, v in tail.items():
        trace[key] = v.reshape(b, k, t, -1).transpose(0, 2, 1, 3)
    return logits.reshape(b, k, t).transpose(0, 2, 1)


# ── BB ──────────────────────────────────────────────────────────────────────


def np_bb_decoder(p, h):
    """BB integer datapath from embedded site codes h (B, T, S, C). Returns the trace and logits.

    Each half-step is a table depthwise sum with two time taps. Target site s has type
    s // (S / 2). The check-to-data step reads frames t + 1 and t, the data-to-check step
    frames t and t - 1.
    """
    trace = {}
    dw = p["depthwise_weight"].astype(np.int64)
    depth = (len(p["depthwise_weight"]) - 1) // 2
    c2d, d2c = p["c2d_neighbors"], p["d2c_neighbors"]
    types = np.repeat([0, 1], len(c2d) // 2)
    for b in range(depth):
        i = 2 * b
        acc = np_table_depthwise(h, dw[i], c2d, types, 2, 0)
        u = np_step(p, i, acc, None, b, b, trace, f"block{b}_to_data")
        acc = np_table_depthwise(u, dw[i + 1], d2c, types, 2, 1)
        h = np_step(p, i + 1, acc, h, b, b, trace, f"block{b}_to_check")
    acc = np_table_depthwise(h, dw[2 * depth], c2d, types, 2, 0)
    u = np_step(p, 2 * depth, acc, None, 0, depth, trace, "head")
    return trace, np_pool_tail(p, u[:, :, p["pool_support"]].sum(3), trace)


# ── Surface ─────────────────────────────────────────────────────────────────


def np_grid_depthwise(x, w, x_parity):
    """Grid depthwise sum. x: (B, T, H, W, C). w: (C, 2, k, 9), newest first.

    Time tap k reads round t + 1 - k; spatial tap 3 * (dy + 1) + (dx + 1) reads row y + dy,
    column x + dx. Type 0 holds the sites with (y + x) % 2 == x_parity.
    """
    t, h, wd = x.shape[1:4]
    parity = np.add.outer(np.arange(h), np.arange(wd)) % 2
    acc = np.zeros(x.shape, dtype=np.int64)
    for k in range(3):
        dt = 1 - k
        dst = slice(max(-dt, 0), t - max(dt, 0))
        src = slice(max(dt, 0), t - max(-dt, 0))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                j = 3 * (dy + 1) + dx + 1
                tap = np.where(parity[..., None] == x_parity, w[:, 0, k, j], w[:, 1, k, j])
                for yy in range(h):
                    for xx in range(wd):
                        sy, sx = yy + dy, xx + dx
                        if 0 <= sy < h and 0 <= sx < wd:
                            acc[:, dst, yy, xx] += x[:, src, sy, sx] * tap[yy, xx]
    return acc


def np_column_depthwise(h, w, col):
    """Depthwise sum of the head on the logical column. h: (B, T, H, W, C). Returns (B, T-1, d, C).

    w: (C, parity, k, 2 * ky + kx), newest first. Data qubit r has parity (r + col) % 2. Time
    tap k reads round t + 1 - k; spatial tap 2 * ky + kx reads row r + ky, column col + kx.
    """
    t_len, d = h.shape[1] - 1, h.shape[2] - 1
    acc = np.zeros((h.shape[0], t_len, d, w.shape[0]), dtype=np.int64)
    for r in range(d):
        site = (r + col) % 2
        for k in range(2):
            for ky in range(2):
                for kx in range(2):
                    src = h[:, 1 - k : 1 - k + t_len, r + ky, col + kx]
                    acc[:, :, r] += src * w[:, site, k, 2 * ky + kx]
    return acc


def np_surface_decoder(p, h):
    """Surface integer datapath from embedded site codes h (B, T, (d+1)^2, C)."""
    parity = int(p["site_x_parity"][0])
    g = int(p["code"][0]) + 1
    trace = {}
    h = h.reshape(*h.shape[:2], g, g, h.shape[-1])
    depth = len(p["depthwise_weight"])
    for i in range(depth):
        acc = np_grid_depthwise(h, p["depthwise_weight"][i].astype(np.int64), parity)
        flat = lambda a: a.reshape(*a.shape[:2], -1, a.shape[-1])
        out = np_step(p, i, flat(acc), flat(h), i, None, trace, f"block{i}")
        h = out.reshape(h.shape)
    # The head is step `depth` of the stacked arrays and row 0 of contract_rq.
    w = p["head_depthwise_weight"].astype(np.int64)
    acc = np_column_depthwise(h, w, int(p["logical_column"][0]))
    u = np_step(p, depth, acc, None, None, 0, trace, "head")
    return trace, np_pool_tail(p, u[:, :, p["pool_support"]].sum(3), trace)


# ── Color ───────────────────────────────────────────────────────────────────


def np_table_depthwise(x, w, nbr, types, kt, pad):
    """Depthwise sum over a neighbor table. x: (B, T, S_in, C). w: (C, type, kt, k), newest first.

    Output site s has type types[s]. Its tap j reads input site nbr[s, j]; -1 reads zero. Time
    tap k of output round t reads input round t + kt - 1 - k - pad; a round outside the stream
    reads zero.
    """
    t_out = x.shape[1] + 2 * pad - kt + 1
    # One zero site at the end: index -1 reads it.
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 1), (0, 0)))
    acc = np.zeros((x.shape[0], t_out, len(nbr), x.shape[3]), dtype=np.int64)
    for k in range(kt):
        src = xp[:, kt - 1 - k : kt - 1 - k + t_out]
        for j in range(nbr.shape[1]):
            acc += src[:, :, nbr[:, j]] * w[:, types, k, j].T
    return acc


def np_color_decoder(p, h):
    """Color integer datapath from embedded tile codes h (B, T, N, C)."""
    trace = {}
    nbr = p["trunk_neighbors"]
    depth = len(p["depthwise_weight"])
    for i in range(depth):
        acc = np_table_depthwise(
            h, p["depthwise_weight"][i].astype(np.int64), nbr, np.zeros(len(nbr), int), 3, 1
        )
        h = np_step(p, i, acc, h, i, None, trace, f"block{i}")
    w = p["head_depthwise_weight"].astype(np.int64)
    acc = np_table_depthwise(
        h[:, :, p["head_tiles"]], w, p["head_neighbors"], p["head_target_type"], 2, 0
    )
    u = np_step(p, depth, acc, None, None, 0, trace, "head")
    return trace, np_pool_tail(p, u[:, :, p["pool_support"]].sum(3), trace)


def np_decoder(p, codes):
    """Run the integer datapath of an export on syndrome codes (B, T, ...) of the trunk sites.

    The axes after T flatten to the trunk sites in model order: the (d + 1) x (d + 1) grid of the
    surface code, the checks of the BB code, the tiles of the color code. Returns the trace and
    the logits (B, T-1, K).
    """
    h = p["embedding"].astype(np.int64)[codes.reshape(*codes.shape[:2], -1)]
    kind = str(p["decoder"])
    return {"bb": np_bb_decoder, "color": np_color_decoder}.get(kind, np_surface_decoder)(p, h)
