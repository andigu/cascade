"""Decoder tables from a stim DEM, and the Relay-BP parameters.

Pure numpy, no GPU: the GPU decoder and the relay_bp reference share them.
"""

import numpy as np
import stim

from cascade.extras import require

detector_error_model_to_check_matrices = require(
    "beliefmatching", "baselines"
).detector_error_model_to_check_matrices

# The Relay-5 parameters of arXiv 2510.21600.
RELAY5 = {
    "gamma0": 0.125,
    "t0": 80,
    "tr": 60,
    "legs": 600,
    "stop_nconv": 5,
    "gamma_lo": -0.24,
    "gamma_hi": 0.66,
}


def gamma_table(legs: int, nv: int, lo: float, hi: float, seed: int = 0) -> np.ndarray:
    """Return the memory strengths of legs 1..legs as rows 1..legs; row 0 is unused."""
    return np.random.default_rng(seed).uniform(lo, hi, (legs + 1, nv))


def torus_coords(dem: stim.DetectorErrorModel) -> tuple[np.ndarray, int, int]:
    """Return (round, type, i, j) of every detector of a BB DEM, and the torus size (l, m).

    The DEM's detectors carry (x, y, t, c) coordinates (cascade.simulate): check node (i, j) of
    block c (0 = X, 1 = Z) sits at x = j, y = c l + i, in round t.
    """
    coords = dem.get_detector_coordinates()
    xytc = np.array([coords[d] for d in range(dem.num_detectors)], dtype=np.int64)
    assert xytc.shape[1] == 4, "detectors need (x, y, t, c) coordinates"
    x, y, t, c = xytc.T
    l, m = (int(y.max()) + 1) // 2, int(x.max()) + 1
    assert np.array_equal(y // l, c), "y must be c l + i"
    return np.stack([t, c, y % l, x], axis=1), l, m


def dem_arrays(dem: stim.DetectorErrorModel) -> tuple:
    """Return the check matrix H (CSC), the LLR prior of each variable, and the full-DEM arrays.

    The full-DEM arrays are the kernels' f_col_ptr and f_col_row (the checks of each variable),
    prob (the error probability of each variable) and obs (its mask of the first 32 observables).
    """
    cm = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
    H = cm.check_matrix.tocsc()
    H.sum_duplicates()
    A = cm.observables_matrix.tocoo()
    low = A.row < 32
    obs = np.zeros(H.shape[1], dtype=np.uint32)
    np.bitwise_or.at(obs, A.col[low], np.left_shift(np.uint32(1), A.row[low].astype(np.uint32)))
    p = np.asarray(cm.priors, dtype=np.float64)
    full = {
        "f_col_ptr": H.indptr.astype(np.int32),
        "f_col_row": H.indices.astype(np.int32),
        "prob": p.astype(np.float32),
        "obs": obs,
    }
    return H, np.log((1 - p) / p), full


def addtab(l: int, m: int) -> np.ndarray:
    """Return the (G, G) uint8 table of translation sums g + dg on the l x m torus, G = l m."""
    i, j = np.divmod(np.arange(l * m), m)
    return (((i[:, None] + i) % l) * m + (j[:, None] + j) % m).astype(np.uint8)


def blocks(props: dict, smem: int, threads: int) -> int:
    """Return the number of thread blocks that fill the GPU of `props` at `smem` bytes each."""
    per_sm = min(props["sharedMemPerMultiprocessor"] // (smem + 1024), 2048 // threads)
    return props["multiProcessorCount"] * max(per_sm, 1)


def translation_orbits(sub, dcoord, l: int, m: int):
    """Relabel a window by the translations of the l x m torus, which map the DEM to itself.

    sub is the window's check matrix (checks x variables) and dcoord the (round,
    type, i, j) of each check, with i in [0, l) and j in [0, m) (`torus_coords`). A check or
    variable of orbit o translated by g gets the index o * G + g, with G = l * m and
    g = i * m + j. Returns
    (check order, variable order, check table, variable table): the orders list the
    window's old indices by new index. Row k of a check orbit's table holds
    (variable orbit << 8) | dg for its k-th edge: check (o, g) meets variable
    (vo, g + dg). A variable orbit's table holds (check orbit << 16) | (dg << 8) | k:
    variable (vo, g) is edge k of check (oc, g + dg).
    """
    G = l * m
    sub = sub.tocsc()
    nc, nv = sub.shape
    dkey = [tuple(int(v) for v in dcoord[i][:2]) for i in range(nc)]
    dorb_ids = {k: n for n, k in enumerate(sorted(set(dkey)))}
    dorb = np.array([dorb_ids[k] for k in dkey])
    dx = np.array([int(dcoord[i][2]) for i in range(nc)])
    dy = np.array([int(dcoord[i][3]) for i in range(nc)])
    noc = len(dorb_ids)
    new_check = dorb * G + dx * m + dy
    assert np.array_equal(np.sort(new_check), np.arange(noc * G)), "check orbits are not complete"
    # Canonical form of each variable: its detectors translated so that one of the
    # detectors of lowest orbit sits at (0, 0), lexicographically smallest.
    key_of, var_orbit, var_shift = {}, np.zeros(nv, dtype=np.int64), np.zeros(nv, dtype=np.int64)
    seen = {}
    for j in range(nv):
        rows = sub.indices[sub.indptr[j] : sub.indptr[j + 1]]
        o, x, y = dorb[rows], dx[rows], dy[rows]
        best = None
        for c in np.flatnonzero(o == o.min()):
            key = tuple(sorted(zip(o, (x - x[c]) % l, (y - y[c]) % m)))
            if best is None or key < best[0]:
                best = (key, x[c] * m + y[c])
        # A window truncates columns at its last round, so distinct variables can
        # share a pattern; the n-th variable with a given (pattern, shift) goes to
        # the n-th orbit of that pattern.
        n = seen.get((best[0], best[1]), 0)
        seen[(best[0], best[1])] = n + 1
        var_orbit[j] = key_of.setdefault((best[0], n), len(key_of))
        var_shift[j] = best[1]
    nvo = len(key_of)
    new_var = var_orbit * G + var_shift
    assert np.array_equal(np.sort(new_var), np.arange(nvo * G)), "variable orbits are not complete"
    check_order = np.argsort(new_check)
    var_order = np.argsort(new_var)
    S = sub[check_order][:, var_order].tocsr()
    S.sort_indices()
    add = lambda g, d: ((g // m + d // m) % l) * m + (g % m + d % m) % m
    ctab = []
    for oc in range(noc):
        vars_ = S.indices[S.indptr[oc * G] : S.indptr[oc * G + 1]]
        ctab.append([(v // G) << 8 | (v % G) for v in vars_])
    # Every check of an orbit must list its variables in the same order.
    for i in range(noc * G):
        oc, g = divmod(i, G)
        got = S.indices[S.indptr[i] : S.indptr[i + 1]]
        want = np.array([(e >> 8) * G + add(g, e & 255) for e in ctab[oc]])
        assert np.array_equal(np.sort(got), np.sort(want)), (
            "the window is not translation invariant"
        )
    vtab = []
    Sc = S.tocsc()
    for vo in range(nvo):
        entries = []
        for i in Sc.indices[Sc.indptr[vo * G] : Sc.indptr[vo * G + 1]]:
            oc, gc = divmod(int(i), G)
            k = [n for n, e in enumerate(ctab[oc]) if e >> 8 == vo and add(gc, e & 255) == 0]
            assert len(k) == 1
            entries.append((oc << 16) | (gc << 8) | k[0])
        vtab.append(entries)
    return check_order, var_order, ctab, vtab


def build_window(dem: stim.DetectorErrorModel, H):
    """Relabel the checks and variables of a DEM by torus translations.

    H is the DEM's check matrix. Returns ((det_of, gvar, ctab, vtab), (l, m)): det_of maps the
    relabeled checks to DEM detectors, gvar the relabeled variables to DEM variables (variable
    orbits sorted by degree), and ctab, vtab are the orbit edge tables of translation_orbits.
    """
    H = H.tocsc(copy=True)
    H.sort_indices()
    dcoord, l, m = torus_coords(dem)
    G = l * m
    rel = dcoord.copy()
    rel[:, 0] -= rel[:, 0].min()
    corder, vorder, ctab, vtab = translation_orbits(H, rel, l, m)
    # Variable orbits by degree, so a warp's threads loop alike.
    operm = np.argsort([len(v) for v in vtab], kind="stable")
    onew = np.argsort(operm)
    ctab = [[(int(onew[e >> 8]) << 8) | (e & 255) for e in row] for row in ctab]
    vtab = [vtab[o] for o in operm]
    vorder = np.concatenate([vorder[o * G : (o + 1) * G] for o in operm])
    return (corder, vorder, ctab, vtab), (l, m)
