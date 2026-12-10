// Union-find decoder on an arbitrary decoding graph, ported from Helios
// (github.com/NamiLiy/Helios_scalable_QEC, branch circuit_level_noise).
// Helios: Copyright (c) 2023, NamiLiy, BSD 3-Clause License. NOTICE holds the
// license text.
//
// Grow and merge follow software_code/union_find.c. Every odd cluster grows
// at the same time. In one step, an edge grows by one unit for each endpoint
// that sits in an odd cluster; a boundary edge has one endpoint. An edge of
// weight w is fully grown at w; Helios uses w = 2 for every edge. After each
// step, every fully grown edge merges its endpoints. A cluster that touches a
// fully grown boundary edge is even. The root of a cluster is its lowest node
// index, as in Helios. The decoder skips runs of steps in which no edge
// becomes fully grown, so large integer weights stay fast; the clusters are
// the same as with one unit per step.
//
// Peeling follows the Helios RTL (design/pe/processing_unit_single_FPGA_v2.v).
// The RTL builds a spanning tree of each cluster during merge: every node
// takes the lowest root that a neighbour across a fully grown edge offered in
// the previous cycle, and the parent is that neighbour. Among equal offers the
// highest slot wins; here a slot is the position of the edge in the node's
// list of incident edges. A node changes parent only when its root
// decreases, so the tree keeps its shape across merge phases. Peeling routes
// the parity of an odd cluster from the root down the tree to the first node
// that has a fully grown boundary edge, again by highest slot among children
// that touch the boundary. Then each tree edge carries the parity of the
// subtree below it, and the absorbing node flips its boundary edge.
//
// uf.py loads this file through ctypes.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

struct Graph {
    int n_nodes = 0, n_edges = 0;
    std::vector<int32_t> a, b;      // b = -1 for a boundary edge
    std::vector<int32_t> w;         // integer weight >= 1
    std::vector<uint64_t> obs;      // observable mask of each edge
    std::vector<int32_t> adj_ptr, adj_edge;  // incident edges of each node (CSR)
};

struct Decoder {
    Graph g;
    // Per-shot state. reset() restores only the entries that a shot touched.
    std::vector<int32_t> parent, growth, rate;
    std::vector<uint8_t> parity, boundary, in_odd_list;
    std::vector<std::vector<int32_t>> members;
    std::vector<int32_t> touched_nodes, touched_edges, active_edges, full_edges, odd_roots;
    std::vector<uint8_t> edge_touched, node_touched;
    // Spanning tree of the RTL: flooded root and parent edge (-1: none) of each node.
    std::vector<int32_t> froot, froot_old, parent_edge;
    // Peeling scratch, indexed like touched_nodes.
    std::vector<int32_t> depth, order;
    std::vector<uint8_t> par, touch, absorb;

    explicit Decoder(Graph gr) : g(std::move(gr)) {
        int n = g.n_nodes, m = g.n_edges;
        parent.resize(n);
        for (int i = 0; i < n; i++) parent[i] = i;
        parity.assign(n, 0);
        boundary.assign(n, 0);
        in_odd_list.assign(n, 0);
        node_touched.assign(n, 0);
        members.resize(n);
        for (int i = 0; i < n; i++) members[i] = {i};
        growth.assign(m, 0);
        rate.assign(m, 0);
        edge_touched.assign(m, 0);
        froot.resize(n);
        for (int i = 0; i < n; i++) froot[i] = i;
        froot_old = froot;
        parent_edge.assign(n, -1);
        depth.assign(n, -1);
        par.assign(n, 0);
        touch.assign(n, 0);
        absorb.assign(n, 0);
    }

    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void touch_node(int v) {
        if (!node_touched[v]) {
            node_touched[v] = 1;
            touched_nodes.push_back(v);
        }
    }

    void reset() {
        for (int v : touched_nodes) {
            parent[v] = v;
            parity[v] = boundary[v] = in_odd_list[v] = node_touched[v] = 0;
            members[v].assign(1, v);
            froot[v] = froot_old[v] = v;
            parent_edge[v] = depth[v] = -1;
            par[v] = touch[v] = absorb[v] = 0;
        }
        for (int e : touched_edges) growth[e] = rate[e] = edge_touched[e] = 0;
        touched_nodes.clear();
        touched_edges.clear();
    }

    void merge(int x, int y) {
        int rx = find(x), ry = find(y);
        if (rx == ry) return;
        if (ry < rx) std::swap(rx, ry);  // the lower root wins
        touch_node(rx);
        touch_node(ry);
        if (boundary[rx] || boundary[ry]) {
            boundary[rx] = 1;
            parity[rx] = 0;
        } else {
            parity[rx] ^= parity[ry];
        }
        parent[ry] = rx;
        auto &big = members[rx], &small = members[ry];
        big.insert(big.end(), small.begin(), small.end());
        small.clear();
    }

    void set_boundary(int x) {
        int r = find(x);
        touch_node(r);
        boundary[r] = 1;
        parity[r] = 0;
    }

    bool odd(int r) const { return parity[r] && !boundary[r]; }

    bool full(int e) const { return growth[e] == g.w[e]; }

    // One merge phase of the RTL: synchronous min-root flooding over fully
    // grown internal edges until nothing changes.
    void flood() {
        for (bool changed = true; changed;) {
            changed = false;
            for (int v : touched_nodes) froot_old[v] = froot[v];
            for (int v : touched_nodes) {
                int best = froot_old[v], best_e = -1;
                for (int k = g.adj_ptr[v]; k < g.adj_ptr[v + 1]; k++) {
                    int e = g.adj_edge[k];
                    if (g.b[e] < 0 || !full(e)) continue;
                    int u = g.a[e] == v ? g.b[e] : g.a[e];
                    if (froot_old[u] < best || (best_e >= 0 && froot_old[u] == best)) {
                        best = froot_old[u];
                        best_e = e;
                    }
                }
                if (best_e >= 0) {
                    froot[v] = best;
                    parent_edge[v] = best_e;
                    changed = true;
                }
            }
        }
    }

    // Grows and merges clusters until no cluster is odd.
    void grow_and_merge(const uint8_t *syndrome) {
        for (int v = 0; v < g.n_nodes; v++)
            if (syndrome[v]) {
                touch_node(v);
                parity[v] = 1;
            }
        for (;;) {
            odd_roots.clear();
            for (int v : touched_nodes) {
                int r = find(v);
                if (odd(r) && !in_odd_list[r]) {
                    in_odd_list[r] = 1;
                    odd_roots.push_back(r);
                }
            }
            for (int r : odd_roots) in_odd_list[r] = 0;
            if (odd_roots.empty()) return;
            // Growth rate of each edge next to an odd cluster.
            active_edges.clear();
            for (int r : odd_roots)
                for (int v : members[r])
                    for (int k = g.adj_ptr[v]; k < g.adj_ptr[v + 1]; k++) {
                        int e = g.adj_edge[k];
                        if (growth[e] >= g.w[e]) continue;
                        if (!rate[e]) active_edges.push_back(e);
                        rate[e]++;
                    }
            // Number of unit steps until the first edge is fully grown.
            int32_t steps = INT32_MAX;
            for (int e : active_edges) steps = std::min(steps, (g.w[e] - growth[e] + rate[e] - 1) / rate[e]);
            full_edges.clear();
            for (int e : active_edges) {
                if (!edge_touched[e]) {
                    edge_touched[e] = 1;
                    touched_edges.push_back(e);
                }
                growth[e] = std::min<int64_t>(g.w[e], growth[e] + (int64_t)rate[e] * steps);
                rate[e] = 0;
                if (growth[e] == g.w[e]) full_edges.push_back(e);
            }
            for (int e : full_edges) {
                if (g.b[e] < 0) set_boundary(g.a[e]);
                else {
                    touch_node(g.b[e]);
                    merge(g.a[e], g.b[e]);
                }
            }
            if (!full_edges.empty()) flood();
        }
    }

    uint64_t peel(const uint8_t *syndrome);  // defined below
};

}  // namespace

// Returns the observable flips of the Helios correction.
uint64_t Decoder::peel(const uint8_t *syndrome) {
    auto parent_of = [&](int v) {
        int e = parent_edge[v];
        return g.a[e] == v ? g.b[e] : g.a[e];
    };
    auto has_boundary = [&](int v) {
        for (int k = g.adj_ptr[v]; k < g.adj_ptr[v + 1]; k++)
            if (g.b[g.adj_edge[k]] < 0 && full(g.adj_edge[k])) return true;
        return false;
    };
    // Depth of each node in its tree; children come before parents in `order`.
    for (int v : touched_nodes) {
        int u = v, n = 0;
        while (depth[u] < 0 && parent_edge[u] >= 0) u = parent_of(u), n++;
        int du = depth[u] < 0 ? 0 : depth[u];
        depth[u] = du;
        for (u = v; depth[u] < 0; u = parent_of(u)) depth[u] = du + n--;
    }
    order = touched_nodes;
    std::sort(order.begin(), order.end(), [&](int x, int y) { return depth[x] > depth[y]; });
    // Subtree parity and boundary contact.
    for (int v : order) {
        par[v] ^= syndrome[v];
        touch[v] |= has_boundary(v);
        if (parent_edge[v] >= 0) {
            int u = parent_of(v);
            par[u] ^= par[v];
            touch[u] |= touch[v];
        }
    }
    // Route the parity of each odd cluster from its root to a boundary edge.
    for (int r : touched_nodes) {
        if (parent_edge[r] >= 0 || !par[r]) continue;
        int v = r;
        while (!has_boundary(v)) {
            int next = -1;
            for (int k = g.adj_ptr[v]; k < g.adj_ptr[v + 1]; k++) {
                int e = g.adj_edge[k];
                if (g.b[e] < 0) continue;
                int c = g.a[e] == v ? g.b[e] : g.a[e];
                if (parent_edge[c] == e && touch[c]) next = c;  // the highest slot wins
            }
            v = next;
        }
        absorb[v] = 1;
    }
    // Each tree edge carries the residual parity of the subtree below it.
    uint64_t flip = 0;
    for (int v : order) par[v] = 0;
    for (int v : order) {
        par[v] ^= syndrome[v] ^ absorb[v];
        if (parent_edge[v] >= 0 && par[v]) {
            flip ^= g.obs[parent_edge[v]];
            par[parent_of(v)] ^= 1;
        }
        if (absorb[v]) {
            int be = -1;
            for (int k = g.adj_ptr[v]; k < g.adj_ptr[v + 1]; k++)
                if (g.b[g.adj_edge[k]] < 0 && full(g.adj_edge[k])) be = g.adj_edge[k];
            flip ^= g.obs[be];
        }
    }
    return flip;
}

extern "C" {

void *uf_create(int n_nodes, int n_edges, const int32_t *a, const int32_t *b, const int32_t *w,
                const uint64_t *obs) {
    Graph g;
    g.n_nodes = n_nodes;
    g.n_edges = n_edges;
    g.a.assign(a, a + n_edges);
    g.b.assign(b, b + n_edges);
    g.w.assign(w, w + n_edges);
    g.obs.assign(obs, obs + n_edges);
    std::vector<int32_t> deg(n_nodes + 1, 0);
    for (int e = 0; e < n_edges; e++) {
        deg[a[e] + 1]++;
        if (b[e] >= 0) deg[b[e] + 1]++;
    }
    g.adj_ptr.assign(n_nodes + 1, 0);
    for (int v = 0; v < n_nodes; v++) g.adj_ptr[v + 1] = g.adj_ptr[v] + deg[v + 1];
    g.adj_edge.resize(g.adj_ptr[n_nodes]);
    std::vector<int32_t> fill(g.adj_ptr.begin(), g.adj_ptr.end() - 1);
    for (int e = 0; e < n_edges; e++) {
        g.adj_edge[fill[a[e]]++] = e;
        if (b[e] >= 0) g.adj_edge[fill[b[e]]++] = e;
    }
    return new Decoder(std::move(g));
}

void uf_free(void *h) { delete static_cast<Decoder *>(h); }

// Decodes n_shots bit-packed shots (stim layout, little-endian bits).
// Writes one bit-packed observable prediction row per shot.
void uf_decode_batch(void *h, int n_shots, const uint8_t *dets, int det_bytes, uint8_t *pred,
                     int obs_bytes) {
    auto &d = *static_cast<Decoder *>(h);
    std::vector<uint8_t> syn(d.g.n_nodes);
    for (int s = 0; s < n_shots; s++) {
        const uint8_t *row = dets + (size_t)s * det_bytes;
        bool any = false;
        for (int v = 0; v < d.g.n_nodes; v++) {
            syn[v] = (row[v >> 3] >> (v & 7)) & 1;
            any |= syn[v];
        }
        uint64_t flip = 0;
        if (any) {
            d.grow_and_merge(syn.data());
            flip = d.peel(syn.data());
            d.reset();
        }
        uint8_t *out = pred + (size_t)s * obs_bytes;
        for (int k = 0; k < obs_bytes; k++) out[k] = (flip >> (8 * k)) & 0xff;
    }
}

}  // extern "C"
