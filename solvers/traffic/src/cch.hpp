/*
Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// One-to-all shortest paths by elimination (customizable contraction hierarchy).
// The core graph is eliminated once in a minimum-degree order. For every new cost vector the weights of the
// filled graph are recomputed ("customize"), after which exact labels for LANES roots at a time follow from one
// linear sweep over the filled graph, without queues or data-dependent branches.
// Costs are doubles (F64), or 32-bit integers (U32) where a rounded cost is good enough: twice as many per register.
#pragma once
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>

// Minimum-degree elimination order of an undirected graph, postordered so that subtrees are contiguous.
// Returns order[k] = vertex eliminated k-th.
inline std::vector<int> elimination_order(int n, std::vector<std::vector<int>> adj) {
    std::vector<int> deg(n), step(n, -1), seq, rest;
    std::vector<std::vector<int>> bucket;
    std::vector<char> in(n + 1);                         // is a neighbour of the vertex that is eliminated now
    auto put = [&](int v) {
        const int d = (int)adj[v].size();
        deg[v] = d;
        if ((int)bucket.size() <= d) bucket.resize(d + 1);
        bucket[d].push_back(v);
    };
    auto take = [&](int v) { step[v] = (int)seq.size(); seq.push_back(v); };
    for (int v = 0; v < n; ++v) put(v);
    seq.reserve(n);
    for (int lo = 0; (int)seq.size() < n;) {
        while (bucket[lo].empty()) ++lo;
        const int v = bucket[lo].back();
        bucket[lo].pop_back();
        if (step[v] >= 0 || deg[v] != lo) continue;
        take(v);
        auto& N = adj[v];
        for (int u : N) in[u] = 1;
        in[v] = 1;
        // The neighbours of v become a clique. Those without other neighbours can follow at once: no new fill.
        rest.clear();
        for (int u : N) {
            bool closed = adj[u].size() <= N.size();
            for (size_t i = 0; closed && i < adj[u].size(); ++i) closed = in[adj[u][i]];
            if (closed) take(u); else rest.push_back(u);
        }
        for (int u : rest) {
            auto& A = adj[u];
            size_t k = 0;
            for (int x : A) { A[k] = x; k += !in[x]; }
            A.resize(k + rest.size());
            for (int x : rest) { A[k] = x; k += x != u; }
            A.resize(k);
            put(u);
            lo = std::min(lo, deg[u]);
        }
        for (int u : N) in[u] = 0;
        in[v] = 0;
        for (size_t i = 0, k = seq.size() - 1 - step[v]; i < k; ++i) {   // what is left of the followers' neighbours
            const int u = seq[step[v] + 1 + i];
            if (i + 1 < k) adj[u].assign(1, seq[step[u] + 1]); else adj[u] = rest;
        }
    }
    // elimination tree parent = earliest eliminated neighbour at elimination time
    std::vector<std::vector<int>> child(n);
    std::vector<int> roots, order, st;
    for (int v : seq) {
        int p = -1;
        for (int u : adj[v]) if (p < 0 || step[u] < step[p]) p = u;
        if (p < 0) roots.push_back(v); else child[p].push_back(v);
    }
    order.reserve(n);
    for (int r : roots) {                      // reverse preorder is a postorder
        size_t at = order.size();
        st.push_back(r);
        while (!st.empty()) {
            int v = st.back();
            st.pop_back();
            order.push_back(v);
            for (int c : child[v]) st.push_back(c);
        }
        std::reverse(order.begin() + at, order.end());
    }
    return order;
}

// Registers of costs. INF + INF must not wrap around.
struct F64 {
    using T = double;
    using R = __m256d;
    static constexpr int N = 4, LANES = 8;
    static constexpr T INF = INFINITY;
    static R load(const T* p) { return _mm256_loadu_pd(p); }
    static void store(T* p, R x) { _mm256_storeu_pd(p, x); }
    static R set(T x) { return _mm256_set1_pd(x); }
    static R add(R a, R b) { return _mm256_add_pd(a, b); }
    static R min(R a, R b) { return _mm256_min_pd(a, b); }
    static R first(int k, R a, R b) {                    // the first k entries of a, then those of b
        alignas(32) static constexpr int64_t M[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
        return _mm256_blendv_pd(b, a, _mm256_loadu_pd((const double*)(M + 4 - k)));
    }
    // best = min(best, y), and where y is smaller, id = a
    static void better(R& best, __m256i& id, R y, int a) {
        id = _mm256_blendv_epi8(id, _mm256_set1_epi64x(a), _mm256_castpd_si256(_mm256_cmp_pd(y, best, _CMP_LT_OQ)));
        best = _mm256_min_pd(best, y);
    }
    static void store_id(int* p, __m256i id) {
        _mm_storeu_si128((__m128i*)p, _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(id, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6))));
    }
};
struct U32 {
    using T = uint32_t;
    using R = __m256i;
    static constexpr int N = 8, LANES = 8;
    static constexpr T INF = 0x7fffffff;
    static R load(const T* p) { return _mm256_loadu_si256((const R*)p); }
    static void store(T* p, R x) { _mm256_storeu_si256((R*)p, x); }
    static R set(T x) { return _mm256_set1_epi32((int)x); }
    static R add(R a, R b) { return _mm256_add_epi32(a, b); }
    static R min(R a, R b) { return _mm256_min_epu32(a, b); }
    static R first(int k, R a, R b) {
        alignas(32) static constexpr int M[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
        return _mm256_blendv_epi8(b, a, _mm256_loadu_si256((const R*)(M + 8 - k)));
    }
    static void better(R& best, __m256i& id, R y, int a) {
        const R m = _mm256_min_epu32(best, y);
        id = _mm256_blendv_epi8(_mm256_set1_epi32(a), id, _mm256_cmpeq_epi32(m, best));
        best = m;
    }
    static void store_id(int* p, __m256i id) { _mm256_storeu_si256((__m256i*)p, id); }
};
// 8x8 transpose of 32-bit entries: row i of the input is p[i], column l goes to q[l]
inline void transpose8(const int (*p)[8], int* const* q) {
    __m256i r[8], t[8];
    for (int i = 0; i < 8; ++i) r[i] = _mm256_load_si256((const __m256i*)p[i]);
    for (int i = 0; i < 4; ++i) {
        t[2 * i] = _mm256_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm256_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 2; ++i) {
        r[4 * i] = _mm256_unpacklo_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 1] = _mm256_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 2] = _mm256_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        r[4 * i + 3] = _mm256_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int l = 0; l < 4; ++l) {
        _mm256_storeu_si256((__m256i*)q[l], _mm256_permute2x128_si256(r[l], r[l + 4], 0x20));
        _mm256_storeu_si256((__m256i*)q[l + 4], _mm256_permute2x128_si256(r[l], r[l + 4], 0x31));
    }
}

struct CCH {
    int n = 0;
    std::vector<int> ptr, adj;                 // up-neighbours, ascending
    std::vector<int> down_ptr, down_arc, down_node;  // arcs (v,u) by their upper end u
    std::vector<int> parent;
    std::vector<int> arc_of;                   // per graph link: 2*arc + (1 if downward)
    // Parallel customization: independent subtrees first, then the separators above them ("top").
    int threads = 1;
    std::vector<std::pair<int, int>> tree;     // vertex ranges of the subtrees, largest first
    std::vector<int> top, split;               // top vertices ascending; end of the subtree part of their down list
    std::vector<int> super;                    // first vertex of the supernode

    // vertices must already be numbered in elimination order
    CCH(int n_, const std::vector<int>& tail, const std::vector<int>& head, int threads_ = 1) {
        n = n_;
        threads = threads_;
        std::vector<std::vector<int>> a(n);
        for (size_t e = 0; e < tail.size(); ++e) a[std::min(tail[e], head[e])].push_back(std::max(tail[e], head[e]));
        parent.assign(n, -1);
        ptr.assign(1, 0);
        for (int v = 0; v < n; ++v) {
            auto& x = a[v];
            std::sort(x.begin(), x.end());
            x.erase(std::unique(x.begin(), x.end()), x.end());
            adj.insert(adj.end(), x.begin(), x.end());
            ptr.push_back((int)adj.size());
            if (!x.empty()) {
                parent[v] = x[0];
                auto& p = a[x[0]];
                p.insert(p.end(), x.begin() + 1, x.end());
            }
            std::vector<int>().swap(x);
        }
        arc_of.resize(tail.size());
        for (size_t e = 0; e < tail.size(); ++e) {
            int v = std::min(tail[e], head[e]), u = std::max(tail[e], head[e]);
            int k = int(std::lower_bound(adj.begin() + ptr[v], adj.begin() + ptr[v + 1], u) - adj.begin());
            arc_of[e] = 2 * k + (tail[e] > head[e]);
        }
        down_ptr.assign(n + 1, 0);
        for (int u : adj) ++down_ptr[u + 1];
        for (int v = 0; v < n; ++v) down_ptr[v + 1] += down_ptr[v];
        down_arc.resize(adj.size());
        down_node.resize(adj.size());
        auto fill = down_ptr;
        for (int v = 0; v < n; ++v)
            for (int k = ptr[v]; k < ptr[v + 1]; ++k) { down_node[fill[adj[k]]] = v; down_arc[fill[adj[k]]++] = k; }
        super.resize(n);
        for (int v = 0; v < n; ++v)
            super[v] = v > 0 && parent[v - 1] == v && ptr[v] - ptr[v - 1] == ptr[v + 1] - ptr[v] + 1 ? super[v - 1] : v;
        if (threads == 1) return;
        std::vector<double> work(n);
        std::vector<int> size(n, 1);
        double all = 0;
        for (int v = 0; v < n; ++v) {          // children come before parents
            const double k = ptr[v + 1] - ptr[v];
            all += k * (k + 20);
            work[v] += k * (k + 20);
            if (parent[v] >= 0) { work[parent[v]] += work[v]; size[parent[v]] += size[v]; }
        }
        const double limit = all / (6 * threads);
        std::vector<char> is_top(n);
        for (int v = 0; v < n; ++v) is_top[v] = work[v] > limit;
        for (int v = 0; v < n; ++v) {
            if (is_top[v]) top.push_back(v);
            else if (parent[v] < 0 || is_top[parent[v]]) tree.push_back({v - size[v] + 1, v + 1});
        }
        std::sort(tree.begin(), tree.end(), [&](auto& x, auto& y) { return work[x.second - 1] > work[y.second - 1]; });
        for (int u : top) {                    // lower neighbours: subtree vertices first, then top vertices
            std::vector<std::pair<int, int>> x, y;
            for (int i = down_ptr[u]; i < down_ptr[u + 1]; ++i) (is_top[down_node[i]] ? y : x).push_back({down_node[i], down_arc[i]});
            split.push_back(down_ptr[u] + (int)x.size());
            x.insert(x.end(), y.begin(), y.end());
            for (size_t i = 0; i < x.size(); ++i) { down_node[down_ptr[u] + i] = x[i].first; down_arc[down_ptr[u] + i] = x[i].second; }
        }
    }
};

// The weights of the filled graph for one cost vector.
template <class V> struct Metric {
    using T = typename V::T;
    using R = typename V::R;
    static constexpr int LANES = V::LANES, REGS = V::LANES / V::N, N = V::N;
    struct Buffer { std::vector<T> au, ad, bu, bd; };
    const CCH& h;
    std::vector<T> cost;                       // per graph link
    std::vector<T> up, down;                   // weight v->adj, adj->v
    std::vector<Buffer> buf;                   // one per thread
    explicit Metric(const CCH& h_) : h(h_), cost(h.arc_of.size()), up(h.adj.size() + N), down(h.adj.size() + N), buf(h.threads) {
        for (auto& b : buf) for (auto* x : {&b.au, &b.ad, &b.bu, &b.bd}) x->resize(h.n + N);
    }

    // thread < 0: all threads together, otherwise thread alone
    void customize(int thread = -1) {
        std::fill(up.begin(), up.end(), V::INF);
        std::fill(down.begin(), down.end(), V::INF);
        for (size_t e = 0; e < cost.size(); ++e) {
            T& w = (h.arc_of[e] & 1 ? down : up)[h.arc_of[e] >> 1];
            w = std::min(w, cost[e]);
        }
        const auto &dp = h.down_ptr, &top = h.top, &split = h.split;
        if (h.threads == 1 || thread >= 0) {
            for (int u = 0; u < h.n; ++u) eliminate(u, dp[u], dp[u + 1], buf[std::max(thread, 0)]);
            return;
        }
#pragma omp parallel num_threads(h.threads)
        {
            Buffer& w = buf[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 1)
            for (size_t t = 0; t < h.tree.size(); ++t)
                for (int u = h.tree[t].first; u < h.tree[t].second; ++u) eliminate(u, dp[u], dp[u + 1], w);
#pragma omp for schedule(dynamic, 4)
            for (size_t t = 0; t < top.size(); ++t) eliminate(top[t], dp[top[t]], split[t], w);
        }
        for (size_t t = 0; t < top.size(); ++t) eliminate(top[t], split[t], dp[top[t] + 1], buf[0]);
    }

    // Lower row u of the filled graph by the paths over its lower neighbours down_node[from..to), which must be final.
    void eliminate(int u, int from, int to, Buffer& w) {
        const int *A = h.adj.data(), *ptr = h.ptr.data();
        T *U = up.data(), *D = down.data(), *pu = w.au.data(), *pd = w.ad.data();
        const int b = ptr[u], e = ptr[u + 1];
        for (int k = b; k < e; ++k) { pu[A[k]] = U[k]; pd[A[k]] = D[k]; }
        for (int i = from; i < to;) {
            // rows v, v+1, ... of one supernode have the same up-neighbours beyond u: take the minimum over up to
            // four rows first, then scatter once
            const int j = h.down_arc[i], v = h.down_node[i], len = ptr[v + 1] - j - 1;
            int r = 1;
            while (r < 4 && i + r < to && h.down_node[i + r] == v + r && h.super[v + r] == h.super[v]) ++r;
            i += r;
            if (len == 0) continue;
            const T *pU[4], *pD[4];
            R x[4], y[4];
            for (int q = 0; q < r; ++q) {
                const int jj = h.down_arc[i - r + q];
                pU[q] = U + jj + 1;
                pD[q] = D + jj + 1;
                x[q] = V::set(D[jj]);                    // u -> v
                y[q] = V::set(U[jj]);                    // v -> u
            }
            const int* z = A + j + 1;
            const bool dense = z[len - 1] - z[0] == len - 1;
            T *tu = dense ? pu + z[0] : w.bu.data(), *td = dense ? pd + z[0] : w.bd.data();
            auto rows = [&](const T* const* P, const R* c, T* t, int k) {
                R m = V::add(c[0], V::load(P[0] + k));
                for (int q = 1; q < r; ++q) m = V::min(m, V::add(c[q], V::load(P[q] + k)));
                if (dense) {
                    const R old = V::load(t + k);
                    m = V::min(m, old);
                    if (k + N > len) m = V::first(len - k, m, old);
                }
                V::store(t + k, m);
            };
            for (int k = 0; k < len; k += N) { rows(pU, x, tu, k); rows(pD, y, td, k); }
            if (!dense) for (int k = 0; k < len; ++k) {
                pu[z[k]] = std::min(pu[z[k]], tu[k]);
                pd[z[k]] = std::min(pd[z[k]], td[k]);
            }
        }
        for (int k = b; k < e; ++k) { U[k] = pu[A[k]]; D[k] = pd[A[k]]; }
    }

    // labels d[v*LANES + lane] from root[lane]
    void sweep(const int* root, T* d) const {
        const int n = h.n, *A = h.adj.data(), *ptr = h.ptr.data();
        std::fill(d, d + size_t(n) * LANES, V::INF);
        // upward: roots that are close share most of their ancestors, so walk the union of the paths, all lanes at once
        int at[LANES];
        for (int l = 0; l < LANES; ++l) { d[size_t(root[l]) * LANES + l] = 0; at[l] = root[l]; }
        for (;;) {
            int v = n;
            for (int l = 0; l < LANES; ++l) if (at[l] >= 0 && at[l] < v) v = at[l];
            if (v == n) break;
            for (int l = 0; l < LANES; ++l) if (at[l] == v) at[l] = h.parent[v];
            const T* x = d + size_t(v) * LANES;
            R xr[REGS];
            for (int r = 0; r < REGS; ++r) xr[r] = V::load(x + r * N);
            for (int k = ptr[v]; k < ptr[v + 1]; ++k) {
                T* y = d + size_t(A[k]) * LANES;
                const R w = V::set(up[k]);
                for (int r = 0; r < REGS; ++r) V::store(y + r * N, V::min(V::load(y + r * N), V::add(w, xr[r])));
            }
        }
        for (int v = n - 1; v >= 0; --v) {
            T* x = d + size_t(v) * LANES;
            R a[REGS];
            for (int r = 0; r < REGS; ++r) a[r] = V::load(x + r * N);
            for (int k = ptr[v]; k < ptr[v + 1]; ++k) {
                const T* y = d + size_t(A[k]) * LANES;
                const R w = V::set(down[k]);
                for (int r = 0; r < REGS; ++r) a[r] = V::min(a[r], V::add(w, V::load(y + r * N)));
            }
            for (int r = 0; r < REGS; ++r) V::store(x + r * N, a[r]);
        }
    }

    // From the labels of a sweep: per lane contiguous labels and the best in-link of every node (-1 at the root).
    // in_ptr/tail describe the original graph with links sorted by head. Rows are written in blocks of 8.
    void parents(const int* in_ptr, const int* tail, const int* root, const T* d, T* const* dl, int* const* pl) const {
        static_assert(LANES == 8);
        const int n = h.n;
        alignas(32) T dd[8][LANES];
        alignas(32) int pp[8][LANES];
        for (int v0 = 0; v0 < n; v0 += 8) {
            const int k = std::min(8, n - v0);
            for (int i = 0; i < k; ++i) {
                const int v = v0 + i;
                R b[REGS];
                __m256i p[REGS];
                for (int r = 0; r < REGS; ++r) { b[r] = V::set(V::INF); p[r] = _mm256_set1_epi32(-1); }
                for (int a = in_ptr[v]; a < in_ptr[v + 1]; ++a) {
                    const T* y = d + size_t(tail[a]) * LANES;
                    const R w = V::set(cost[a]);
                    for (int r = 0; r < REGS; ++r) V::better(b[r], p[r], V::add(w, V::load(y + r * N)), a);
                }
                for (int r = 0; r < REGS; ++r) {
                    V::store_id(pp[i] + r * N, p[r]);
                    V::store(dd[i] + r * N, V::load(d + size_t(v) * LANES + r * N));
                }
            }
            int* q[8];
            for (int l = 0; l < LANES; ++l) q[l] = pl[l] + v0;
            transpose8(pp, q);
            if constexpr (sizeof(T) == 4) {
                for (int l = 0; l < LANES; ++l) q[l] = (int*)(dl[l] + v0);
                transpose8((const int(*)[8])dd, q);
            } else {
                for (int l = 0; l < LANES; ++l)
                    for (int i = 0; i < k; ++i) dl[l][v0 + i] = dd[i][l];
            }
        }
        for (int l = 0; l < LANES; ++l) pl[l][root[l]] = -1;
    }
};
