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

// User equilibrium by origin flows and pooled paired alternative segments (PAS).
//
// Each outer iteration computes exact shortest path labels for all origins (cch.hpp) and looks at every used link
// with positive reduced cost. Such a link closes a PAS: a costlier used segment and a cheaper shortest path segment
// between the same two nodes. The same PAS turns up for many origins, so PAS are pooled:
//   far from equilibrium  every violation is corrected at once by a Newton shift for its origin;
//   everywhere            all pooled PAS are then equilibrated together on total link flows only ("master"), bounded by
//                         the flow their member origins can move, and the result is handed back to the origins.
// The scan also yields the exact relative gap of the flows it started from, so termination needs no extra work.
#pragma once
#include <omp.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <random>
#include <tuple>

#include "core.hpp"

struct Params {
    double target = 1e-6;
    int threads = 1, max_iter = 200, batches = 32, sweeps = 60, rounds = 4;
    double direct_until = 1e-4;     // immediate shifts while RG is above this
    double near = 8;                // stop immediate shifts when RG is below near * target
    int keep = 1;                   // iterations a PAS without freedom to balance is kept
    int refresh = 8, newton = 2;                // label updates per iteration while shifting directly
    double guess = 0.15;             // assumed RG of the initial flows, for the first threshold
    double skip = 0.1;              // ignore reduced costs below skip * average excess cost ...
    double sweep_tol = 0.02;        // stop master sweeps when they gain less than this share of the first one
    unsigned seed = 1;              // order of the origins in the initial batches; above 1 also of the nodes
    double grain = 5e4;             // origin-link pairs that are worth one more thread
    double time_limit = 1e9;
    bool verbose = false;
};

struct Result { double rg = 1, time = 0, init_time = 0; int iterations = 0; bool converged = false; };

class Solver {
public:
    static constexpr int W = F64::LANES;
    static_assert(W == U32::LANES);
    struct alignas(64) Link { double v, c, dc, base, coef, icap, power; int tail, head; };
    struct Extra { double f; int link, next; };          // entry 0 ends every chain, free entries have link -1
    struct Org { std::vector<Extra> ex; int free = 0; std::atomic_flag lock = ATOMIC_FLAG_INIT; };
    struct Pas { int off, n1, n2, age; double fwd, bwd, y, given; int keep[2]; };   // seg1 = links[off..off+n1), then seg2
    struct Rec { int pas, origin; double fwd, bwd; };
    struct Fresh { uint64_t key; int off, n1, n2; };
    struct Slot { uint64_t key; int pas; };
    struct Shard {
        std::vector<Pas> pas;
        std::vector<int> links, mem_ptr;
        std::vector<uint64_t> key;
        std::vector<Rec> mem;
        std::vector<Slot> table;
        double gain;
        int find(uint64_t k) const {
            if (table.empty()) return -1;
            for (size_t i = k & (table.size() - 1);; i = (i + 1) & (table.size() - 1)) {
                if (table[i].pas < 0) return -1;
                if (table[i].key == k) return table[i].pas;
            }
        }
        void put(uint64_t k, int p) {
            size_t i = k & (table.size() - 1);
            while (table[i].pas >= 0) i = (i + 1) & (table.size() - 1);
            table[i] = {k, p};
        }
        void rehash() {
            size_t s = 1024;
            while (s < 3 * pas.size()) s *= 2;
            table.assign(s, {0, -1});
            for (size_t p = 0; p < pas.size(); ++p) put(key[p], (int)p);
        }
    };
    template <class V> struct Labels { std::vector<typename V::T> block, d; };
    struct Work {
        std::tuple<Labels<F64>, Labels<U32>> labels;
        std::vector<int> pbuf, cnt, list;
        std::vector<double> load;
        std::vector<char> mark;
        std::vector<int> l1, l2;
        struct Out { std::vector<Rec> known; std::vector<Rec> rec; std::vector<Fresh> fresh; std::vector<int> links; Shard seen; };
        std::vector<Out> out;                            // one per shard
        double excess = 0;
        size_t viol = 0, shifts = 0, cycles = 0, orphans = 0, steps = 0;
    };

    const Core& g;
    Params P;
    CCH h;
    Metric<F64> exact;                                   // for scans that measure the gap
    // For initial flows and immediate shifts. Costs are renewed while other threads still work with older ones.
    struct Quick {
        Metric<U32> M;
        double unit = 1;                                 // cost of 1
        std::vector<double> cost;
        std::atomic<int> users{0};
        explicit Quick(const CCH& h) : M(h), cost(M.cost.size()) {}
    };
    std::deque<Quick> quick;
    std::atomic<int> current{0};                         // the one to use
    std::atomic<bool> renewing{false};
    int n, m, K, S, Q;                                   // nodes, links, origins, threads, shards
    std::vector<Link> L;
    // per origin and node: main in-link in use (-1 none), its flow, chain of further in-links in use (0 none)
    // The memory of an origin is first written when its flow is loaded.
    struct Free { void operator()(void* p) const { std::free(p); } };
    template <class T> using Rows = std::unique_ptr<T[], Free>;
    Rows<int> in_, ex_;
    Rows<double> f_;
    std::vector<Org> org;
    std::vector<Work> work;
    std::vector<Shard> shard;
    std::vector<int> owner;                              // node -> shard
    std::vector<int> cut;                                // thread t works on shards cut[t] .. cut[t+1]-1 in the master
    double theta = 0;

    Solver(const Core& g_, Params p) : g(g_), P(p), h(g_.n, g_.tail, g_.head, p.threads), exact(h), n(g_.n), m(g_.m), K((int)g_.origins.size()), S(p.threads), Q(S == 1 ? 1 : 12 * S),
        L(m), in_((int*)std::malloc(size_t(K) * n * 4 + 1)), ex_((int*)std::calloc(size_t(K) * n + 1, 4)),
        f_((double*)std::malloc(size_t(K) * n * 8 + 1)), org(K), work(S), shard(Q), owner(n), cut(S + 1) {
        for (int i = 0; i < (S == 1 ? 1 : 4); ++i) quick.emplace_back(h);
        for (int a = 0; a < m; ++a) {
            L[a] = {0, 0, 0, g.base[a], g.coef[a], g.icap[a], g.power[a], g.tail[a], g.head[a]};
            price(L[a], 0);
        }
        if (!in_ || !ex_ || !f_) throw std::bad_alloc();
        for (int v = 0; v < n; ++v) owner[v] = int((long)v * Q / n);
#pragma omp parallel num_threads(S)
        {
            Work& w = work[omp_get_thread_num()];
            std::apply([&](auto&... x) { ((x.block.resize(size_t(n) * W), x.d.resize(size_t(n + 8) * W)), ...); }, w.labels);
            w.pbuf.resize(size_t(n + 8) * W); w.cnt.resize(n); w.load.resize(n); w.mark.assign(n, 0);
            w.out.resize(Q);
        }
    }

    // ------------------------------------------------------------ link costs and flows
    static void price(Link& l, double v) {
        if (l.coef == 0) { l.c = l.base; l.dc = 0; return; }
        double x = v > 0 ? v * l.icap : 0;
        if (l.power == 4) {
            double x3 = x * x * x;
            l.c = l.base + l.coef * x3 * x;
            l.dc = 4 * l.coef * l.icap * x3;
        } else {
            double q = x > 0 ? std::pow(x, l.power - 1) : 0;
            l.c = l.base + l.coef * q * x;
            l.dc = l.power * l.coef * l.icap * q;
        }
    }
    void move(int a, double x) {
        Link& l = L[a];
        double v;
        if (S == 1) v = l.v += x;
        else v = std::atomic_ref<double>(l.v).fetch_add(x, std::memory_order_relaxed) + x;
        price(l, v);
    }
    // Costs for shortest paths have a positive lower bound. Without it, links that cost nothing in both directions could
    // make two nodes each other's parent. In exact the bound is far above rounding errors and far below the gap that is
    // asked for. In quick, sums have no rounding errors, and the unit is such that no simple path can overflow.
    void set_exact(double least) {
        least = std::max(least, 1e-200);
        for (int a = 0; a < m; ++a) exact.cost[a] = std::max(L[a].c, least);
        exact.customize();
    }
    // cost(a) of every link a; thread < 0: all threads together
    template <class F> void set_quick(Quick& q, F cost, int thread) {
        double sum = 0;
        for (int v = 0; v < n; ++v) {
            double x = 0;
            for (int a = g.in_ptr[v]; a < g.in_ptr[v + 1]; ++a) x = std::max(x, q.cost[a] = cost(a));
            sum += x;
        }
        q.unit = std::max(sum, 1e-200) / (U32::INF - 1 - n);
        const double k = 1 / q.unit;
        for (int a = 0; a < m; ++a) q.M.cost[a] = (uint32_t)std::max(1, int(q.cost[a] * k + 0.5));
        q.M.customize(thread);
    }
    double flow(int o, int a) const {
        const size_t v = size_t(o) * n + L[a].head;
        if (in_[v] == a) return f_[v];
        for (int e = ex_[v]; e; e = org[o].ex[e].next) if (org[o].ex[e].link == a) return org[o].ex[e].f;
        return 0;
    }
    void add(int o, int a, double x) {
        const size_t v = size_t(o) * n + L[a].head;
        if (in_[v] == a) { f_[v] += x; return; }
        if (in_[v] < 0) { in_[v] = a; f_[v] = x; return; }
        auto& E = org[o];
        int e = ex_[v];
        while (e && E.ex[e].link != a) e = E.ex[e].next;
        if (!e) {
            if (E.ex.empty()) E.ex.push_back({0, -1, 0});
            if (E.free) { e = E.free; E.free = E.ex[e].next; }
            else { e = (int)E.ex.size(); E.ex.push_back({}); }
            E.ex[e] = {0, a, ex_[v]};
            ex_[v] = e;
        }
        E.ex[e].f += x;
        if (E.ex[e].f > f_[v]) { std::swap(E.ex[e].f, f_[v]); std::swap(E.ex[e].link, in_[v]); }
    }
    void sub(int o, int a, double x) {
        const size_t v = size_t(o) * n + L[a].head;
        if (in_[v] == a) {
            f_[v] = f_[v] > x ? f_[v] - x : 0;
            if (!ex_[v]) { if (f_[v] <= 0) in_[v] = -1; return; }
            auto& E = org[o];
            int best = ex_[v];
            for (int e = best; e; e = E.ex[e].next) if (E.ex[e].f > E.ex[best].f) best = e;
            if (E.ex[best].f > f_[v]) { std::swap(E.ex[best].f, f_[v]); std::swap(E.ex[best].link, in_[v]); }
            if (E.ex[best].f <= 0) unlink(E, ex_[v], best);
            return;
        }
        auto& E = org[o];
        for (int e = ex_[v]; e; e = E.ex[e].next) if (E.ex[e].link == a) {
            E.ex[e].f -= x;
            if (E.ex[e].f <= 0) unlink(E, ex_[v], e);
            return;
        }
    }
    static void unlink(Org& E, int& first, int e) {
        int* p = &first;
        while (*p != e) p = &E.ex[*p].next;
        *p = E.ex[e].next;
        E.ex[e] = {0, -1, E.free};
        E.free = e;
    }

    // ------------------------------------------------------------ labels
    // f(work, origin, labels, parents) for the origins list[lo,hi), at most W
    template <class V, class F> void batch(const Metric<V>& M, const int* list, int lo, int hi, F f) {
        Work& w = work[omp_get_thread_num()];
        auto& x = std::get<Labels<V>>(w.labels);
        int root[W];
        for (int l = 0; l < W; ++l) root[l] = g.origins[list[std::min(lo + l, hi - 1)]].root;
        M.sweep(root, x.block.data());
        typename V::T* dl[W];
        int* pl[W];
        for (int l = 0; l < W; ++l) { dl[l] = x.d.data() + size_t(l) * (n + 8); pl[l] = w.pbuf.data() + size_t(l) * (n + 8); }
        M.parents(g.in_ptr.data(), g.tail.data(), root, x.block.data(), dl, pl);
        for (int l = 0; l < W && lo + l < hi; ++l) f(w, list[lo + l], dl[l], pl[l]);
    }
    template <class F> void batch(const Quick& q, const int* list, int i, F f) {
        batch(q.M, list, i * W, std::min((i + 1) * W, K), [&](Work& w, int o, const uint32_t* d, const int* par) { f(w, o, q, d, par); });
    }
    // All origins with quick costs that are renewed for every part. All threads wait for the new costs.
    template <class C, class F> void in_step(const int* list, int parts, C cost, F f) {
        const int B = (K + W - 1) / W, size = std::max(1, int(double(B) / parts / S + 0.5)) * S;   // no idle threads
        for (int from = 0; from < B; from += size) {
            set_quick(quick[0], cost, -1);
#pragma omp parallel for num_threads(S) schedule(dynamic, 1)
            for (int i = from; i < std::min(B, from + size); ++i) batch(quick[0], list, i, f);
        }
    }
    // The same without waiting: the thread that takes the first batch of a part renews the costs, and the others go on
    // with those they have.
    template <class C, class F> void in_flight(const int* list, int parts, C cost, F f) {
        const int B = (K + W - 1) / W;
        std::atomic<int> next{0};
        current = 0;
        set_quick(quick[0], cost, -1);
#pragma omp parallel num_threads(S)
        {
            const int t = omp_get_thread_num();
            for (int i; (i = next++) < B;) {
                if (i > 0 && (long)i * parts / B != (long)(i - 1) * parts / B && !renewing.exchange(true)) {
                    int q = -1;
                    for (int j = 0; j < (int)quick.size(); ++j) if (S == 1 || (j != current && quick[j].users == 0)) q = j;
                    if (q >= 0) { set_quick(quick[q], cost, t); current = q; }
                    renewing = false;
                }
                int q;
                for (;;) {                               // a user count only protects costs that are still current
                    ++quick[q = current].users;
                    if (q == current) break;
                    --quick[q].users;
                }
                batch(quick[q], list, i, f);
                --quick[q].users;
            }
        }
    }

    // ------------------------------------------------------------ initial flows
    void load_tree(Work& w, int o, const uint32_t* d, const int* par) {
        const int r = g.origins[o].root;
        const size_t base = size_t(o) * n;
        std::fill_n(&in_[base], n, -1);
        w.list.clear();
        w.mark[r] = 1;
        w.cnt[r] = 1 << 30;
        for (auto [t, q] : g.origins[o].dem)
            for (int s = t; !w.mark[s]; s = g.tail[par[s]]) {
                w.mark[s] = 1;
                w.cnt[s] = 0;
                w.load[s] = 0;
                w.list.push_back(s);
                if (par[s] < 0 || d[s] >= U32::INF) throw std::runtime_error("demand to an unreachable zone");
            }
        for (int s : w.list) ++w.cnt[g.tail[par[s]]];
        for (auto [t, q] : g.origins[o].dem) w.load[t] += q;
        for (int s0 : w.list) if (w.cnt[s0] == 0)
            for (int s = s0; s != r;) {
                w.cnt[s] = -1;
                int a = par[s], t = g.tail[a];
                if (w.load[s] > 0) { in_[base + s] = a; f_[base + s] = w.load[s]; }
                if (S == 1) L[a].v += w.load[s];
                else std::atomic_ref<double>(L[a].v).fetch_add(w.load[s], std::memory_order_relaxed);
                if (t != r) w.load[t] += w.load[s];
                if (--w.cnt[t] != 0) break;
                s = t;
            }
        for (int s : w.list) w.mark[s] = 0;
        w.mark[r] = 0;
    }
    // Random batches of origins; costs see the flow loaded so far, scaled up to the full demand.
    void initialize() {
        std::vector<int> p(K);
        std::iota(p.begin(), p.end(), 0);
        std::mt19937 rng(P.seed);
        for (int i = K - 1; i > 0; --i) std::swap(p[i], p[rng() % (i + 1)]);
        std::vector<double> q(K);
        for (int o = 0; o < K; ++o) for (auto& x : g.origins[o].dem) q[o] += x.second;
        const double total = std::accumulate(q.begin(), q.end(), 0.0);
        std::atomic<double> done{0};
        in_step(p.data(), std::min(P.batches, std::max(1, K / W)),
            [&](int a) { Link l = L[a]; price(l, done > 0 ? l.v * total / done : 0); return l.c; },
            [&](Work& w, int o, const Quick&, const uint32_t* d, const int* par) { load_tree(w, o, d, par); done.fetch_add(q[o]); });
        for (Link& l : L) price(l, l.v);
    }

    // ------------------------------------------------------------ scan
    // l1: used path that ends with link a. l2: shortest path to the same node. Both start at their last common node.
    struct Trace { bool ok = false; double G = 0, H = 0, cap1 = 0, cap2 = 0; uint64_t k1 = 0, k2 = 0; };
    template <class T> Trace trace(Work& w, int o, int a, double f, const T* d, const int* par) {
        const double* F = &f_[size_t(o) * n];
        const int *N = &in_[size_t(o) * n], *X = &ex_[size_t(o) * n];
        w.l1.clear();
        w.l2.clear();
        // first only follow the two paths back to their last common node, then add up costs: the second part has no
        // dependent loads, so its cache misses overlap
        const int* tail = g.tail.data();
        const int j = L[a].head;
        Trace r{true, L[a].c, L[a].dc, f, INFINITY, 0, 0};
        w.l1.push_back(a);
        w.l2.push_back(par[j]);
        int u = tail[a], s = tail[par[j]], check = u, len = 0, limit = 64;
        while (u != s) {
            if (d[u] >= d[s]) {
                const int e = N[u];
                if (e < 0) { ++w.orphans; move(a, -f); sub(o, a, f); return {}; }      // rounding residue
                w.l1.push_back(e);
                r.cap1 = std::min(r.cap1, F[u]);
                u = tail[e];
                if (u == check) { cancel(w, o, u); return {}; }
                if (++len == limit) { limit *= 2; check = u; }
            } else {
                const int e = par[s];
                w.l2.push_back(e);
                s = tail[e];
            }
        }
        constexpr uint64_t M = 0x9E3779B97F4A7C15ull;
        for (size_t i = 0; i < w.l1.size(); ++i) {
            const int e = w.l1[i];
            if (i) { r.G += L[e].c; r.H += L[e].dc; }
            r.k1 = (r.k1 ^ (uint64_t)e) * M;
        }
        for (int e : w.l2) {
            const int h = L[e].head;
            r.G -= L[e].c;
            r.H += L[e].dc;
            r.k2 = (r.k2 ^ (uint64_t)e) * M;
            r.cap2 = std::min(r.cap2, N[h] == e ? F[h] : !X[h] ? 0.0 : flow(o, e));
        }
        w.steps += w.l1.size() + w.l2.size();
        return r;
    }
    void cancel(Work& w, int o, int u) {                 // remove a cycle of used links through u
        ++w.cycles;
        const size_t base = size_t(o) * n;
        std::vector<int> cyc;
        double x = INFINITY;
        int s = u;
        do { cyc.push_back(in_[base + s]); x = std::min(x, f_[base + s]); s = L[in_[base + s]].tail; } while (s != u);
        for (int e : cyc) { sub(o, e, x); move(e, -x); }
    }
    void record(Work& w, int o, const Trace& t) {
        const bool flip = t.k1 > t.k2;                   // one orientation per PAS
        const uint64_t key = (flip ? t.k2 : t.k1) * 0xD6E8FEB86659FD93ull ^ (flip ? t.k1 : t.k2);
        const int sh = owner[L[w.l1[0]].head];
        auto& out = w.out[sh];
        Rec r{shard[sh].find(key), o, flip ? t.cap2 : t.cap1, flip ? t.cap1 : t.cap2};
        if (r.pas >= 0) { out.known.push_back(r); return; }
        if (out.seen.table.size() < 3 * (out.fresh.size() + 1)) {
            size_t s = std::max<size_t>(1024, 2 * out.seen.table.size());
            out.seen.table.assign(s, {0, -1});
            for (size_t i = 0; i < out.fresh.size(); ++i) out.seen.put(out.fresh[i].key, (int)i);
        }
        r.pas = out.seen.find(key);
        if (r.pas < 0) {
            r.pas = (int)out.fresh.size();
            out.seen.put(key, r.pas);
            auto &x = flip ? w.l2 : w.l1, &y = flip ? w.l1 : w.l2;
            out.fresh.push_back({key, (int)out.links.size(), (int)x.size(), (int)y.size()});
            out.links.insert(out.links.end(), x.begin(), x.end());
            out.links.insert(out.links.end(), y.begin(), y.end());
        }
        out.rec.push_back(r);
    }
    template <bool shift, class T> void violation(Work& w, int o, int a, double f, const T* d, const int* par) {
        ++w.viol;
        if constexpr (!shift) {
            Trace t = trace(w, o, a, f, d, par);
            if (t.ok) record(w, o, t);
            return;
        }
        for (int rep = 0; rep < 8; ++rep) {
            f = flow(o, a);
            if (f <= 0) return;
            Trace t = trace(w, o, a, f, d, par);
            if (!t.ok) continue;
            if (t.G <= 0) { record(w, o, t); return; }
            ++w.shifts;
            double x = 0;                                  // Newton steps on the total shift, then one flow update
            for (int k = 0; k < P.newton; ++k) {
                const double y = std::min(t.cap1, std::max(0.0, x + (t.H > 0 ? t.G / t.H : t.G > 0 ? INFINITY : 0)));
                const double step = y - x;
                x = y;
                for (int e : w.l1) move(e, -step);
                for (int e : w.l2) move(e, step);
                if (k + 1 == P.newton || step == 0) break;
                const double G0 = t.G;
                t.G = t.H = 0;
                for (int e : w.l1) { t.G += L[e].c; t.H += L[e].dc; }
                for (int e : w.l2) { t.G -= L[e].c; t.H += L[e].dc; }
                if (std::fabs(t.G) < 0.1 * G0 || (x == t.cap1 && t.G >= 0)) break;
            }
            if (x <= 0) { record(w, o, t); return; }
            for (int e : w.l1) sub(o, e, x);
            for (int e : w.l2) add(o, e, x);
            if (x < t.cap1) { t.cap1 -= x; t.cap2 += x; record(w, o, t); return; }
        }
    }
    // A main in-link that is the shortest path parent has reduced cost zero, so only mismatches need a closer look.
    // With exact costs, violations are only recorded. With quick costs, they are also corrected at once.
    template <class V> void scan(Work& w, int o, const Metric<V>& M, double unit, const typename V::T* d, const int* par) {
        constexpr bool shift = !std::is_same_v<V, F64>, integral = std::is_integral_v<typename V::T>;
        const int* N = &in_[size_t(o) * n];
        const double limit = theta / unit;
        double excess = 0;
        auto look = [&](int a, double f) {
            const int s = L[a].head;
            double rc;
            if constexpr (integral) rc = int(d[g.tail[a]] + M.cost[a] - d[s]);
            else rc = d[g.tail[a]] + M.cost[a] - d[s];
            if (rc <= (integral ? 0 : 1e-14 * d[s]) || f <= 0) return;
            excess += rc * f;
            if (rc > limit) violation<shift>(w, o, a, f, d, par);
        };
        int s = 0;
        for (; s + 8 <= n; s += 8) {
            const __m256i x = _mm256_loadu_si256((const __m256i*)(N + s)), y = _mm256_loadu_si256((const __m256i*)(par + s));
            int bits = ~(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x, y))) | _mm256_movemask_ps(_mm256_castsi256_ps(x))) & 255;
            for (; bits; bits &= bits - 1) {
                const int v = s + __builtin_ctz(bits);
                if (N[v] >= 0) look(N[v], f_[size_t(o) * n + v]);
            }
        }
        for (; s < n; ++s) if (N[s] >= 0 && N[s] != par[s]) look(N[s], f_[size_t(o) * n + s]);
        auto& E = org[o].ex;
        for (size_t e = 0; e < E.size(); ++e) if (E[e].link >= 0 && E[e].link != par[L[E[e].link].head]) look(E[e].link, E[e].f);
        w.excess += excess * unit;
    }

    // ------------------------------------------------------------ master
    void collect(int sh) {                               // merge the threads' records into one shard
        Shard& s = shard[sh];
        size_t before = s.pas.size(), total = 0;
        std::vector<std::vector<int>> to(S);
        for (int t = 0; t < S; ++t) {
            auto& out = work[t].out[sh];
            to[t].resize(out.fresh.size());
            for (size_t i = 0; i < out.fresh.size(); ++i) {
                auto& f = out.fresh[i];
                if (s.table.size() < 3 * (s.pas.size() + 1)) s.rehash();
                int p = s.find(f.key);
                if (p < 0) {
                    p = (int)s.pas.size();
                    s.pas.push_back({(int)s.links.size(), f.n1, f.n2, 0, 0, 0, 0, 0, {-1, -1}});
                    s.key.push_back(f.key);
                    s.links.insert(s.links.end(), out.links.begin() + f.off, out.links.begin() + f.off + f.n1 + f.n2);
                    s.put(f.key, p);
                }
                to[t][i] = p;
            }
            total += out.known.size() + out.rec.size();
        }
        (void)before;
        const size_t np = s.pas.size();
        s.mem_ptr.assign(np + 1, 0);
        for (auto& p : s.pas) p.fwd = p.bwd = p.y = p.given = 0;
        auto each = [&](auto f) {
            for (int t = 0; t < S; ++t) {
                auto& out = work[t].out[sh];
                for (auto& r : out.known) f(r, r.pas);
                for (auto& r : out.rec) f(r, to[t][r.pas]);
            }
        };
        each([&](const Rec&, int p) { ++s.mem_ptr[p + 1]; });
        for (size_t p = 0; p < np; ++p) {                // origins that moved flow last time stay members
            for (int o : s.pas[p].keep) if (o >= 0) ++s.mem_ptr[p + 1];
        }
        for (size_t p = 0; p < np; ++p) s.mem_ptr[p + 1] += s.mem_ptr[p];
        s.mem.resize(s.mem_ptr[np]);
        std::vector<int> fill(s.mem_ptr.begin(), s.mem_ptr.end() - 1);
        for (size_t p = 0; p < np; ++p) for (int o : s.pas[p].keep) if (o >= 0) {
            Rec r{(int)p, o, INFINITY, INFINITY};
            const int* l = &s.links[s.pas[p].off];
            for (int i = 0; i < s.pas[p].n1 && r.fwd > 0; ++i) r.fwd = std::min(r.fwd, flow(o, l[i]));
            l += s.pas[p].n1;
            for (int i = 0; i < s.pas[p].n2 && r.bwd > 0; ++i) r.bwd = std::min(r.bwd, flow(o, l[i]));
            s.mem[fill[p]++] = r;
        }
        each([&](const Rec& r, int p) {
            for (int o : s.pas[p].keep) if (o == r.origin) { s.mem[fill[p]++] = {p, r.origin, 0, 0}; return; }
            s.mem[fill[p]++] = {p, r.origin, r.fwd, r.bwd};
        });
        for (size_t p = 0; p < np; ++p)
            for (int i = s.mem_ptr[p]; i < s.mem_ptr[p + 1]; ++i) { s.pas[p].fwd += s.mem[i].fwd; s.pas[p].bwd += s.mem[i].bwd; }
        for (int t = 0; t < S; ++t) {
            auto& out = work[t].out[sh];
            out.known.clear();
            out.rec.clear();
            out.fresh.clear();
            out.links.clear();
            std::fill(out.seen.table.begin(), out.seen.table.end(), Slot{0, -1});
        }
    }
    double sweep_pas(Shard& s) {
        double gain = 0;
        for (auto& p : s.pas) {
            if (p.fwd + p.bwd <= 0) continue;            // no origin can use it now
            const int *a = &s.links[p.off], *b = a + p.n1, *e = b + p.n2;
            double G = 0, H = 0;
            for (const int* i = a; i < b; ++i) { G += L[*i].c; H += L[*i].dc; }
            for (const int* i = b; i < e; ++i) { G -= L[*i].c; H += L[*i].dc; }
            double x = H > 0 ? G / H : G > 0 ? INFINITY : G < 0 ? -INFINITY : 0;
            x = std::min(std::max(x, -p.bwd - p.y), p.fwd - p.y);
            if (x == 0 || std::fabs(G) < 1e-14) continue;
            gain += std::fabs(G * x);
            p.y += x;
            for (const int* i = a; i < b; ++i) move(*i, -x);
            for (const int* i = b; i < e; ++i) move(*i, x);
        }
        return gain;
    }
    // Distribute the pooled shifts to member origins. PAS that share an origin's flow can promise it twice; what cannot be
    // delivered is taken back from the link totals, and the PAS is limited to what it delivered.
    double hand_back(Shard& s) {
        double back = 0;
        for (size_t p = 0; p < s.pas.size(); ++p) {
            Pas& q = s.pas[p];
            const double want = q.y - q.given;
            if (want == 0) continue;
            const int *a = &s.links[q.off], *b = a + q.n1, *e = b + q.n2;
            const bool forward = want > 0;
            const int *f0 = forward ? a : b, *f1 = forward ? b : e, *t0 = forward ? b : a, *t1 = forward ? e : b;
            double rest = std::fabs(want);
            const double eps = 1e-14 * std::max(q.fwd, q.bwd);
            for (int i = s.mem_ptr[p]; rest > eps && i < s.mem_ptr[p + 1]; ++i) {
                const int o = s.mem[i].origin;
                if (S > 1) while (org[o].lock.test_and_set(std::memory_order_acquire)) _mm_pause();
                double x = rest;
                for (const int* k = f0; k < f1 && x > 0; ++k) x = std::min(x, flow(o, *k));
                if (x > 0) {
                    for (const int* k = f0; k < f1; ++k) sub(o, *k, x);
                    for (const int* k = t0; k < t1; ++k) add(o, *k, x);
                }
                if (S > 1) org[o].lock.clear(std::memory_order_release);
                if (x > 0) {
                    rest -= x;
                    if (q.keep[0] != o) { q.keep[1] = q.keep[0]; q.keep[0] = o; }
                }
            }
            if (rest > 0) {
                for (const int* k = f0; k < f1; ++k) move(*k, rest);
                for (const int* k = t0; k < t1; ++k) move(*k, -rest);
                q.y -= forward ? rest : -rest;
                if (rest > eps) { (forward ? q.fwd : q.bwd) = std::max(0.0, forward ? q.y : -q.y); back += rest; }
            }
            q.given = q.y;
        }
        return back;
    }
    void trim(Shard& s) {                                // forget PAS that had nothing to balance for two iterations
        size_t j = 0, at = 0;
        for (size_t p = 0; p < s.pas.size(); ++p) {
            Pas q = s.pas[p];
            const bool inside = q.fwd - q.y > 0 && q.bwd + q.y > 0;
            q.age = inside ? 0 : q.age + 1;
            if (q.age > P.keep) continue;
            std::copy_n(s.links.begin() + q.off, q.n1 + q.n2, s.links.begin() + at);
            q.off = (int)at;
            at += q.n1 + q.n2;
            s.key[j] = s.key[p];
            s.pas[j++] = q;
        }
        s.pas.resize(j);
        s.key.resize(j);
        s.links.resize(at);
        s.rehash();
    }
    // Shards are ranges of the elimination order, so neighbouring shards are neighbours in the network. Every thread gets
    // consecutive shards with about the same work.
    void divide() {
        double all = 0, sum = 0;
        auto size = [](const Shard& s) { return s.links.size() + 8.0 * s.pas.size(); };
        for (auto& s : shard) all += size(s);
        std::fill(cut.begin(), cut.end(), Q);
        cut[0] = 0;
        for (int q = 0, t = 1; q < Q; ++q) {
            const double w = size(shard[q]);
            while (t < S && sum + w / 2 > all * t / S) cut[t++] = q;
            sum += w;
        }
    }
    int master() {
        int sweeps = 0;
        double first = 0, total = 0;
        bool stop = false;
#pragma omp parallel num_threads(S)
        {
            const int t = omp_get_thread_num();
#pragma omp for schedule(dynamic, 1)
            for (int q = 0; q < Q; ++q) collect(q);
#pragma omp single
            divide();
            const int from = cut[t], to = cut[t + 1];
            for (int r = 0; r < P.rounds; ++r) {
                for (int i = 0; i < P.sweeps; ++i) {
                    for (int q = from; q < to; ++q) shard[q].gain = sweep_pas(shard[q]);
#pragma omp barrier
#pragma omp single
                    {
                        total = 0;
                        for (auto& x : shard) total += x.gain;
                        if (++sweeps == 1) first = total;
                        stop = total <= P.sweep_tol * first;
                    }
                    if (stop) break;
                }
                for (int q = from; q < to; ++q) shard[q].gain = hand_back(shard[q]);
#pragma omp barrier
#pragma omp single
                {
                    total = 0;
                    for (auto& x : shard) total += x.gain;
                    stop = total == 0;
                }
                if (stop) break;
            }
            for (int q = from; q < to; ++q) trim(shard[q]);
        }
        return sweeps;
    }

    // ------------------------------------------------------------ driver
    using clk = std::chrono::steady_clock;
    static clk::time_point now() { return clk::now(); }
    static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

    Result solve(clk::time_point start) {
        Result R;
        initialize();
        R.init_time = since(start);
        std::vector<int> all(K);
        std::iota(all.begin(), all.end(), 0);
        bool direct = true;
        double last = INFINITY;                          // RG one iteration ago
        int slow = 0;
        for (const Link& l : L) theta += l.v * l.c;
        theta *= P.skip * P.guess / g.total_demand;
        for (int it = 1;; ++it) {
            auto t0 = now();
            double tstt = g.fixed_cost;
            for (Link& l : L) { price(l, l.v); tstt += l.v * l.c; }
            for (auto& w : work) w.excess = 0, w.viol = w.shifts = w.cycles = w.orphans = w.steps = 0;
            if (direct) {
                in_flight(all.data(), std::min(P.refresh, std::max(1, K / W)), [&](int a) { return L[a].c; },
                    [&](Work& w, int o, const Quick& q, const uint32_t* d, const int* par) { scan(w, o, q.M, q.unit, d, par); });
            } else {
                set_exact(1e-12 * tstt / g.total_demand);
#pragma omp parallel for num_threads(S) schedule(dynamic, 1)
                for (int i = 0; i < K; i += W)
                    batch(exact, all.data(), i, std::min(i + W, K), [&](Work& w, int o, const double* d, const int* par) { scan(w, o, exact, 1, d, par); });
            }
            double ts = since(t0), excess = 0;
            size_t viol = 0, shifts = 0, cyc = 0, orph = 0, steps = 0;
            for (auto& w : work) excess += w.excess, viol += w.viol, shifts += w.shifts, cyc += w.cycles, orph += w.orphans, steps += w.steps;
            R.rg = tstt > 0 ? excess / tstt : 0;
            R.iterations = it;
            R.time = since(start);
            const bool exact = !direct;
            if (exact && R.rg <= P.target) { R.converged = true; break; }
            if (it >= P.max_iter || R.time > P.time_limit) break;
            auto t1 = now();
            const int k = master();
            if (P.verbose) {
                size_t np = 0, nm = 0;
                for (auto& s : shard) np += s.pas.size(), nm += s.mem.size();
                std::fprintf(stderr, "it %2d t %.3f RG %.3e%s viol %zu shifts %zu len %.1f cyc %zu orph %zu | pas %zu members %zu sweeps %d | scan %.3f master %.3f\n",
                    it, since(start), R.rg, direct ? "~" : " ", viol, shifts, steps / std::max(1.0, double(viol)), cyc, orph, np, nm, k, ts, since(t1));
            }
            theta = P.skip * excess / g.total_demand;
            // only a scan without immediate shifts gives an exact gap, so switch when the next one may reach the target
            // Integer costs are too coarse if some links cost millions of times more than others: then stay with doubles.
            if (direct && R.rg > 0.7 * last) ++slow;
            last = R.rg;
            direct = slow < 3 && R.rg > std::max(P.direct_until, P.near * P.target);
        }
        return R;
    }
};
