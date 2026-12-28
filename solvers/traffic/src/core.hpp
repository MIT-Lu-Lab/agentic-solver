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

// Reduction of an instance to its core graph.
//  - Centroids below FIRST THRU NODE are split into a source and a sink, so no path can pass through them.
//  - Nodes hanging on a single neighbour are stripped: flow on their links is fixed by the demand.
//  - Origins that enter the core at the same node share one commodity.
#pragma once
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "cch.hpp"
#include "tntp.hpp"

struct Core {
    int n = 0, m = 0;
    // links are sorted by head: in-links of v are [in_ptr[v], in_ptr[v+1])
    std::vector<int> tail, head, in_ptr, out_ptr, out_link, orig;    // orig: link index in the net file
    std::vector<double> base, coef, icap, power;                     // cost = base + coef*(v*icap)^power
    std::vector<uint8_t> kind;                                       // 0 constant, 1 power 4, 2 other
    struct Origin { int root; std::vector<std::pair<int, double>> dem; };
    std::vector<Origin> origins;
    double total_demand = 0;       // all demand, including the part that never enters the core
    double fixed_cost = 0;         // cost of the stripped links, a constant share of TSTT and SPTT
    std::vector<double> fixed_flow;                                  // per original link
    // for the export: how each original zone enters and leaves the core
    std::vector<std::vector<int>> up, down;                          // stripped links used from / to a zone
    std::vector<int> enter, leave;                                   // core node, or -1
    // Zones o and d hang on the same core node: their common part of the stripped tree is not travelled.
    // Returns how many links of up[o] are used, and sets skip to the number of unused links of down[d].
    size_t meet(const Instance& I, int o, int d, size_t& skip) const {
        size_t nu = up[o].size();
        skip = 0;
        while (nu > 0 && skip < down[d].size() && I.tail[up[o][nu - 1]] == I.head[down[d][skip]]) { --nu; ++skip; }
        return nu;
    }
};

inline double link_cost(const Core& g, int a, double v) {
    if (g.kind[a] == 0) return g.base[a];
    double x = v * g.icap[a];
    if (g.kind[a] == 1) { x *= x; return g.base[a] + g.coef[a] * x * x; }
    return g.base[a] + g.coef[a] * std::pow(x, g.power[a]);
}

inline Core build_core(const Instance& I, double toll, double dist, int threads = 1, unsigned seed = 1) {
    const int F = std::min(I.first_thru - 1, I.zones), N = I.nodes, M = I.links;
    // node N+z is the source copy of centroid z < F
    const int NN = N + F;
    std::vector<int> T(M), H(I.head);
    for (int a = 0; a < M; ++a) T[a] = I.tail[a] < F ? N + I.tail[a] : I.tail[a];
    std::vector<double> base(M), coef(M);
    for (int a = 0; a < M; ++a) {
        base[a] = I.fft[a] + toll * I.toll[a] + dist * I.length[a];
        coef[a] = I.fft[a] * I.b[a];
        if (I.power[a] == 0) { base[a] += coef[a]; coef[a] = 0; }
    }
    auto cost = [&](int a, double v) {
        return coef[a] == 0 ? base[a] : base[a] + coef[a] * std::pow(v / I.cap[a], I.power[a]);
    };
    std::vector<std::vector<int>> in(NN), out(NN);
    for (int a = 0; a < M; ++a) if (T[a] != H[a]) { out[T[a]].push_back(a); in[H[a]].push_back(a); }

    // strip leaves: at most one in-link and one out-link, both to the same neighbour
    std::vector<int> to_parent(NN, -1), from_parent(NN, -1), parent(NN, -1), stack;
    std::vector<char> gone(NN, 0), dead(M, 0);
    auto leaf = [&](int v) {
        if (gone[v] || in[v].size() > 1 || out[v].size() > 1 || in[v].size() + out[v].size() == 0) return false;
        return in[v].empty() || out[v].empty() || T[in[v][0]] == H[out[v][0]];
    };
    auto drop = [](std::vector<int>& x, int a) { x.erase(std::find(x.begin(), x.end(), a)); };
    for (int v = 0; v < NN; ++v) if (leaf(v)) stack.push_back(v);
    while (!stack.empty()) {
        int v = stack.back();
        stack.pop_back();
        if (!leaf(v)) continue;
        gone[v] = 1;
        int u = -1;
        if (!in[v].empty()) { int a = in[v][0]; u = T[a]; from_parent[v] = a; dead[a] = 1; drop(out[u], a); }
        if (!out[v].empty()) { int a = out[v][0]; u = H[a]; to_parent[v] = a; dead[a] = 1; drop(in[u], a); }
        parent[v] = u;
        in[v].clear();
        out[v].clear();
        if (leaf(u)) stack.push_back(u);
    }

    Core g;
    g.fixed_flow.assign(M, 0);
    g.up.resize(I.zones);
    g.down.resize(I.zones);
    std::vector<int> enter(I.zones), leave(I.zones);
    std::vector<int> depth(NN, 0);
    for (int z = 0; z < I.zones; ++z) {
        int v = z < F ? N + z : z;
        while (parent[v] >= 0 && to_parent[v] >= 0) { g.up[z].push_back(to_parent[v]); v = parent[v]; }
        enter[z] = v;
        v = z;
        while (parent[v] >= 0 && from_parent[v] >= 0) { g.down[z].push_back(from_parent[v]); v = parent[v]; }
        std::reverse(g.down[z].begin(), g.down[z].end());
        leave[z] = v;
    }
    // number the core in elimination order (see cch.hpp); subtrees are contiguous, which also gives locality
    std::vector<int> id(NN, -1), order;
    for (int v = 0; v < NN; ++v)
        if (!gone[v] && in[v].size() + out[v].size() > 0) order.push_back(v);
    if (seed > 1) {                                                 // other ties in the elimination order, for experiments
        std::mt19937 rng(seed);
        for (size_t i = order.size(); i-- > 1;) std::swap(order[i], order[rng() % (i + 1)]);
    }
    for (size_t i = 0; i < order.size(); ++i) id[order[i]] = (int)i;
    {
        std::vector<std::vector<int>> nb(order.size());
        for (int v : order)
            for (int a : out[v]) { nb[id[v]].push_back(id[H[a]]); nb[id[H[a]]].push_back(id[v]); }
        for (auto& x : nb) { std::sort(x.begin(), x.end()); x.erase(std::unique(x.begin(), x.end()), x.end()); }
        std::vector<int> elim = elimination_order((int)order.size(), std::move(nb)), old = order;
        for (size_t k = 0; k < elim.size(); ++k) { order[k] = old[elim[k]]; id[order[k]] = (int)k; }
    }
    g.n = (int)order.size();
    g.in_ptr.push_back(0);
    for (int v : order) {
        for (int a : in[v]) {
            g.orig.push_back(a);
            g.tail.push_back(id[T[a]]);
            g.head.push_back(id[v]);
            g.base.push_back(base[a]);
            g.coef.push_back(coef[a]);
            g.icap.push_back(coef[a] == 0 ? 0 : 1 / I.cap[a]);
            g.power.push_back(I.power[a]);
            g.kind.push_back(coef[a] == 0 ? 0 : I.power[a] == 4 ? 1 : 2);
        }
        g.in_ptr.push_back((int)g.orig.size());
    }
    g.m = (int)g.orig.size();
    g.out_ptr.assign(g.n + 1, 0);
    for (int t : g.tail) ++g.out_ptr[t + 1];
    std::partial_sum(g.out_ptr.begin(), g.out_ptr.end(), g.out_ptr.begin());
    g.out_link.resize(g.m);
    auto fill = g.out_ptr;
    for (int a = 0; a < g.m; ++a) g.out_link[fill[g.tail[a]]++] = a;
    std::vector<int> ends;                                          // core nodes where demand can leave, ascending
    for (int z = 0; z < I.zones; ++z) if (id[leave[z]] >= 0) ends.push_back(id[leave[z]]);
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());

    // Demand, one commodity per core node where trips enter. Two zones in the same stripped tree may meet below the core
    // node: their common part is not travelled.
    std::vector<size_t> first(I.zones + 1, I.trips.size());         // trips of zone z: [first[z], first[z+1])
    for (size_t i = I.trips.size(); i-- > 0;) first[I.trips[i].o] = i;
    for (int z = I.zones - 1; z >= 0; --z) first[z] = std::min(first[z], first[z + 1]);
    std::vector<std::vector<int>> zones(NN);
    for (int z = 0; z < I.zones; ++z) if (first[z] < first[z + 1]) zones[enter[z]].push_back(z);
    std::vector<int> roots;
    for (int v : order) if (!zones[v].empty()) roots.push_back(v);
    for (int v = 0; v < NN; ++v) if (id[v] < 0 && !zones[v].empty()) roots.push_back(v);   // tree without a core
    std::vector<Core::Origin> org(roots.size());
    std::vector<double> demand(roots.size(), 0.0);
    std::vector<std::vector<double>> fixed(threads);                // per thread: flow of stripped links
    bool isolated = false;
#pragma omp parallel num_threads(threads)
    {
        auto& flow = fixed[omp_get_thread_num()];
        flow.assign(M, 0.0);
        std::vector<double> sum(g.n, 0.0), arrive(I.zones, 0.0);
#pragma omp for schedule(static, 8)
        for (size_t k = 0; k < roots.size(); ++k) {
            const int v = roots[k];
            org[k].root = id[v];
            bool any = false;
            for (int o : zones[v]) {
                double out_all = 0;
                for (size_t i = first[o]; i < first[o + 1]; ++i) {
                    const auto& t = I.trips[i];
                    demand[k] += t.q;
                    if (leave[t.d] == v) {
                        size_t skip = 0, nu = g.meet(I, o, t.d, skip);
                        for (size_t j = 0; j < nu; ++j) flow[g.up[o][j]] += t.q;
                        for (size_t j = skip; j < g.down[t.d].size(); ++j) flow[g.down[t.d][j]] += t.q;
                        continue;
                    }
                    const int w = id[leave[t.d]];
                    if (w < 0 || id[v] < 0) {
#pragma omp atomic write
                        isolated = true;
                        continue;
                    }
                    any = true;
                    out_all += t.q;
                    arrive[t.d] += t.q;
                    sum[w] += t.q;
                }
                for (int a : g.up[o]) flow[a] += out_all;
            }
            if (any) for (int w : ends) if (sum[w] > 0) { org[k].dem.push_back({w, sum[w]}); sum[w] = 0; }
        }
        for (int z = 0; z < I.zones; ++z) if (arrive[z] > 0) for (int a : g.down[z]) flow[a] += arrive[z];
    }
    if (isolated) throw std::runtime_error("demand to an isolated zone");
    for (double q : demand) g.total_demand += q;
    for (auto& f : fixed) for (int a = 0; a < M; ++a) g.fixed_flow[a] += f[a];
    for (int a = 0; a < M; ++a) if (g.fixed_flow[a] > 0) g.fixed_cost += g.fixed_flow[a] * cost(a, g.fixed_flow[a]);
    for (auto& o : org) if (!o.dem.empty()) g.origins.push_back(std::move(o));
    g.enter.resize(I.zones);
    g.leave.resize(I.zones);
    for (int z = 0; z < I.zones; ++z) { g.enter[z] = id[enter[z]]; g.leave[z] = id[leave[z]]; }
    return g;
}
