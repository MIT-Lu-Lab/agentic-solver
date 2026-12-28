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

// Flow file output (format: checker/README.md). Origins that shared one commodity are separated again: every zone's
// demand is sent backwards through the merged origin's flows in proportion to the in-flows of each node.
#pragma once
#include <string>

#include "solver.hpp"

inline void export_flows(const std::string& path, const Instance& I, const Core& g, Solver& s) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::setvbuf(f, nullptr, _IOFBF, 1 << 22);
    const int32_t head[2] = {1, I.links};
    std::fwrite("TAPFLOW1", 1, 8, f);
    std::fwrite(head, 4, 2, f);
    const int n = g.n;
    std::vector<int> at(n, -1);
    for (size_t o = 0; o < g.origins.size(); ++o) at[g.origins[o].root] = (int)o;
    std::vector<std::vector<std::pair<int, double>>> in(n);
    std::vector<int> outdeg(n), order, color(n);
    std::vector<double> q(n), x(I.links, 0.0);
    std::vector<int> used, link;
    std::vector<double> val;
    int built = -1;
    auto build = [&](int o) {                              // in-links with shares, and an order with successors first
        for (;;) {
            std::fill(outdeg.begin(), outdeg.end(), 0);
            for (int v = 0; v < n; ++v) {
                in[v].clear();
                const size_t at_v = size_t(o) * n + v;
                if (s.in_[at_v] >= 0 && s.f_[at_v] > 0) in[v].push_back({s.in_[at_v], s.f_[at_v]});
                for (int e = s.ex_[at_v]; e; e = s.org[o].ex[e].next) if (s.org[o].ex[e].f > 0) in[v].push_back({s.org[o].ex[e].link, s.org[o].ex[e].f});
                for (auto& [a, y] : in[v]) ++outdeg[g.tail[a]];
            }
            order.clear();
            for (int v = 0; v < n; ++v) if (outdeg[v] == 0) order.push_back(v);
            for (size_t i = 0; i < order.size(); ++i)
                for (auto& [a, y] : in[order[i]]) if (--outdeg[g.tail[a]] == 0) order.push_back(g.tail[a]);
            if ((int)order.size() == n) return;
            // a cycle of used links is left: cancel it and start again
            std::fill(color.begin(), color.end(), 0);
            int v = 0;
            while (outdeg[v] == 0) ++v;
            auto prev = [&](int u) { for (auto& [a, y] : in[u]) if (outdeg[g.tail[a]] > 0) return a; return -1; };
            // walk along nodes that still wait for a successor; each has a waiting out-neighbour, so walk forwards
            std::vector<int> next(n, -1);
            for (int u = 0; u < n; ++u) if (outdeg[u] > 0) for (auto& [a, y] : in[u]) if (outdeg[g.tail[a]] > 0) next[g.tail[a]] = a;
            (void)prev;
            while (!color[v]) { color[v] = 1; v = g.head[next[v]]; }
            double y = INFINITY;
            int u = v;
            do { y = std::min(y, s.flow(o, next[u])); u = g.head[next[u]]; } while (u != v);
            do { int a = next[u]; u = g.head[a]; s.sub(o, a, y); } while (u != v);
        }
    };
    for (size_t i = 0; i < I.trips.size();) {
        const int z = I.trips[i].o;
        size_t e = i;
        used.clear();
        auto put = [&](int a, double y) { if (x[a] == 0) used.push_back(a); x[a] += y; };
        std::fill(q.begin(), q.end(), 0.0);
        bool any = false;
        for (; e < I.trips.size() && I.trips[e].o == z; ++e) {
            const auto& t = I.trips[e];
            const auto &U = g.up[z], &D = g.down[t.d];
            size_t nu = U.size(), sd = 0;
            if (g.enter[z] == g.leave[t.d]) nu = g.meet(I, z, t.d, sd);
            for (size_t k = 0; k < nu; ++k) put(U[k], t.q);
            for (size_t k = sd; k < D.size(); ++k) put(D[k], t.q);
            if (g.enter[z] != g.leave[t.d]) { q[g.leave[t.d]] += t.q; any = true; }
        }
        if (any) {
            const int o = at[g.enter[z]], r = g.enter[z];
            if (built != o) { build(o); built = o; }
            for (int v : order) {
                if (v == r || q[v] == 0) continue;
                double sum = 0;
                for (auto& [a, y] : in[v]) sum += y;
                if (sum <= 0) {                              // rounding residue
                    if (q[v] > 1e-9 * g.total_demand) throw std::runtime_error("export: flow without a path");
                    continue;
                }
                for (auto& [a, y] : in[v]) { const double part = q[v] * (y / sum); q[g.tail[a]] += part; put(g.orig[a], part); }
            }
        }
        std::sort(used.begin(), used.end());
        link.clear();
        val.clear();
        for (int a : used) { if (x[a] > 0) { link.push_back(a); val.push_back(x[a]); } x[a] = 0; }
        const int32_t rec[2] = {z + 1, (int32_t)link.size()};
        std::fwrite(rec, 4, 2, f);
        std::fwrite(link.data(), 4, link.size(), f);
        std::fwrite(val.data(), 8, val.size(), f);
        i = e;
    }
    if (std::fclose(f)) throw std::runtime_error("write error on " + path);
}
