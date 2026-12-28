#!/usr/bin/env python3
"""Variants of the solver without one of its main ideas, made from src/ by small replacements.

ablation.py build            writes out/ablation/NAME/tap for every variant and prints NAME, binary and options
ablation.py run OUT.jsonl CPUS THREADS INSTANCES TARGETS REPS LIMIT [NAME...]     runs them through bench.py

Repeat k uses --seed k+1 in all variants, because the number of iterations depends on chance.
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
OUT = os.path.join(ROOT, "out", "ablation")

LABELS = """        M.sweep(root, x.block.data());
"""
PARENTS = """        M.parents(g.in_ptr.data(), g.tail.data(), root, x.block.data(), dl, pl);
"""
DIJKSTRA = """        for (int l = 0; l < W && lo + l < hi; ++l) {
            using T = typename V::T;
            T* d = dl[l];
            int* p = pl[l];
            std::fill_n(d, n, V::INF);
            std::fill_n(p, n, -1);
            static thread_local std::vector<std::pair<T, int>> heap;
            const auto later = [](auto& a, auto& b) { return a.first > b.first; };
            d[root[l]] = 0;
            heap.assign(1, {T(0), root[l]});
            while (!heap.empty()) {
                const auto [y, v] = heap.front();
                std::pop_heap(heap.begin(), heap.end(), later);
                heap.pop_back();
                if (y > d[v]) continue;
                for (int i = g.out_ptr[v]; i < g.out_ptr[v + 1]; ++i) {
                    const int a = g.out_link[i], u = g.head[a];
                    const T z = y + M.cost[a];
                    if (z < d[u]) { d[u] = z; p[u] = a; heap.push_back({z, u}); std::push_heap(heap.begin(), heap.end(), later); }
                }
            }
        }
"""
SCALAR = """        for (int l = 0; l < W && lo + l < hi; ++l) {
            using T = typename V::T;
            T* d = dl[l];
            const int *A = h.adj.data(), *ptr = h.ptr.data();
            std::fill_n(d, n, V::INF);
            d[root[l]] = 0;
            for (int v = root[l]; v >= 0; v = h.parent[v])
                for (int k = ptr[v]; k < ptr[v + 1]; ++k) d[A[k]] = std::min<T>(d[A[k]], d[v] + M.up[k]);
            for (int v = n - 1; v >= 0; --v) {
                T y = d[v];
                for (int k = ptr[v]; k < ptr[v + 1]; ++k) y = std::min<T>(y, d[A[k]] + M.down[k]);
                d[v] = y;
            }
            for (int v = 0; v < n; ++v) {
                T best = V::INF;
                int p = -1;
                for (int a = g.in_ptr[v]; a < g.in_ptr[v + 1]; ++a) { const T y = d[g.tail[a]] + M.cost[a]; if (y < best) { best = y; p = a; } }
                pl[l][v] = p;
            }
            pl[l][root[l]] = -1;
        }
"""
S, C, H = "solver.hpp", "core.hpp", "cch.hpp"
NO_STALL = (S, "direct = slow < 3 && R.rg", "direct = R.rg")

# name: (what is missing, replacements, options)
VARIANTS = {
    "full": ("nothing", [], ""),
    "dijkstra": ("elimination hierarchy; Dijkstra with a binary heap for every origin instead",
                 [(S, LABELS, ""), (S, PARENTS, DIJKSTRA), (H, "    void customize(int thread = -1) {\n", "    void customize(int thread = -1) {\n        (void)thread; return;\n")], ""),
    "scalar-labels": ("8 origins per sweep; one at a time, without SIMD", [(S, LABELS, ""), (S, PARENTS, SCALAR)], ""),
    "double-labels": ("32-bit integer costs while loading and shifting", [
        (H, "struct U32 {\n", "struct D64 : F64 {};\nstruct U32 {\n"),
        (S, "        q.unit = std::max(sum, 1e-200) / (U32::INF - 1 - n);\n", "        const double least = std::max(1e-9 * sum / n, 1e-200);\n"),
        (S, "        const double k = 1 / q.unit;\n", ""),
        (S, "(uint32_t)std::max(1, int(q.cost[a] * k + 0.5));", "std::max(q.cost[a], least);"),
        (S, "U32", "D64", "all"), (S, "uint32_t", "double", "all")], ""),
    "no-core": ("core reduction; dead ends are kept and every zone is its own origin",
                [(C, "        if (gone[v] || in[v].size() > 1", "        if (true || gone[v] || in[v].size() > 1")], ""),
    "no-supernodes": ("supernodes in the cost update", [(H, "while (r < 4 && i + r < to", "while (r < 1 && i + r < to")], ""),
    "no-pool": ("pooled master; only immediate shifts, origin by origin", [NO_STALL], "--sweeps 0 --direct 0 --near 1"),
    "one-round": ("alternation of master and hand-back; one round per iteration", [], "--rounds 1"),
    "no-direct": ("immediate shifts; all flow is moved by the master", [(S, "        bool direct = true;\n", "        bool direct = false;\n"),
                  (S, "direct = slow < 3 && R.rg", "direct = false && slow < 3 && R.rg")], ""),
    "one-refresh": ("cost updates within an iteration", [], "--refresh 1"),
    "in-step": ("asynchronous cost updates; all threads wait", [(S, "                in_flight(all.data()", "                in_step(all.data()")], ""),
}


def build(name):
    what, edits, opts = VARIANTS[name]
    d = os.path.join(OUT, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(os.path.join(ROOT, "src"), d)
    for file, old, new, *every in edits:
        p = os.path.join(d, file)
        s = open(p).read()
        if s.count(old) != 1 and not every:
            sys.exit(f"{name}: {file} has {s.count(old)} times: {old!r}")
        open(p, "w").write(s.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), *"-std=c++20 -O3 -march=native -fopenmp -o".split(), os.path.join(d, "tap"), os.path.join(d, "main.cpp")], check=True)
    return os.path.join(d, "tap"), opts, what


def main():
    if sys.argv[1] == "build":
        for name in sys.argv[2:] or VARIANTS:
            print(name, *build(name), sep="\t", flush=True)
        return
    out, cpus, threads, instances, targets, reps, limit = sys.argv[2:9]
    for r in range(int(reps)):
        for name in sys.argv[9:] or VARIANTS:
            subprocess.run([sys.executable, os.path.join(ROOT, "bench", "bench.py"), "--out", out, "--cpus", cpus, "--threads", threads, "--instances", instances,
                            "--targets", targets, "--reps", str(r + 1), "--limit", limit, "--tap", os.path.join(OUT, name, "tap"), "--name", "tap:" + name,
                            f"--opts={VARIANTS[name][2]} --seed {r + 1}"], check=True)


if __name__ == "__main__":
    main()
