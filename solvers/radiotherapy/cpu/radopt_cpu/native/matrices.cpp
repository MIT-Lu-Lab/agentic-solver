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

/* The work on the matrices G and Q of a problem for the recovery of its structure (structure.cpp), with OpenMP.  Compiled without
   fused multiply-adds, like structure.cpp. */
#include <omp.h>

#include <algorithm>
#include <cmath>

#include "structure.hpp"

using namespace radopt;

namespace {
/* a sparse matrix by rows, kept by the caller */
struct Rows { const i64* p; const i32* i; const double* v; };

struct HostMatrices : Matrices {
    Rows G, Q;

    HostMatrices(i64 m_, i64 n_, Rows g, Rows q) : G(g), Q(q) { m = m_; n = n_; }
    void loose(const i32* map, i64 nc, Csr& out, char* rest) override {
        out.m = m; out.n = nc; out.p.assign(m + 1, 0);
        for (int fill = 0; fill < 2; ++fill) {
#pragma omp parallel for schedule(guided, 256)
            for (i64 r = 0; r < m; ++r) {
                i64 c = fill ? out.p[r] : 0; bool other = false;
                if (fill && out.p[r + 1] == c) continue;
                for (i64 k = G.p[r]; k < G.p[r + 1]; ++k) {
                    const i32 j = map[G.i[k]];
                    if (j < 0) other = other || G.v[k] != 0.0;
                    else { if (fill) { out.i[c] = j; out.v[c] = G.v[k]; } ++c; }
                }
                if (!fill) { out.p[r + 1] = c; rest[r] = other; }
            }
            if (fill) break;
            for (i64 r = 0; r < m; ++r) out.p[r + 1] += out.p[r];
            out.i.resize(out.p[m]); out.v.resize(out.p[m]);
        }
    }
    void keys(const char* cols, const char* rows, const double* x1, const double* x2, i64* nz, double* big, double* p1, double* p2) override {
#pragma omp parallel for schedule(guided, 256)
        for (i64 r = 0; r < m; ++r) {
            i64 c = 0; double a = 0.0, b = 0.0, top = 0.0;
            if (rows[r]) for (i64 k = G.p[r]; k < G.p[r + 1]; ++k) {
                const i32 j = G.i[k]; const double v = G.v[k];
                if (!cols[j] || v == 0.0) continue;
                ++c; a += v * x1[j]; b += v * x2[j]; top = std::max(top, std::fabs(v));
            }
            nz[r] = c; p1[r] = a; p2[r] = b; big[r] = top;
        }
    }
    void pairs(i64 np, const i64* k1, const i64* k2, const double* c1, const double* c2, const char* cols, const double* l, const double* u, double* sup,
               char* open) override {
#pragma omp parallel for schedule(guided, 64)
        for (i64 e = 0; e < np; ++e) {
            i64 a = G.p[k1[e]], b = G.p[k2[e]]; const i64 ea = G.p[k1[e] + 1], eb = G.p[k2[e] + 1];
            const double s1 = 1.0 / c1[e], s2 = 1.0 / c2[e];
            double up = 0.0, dn = 0.0; bool inf = false;
            while (a < ea || b < eb) {
                const i32 ja = a < ea ? G.i[a] : INT32_MAX, jb = b < eb ? G.i[b] : INT32_MAX, j = std::min(ja, jb);
                double g = 0.0;
                if (ja == j) g += G.v[a++] * s1;
                if (jb == j) g += G.v[b++] * s2;
                if (!cols[j] || std::fabs(g) < 1e-12) continue;
                const double x = g > 0.0 ? u[j] : l[j];
                if (std::isinf(x)) inf = true; else (g > 0.0 ? up : dn) += g * x;
            }
            sup[e] = up + dn; open[e] = inf;
        }
    }
    void diagonal(double* d) override {
#pragma omp parallel for schedule(static)
        for (i64 j = 0; j < n; ++j) { d[j] = 0.0; for (i64 k = Q.p[j]; k < Q.p[j + 1]; ++k) if (Q.i[k] == j) d[j] = Q.v[k]; }
    }
    void coupled(char* out) override {
#pragma omp parallel for schedule(guided, 256)
        for (i64 i = 0; i < n; ++i) {
            i64 k = Q.p[i];
            while (k < Q.p[i + 1] && (Q.i[k] == i || Q.v[k] == 0.0)) ++k;
            out[i] = k < Q.p[i + 1];                    // Q is symmetric: the row tells it, and its first such entry is enough
        }
    }
};
}  // namespace

extern "C" {
/* the arrays stay with the caller */
void* ra_matrices_new(i64 m, i64 n, const i64* gp, const i32* gi, const double* gv, const i64* qp, const i32* qi, const double* qv) {
    return static_cast<Matrices*>(new HostMatrices(m, n, {gp, gi, gv}, {qp, qi, qv}));
}
void ra_matrices_free(void* v) { delete (Matrices*)v; }
/* the rows sign[k] G[row[k]] on the columns with map[j] >= 0, without zeros; ptr is given */
void ra_dose_rows(i64 nr, const i64* row, const double* sign, const i32* map, const i64* gp, const i32* gi, const double* gv, const i64* ptr, i32* idx, double* val) {
#pragma omp parallel for schedule(guided, 256)
    for (i64 r = 0; r < nr; ++r) {
        i64 c = ptr[r];
        for (i64 k = gp[row[r]]; k < gp[row[r] + 1]; ++k) if (map[gi[k]] >= 0 && gv[k] != 0.0) { idx[c] = map[gi[k]]; val[c++] = gv[k] * sign[r]; }
    }
}
}
