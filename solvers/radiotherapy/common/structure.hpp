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

/* Recovery of the structure of a planning problem and assembly of the form the solver iterates on (structure.cpp).  The GPU and
   the CPU package share this code; what they do differently is the work on the large matrices, behind the interface Matrices. */
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace radopt {
typedef int64_t i64;
typedef int32_t i32;
typedef std::vector<double> Vec;
typedef std::vector<i64> Ints;
typedef std::vector<char> Mask;

struct Csr { i64 m = 0, n = 0; Ints p; std::vector<i32> i; Vec v; };

/* The work on G (m x n, by rows, columns increasing within a row) and Q that reads all of their entries.  The rules only look at
   single entries in the columns without other entries in Q than the diagonal ("loose" columns: slacks and the like), about 1% of the
   entries of G; those are taken out once. */
struct Matrices {
    i64 m = 0, n = 0;
    virtual ~Matrices() {}
    /* the diagonal of Q, and whether a variable has a nonzero off the diagonal */
    virtual void diagonal(double* d) = 0;
    virtual void coupled(char* out) = 0;
    /* the stored entries of G in the columns with map[j] >= 0, renumbered to map[j] (nc columns); rest: whether a row has a nonzero in
       another column */
    virtual void loose(const i32* map, i64 nc, Csr& out, char* rest) = 0;
    /* over the nonzeros of the rows in the mask and the columns in the mask: their number, the largest absolute value, and the
       products with x1 and x2, summed from left to right without fused operations: the same numbers on every machine */
    virtual void keys(const char* cols, const char* rows, const double* x1, const double* x2, i64* nz, double* big, double* p1, double* p2) = 0;
    /* for the pairs of rows g = G[k1] / c1 + G[k2] / c2 on the columns of the mask: the supremum of g'x over l <= x <= u, and
       whether a missing bound makes it infinite */
    virtual void pairs(i64 k, const i64* k1, const i64* k2, const double* c1, const double* c2, const char* cols, const double* l, const double* u,
                       double* sup, char* open) = 0;
};

/* the row functions, one after the other: indicator of [lo, hi] plus hinges a e + b e^2, e = (sgn (r - t))_+; t, G, S: the sorted
   breakpoints and the slopes G + S r on the segments between them (one more per row than breakpoints) */
struct Tables { i64 n = 0; Ints ptr; Vec t, G, S, lo, hi; Ints hrow; Vec hs, ht, ha, hb; };

struct Hinges { Vec lo, hi, t_up, a_up, b_up, t_lo, a_lo, b_lo; };

class Structure {
public:
    explicit Structure(Matrices* matrices);
    void recover(const double* q, const double* h, const double* l, const double* u, double c);
    /* hp: row pointer of H = Q[ucols][:, ucols] */
    void model(const i64* hp);
    /* a result by name: its address, length and type ('d' double, 'l' int64, 'i' int32, 'b' int8), 0 if there is none */
    char array(const std::string& name, const void** address, i64* length) const;

private:
    struct View { const void* p; i64 n; char type; };
    std::map<std::string, View> out_;
    void show(const char* k, const Vec& a) { out_[k] = {a.data(), (i64)a.size(), 'd'}; }
    void show(const char* k, const Ints& a) { out_[k] = {a.data(), (i64)a.size(), 'l'}; }
    void show(const char* k, const std::vector<i32>& a) { out_[k] = {a.data(), (i64)a.size(), 'i'}; }
    void show(const char* k, const Mask& a) { out_[k] = {a.data(), (i64)a.size(), 'b'}; }

    void dominated();
    void candidates();
    void levels();
    bool paired(size_t g);
    void expressions();
    void certificates();
    void demote();
    void lone_rows();
    void rows();
    void budgets();
    void spans();
    void repeat_long();
    void add_row(double lo, double hi);
    /* voxel: the structured rows that belong to one row of A; vpos: the position of a row of A among those in vsel */
    void tables(const Ints& voxel, const Ints& vpos);
    void operator_rows();

    Matrices& M;
    i64 m, n;
    /* the problem */
    const double *q_, *h_, *l_, *u_;
    Vec qd;
    Mask tied;                                  /* columns that are not loose */
    Ints npos, nneg;                            /* entries > 0 and < 0 of a loose column in the rows that are alive */
    /* rows and columns */
    Mask alive, rest, fixed, slack, budv, never, aux, elim, cert, is_sum, lone, plain_reg, level, in_span;
    Vec xfix, h_eff, l_eff;
    /* expressions: id and factor of every row, and the row that holds each expression */
    Mask never0, alive0;
    Ints eid, rep, rep_nz, nz;
    Vec gam, rep_sign;
    /* the loose columns, by rows and by columns; those that may be eliminated (slack | budv) */
    Ints free_col, cand;
    std::vector<i32> cpos;
    Csr C, Ct;
    Ints row_el; Vec row_co;
    /* the structured form */
    Ints ucols, fixed_at, elim_at, sum_rows, srow, row_el_out, sizes, stats;
    std::vector<i32> pos_u, amap;
    Vec side, xfix_at, c_u, numbers;
    Mask kind;
    Hinges par;
    Ints gd_col; Vec gd_val;                    /* the expression of a structured row (-1: none) and its factor */
    Csr Gu;
    Ints a_row, a_ptr; Vec a_sign;              /* row k of A is a_sign[k] G[a_row[k]] on the primary columns */
    Ints g_ptr, g_off, g_row, g_cols; Vec g_t, g_cap, g_L, g_coef, g_vol;
    /* the spans: per group the columns of the two levels, the row that limits their difference and its entry; per member its two
       rows and the size of their entries on the levels; sp_ptr, sp_s, sp_b count the limit as the last member of its group */
    struct Span { i64 hi, lo, row; double c; Ints up, dn; Vec co; };
    std::vector<Span> span;
    Ints lv_ptr, lv_up, lv_dn, lv_hi, lv_lo, lv_row, sp_ptr, sp_first, sp_start;
    Vec lv_co, lv_c, sp_s, sp_b, sp_c, sp_least, sp_most;
    /* the model */
    Vec c_m, lb, ub, mnumbers;
    Ints vsel, other, bcol, vref, msizes, voxel_rows, voxel_ptr, mg_ptr, mg_idx, mg_j, grp_start, grp_stop;
    Vec mg_s, mg_b, mg_c;
    Tables f;
    Csr T, Gum;
};
}  // namespace radopt
