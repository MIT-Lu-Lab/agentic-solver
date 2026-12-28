// Usage: test_aps [small|random|edge|dual|warm|invalid|threads]   (no argument: all)
//
// Objective, violation and a lower bound are recomputed here from the problem data, so a bug
// in the solver's own certificate cannot hide itself.
#include "aps.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { ++failures; std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

struct Instance {
    int n, T, nf;
    double kappa, b, gross = 1;
    std::vector<double> alpha, D, X, Sigma, spread, impact, w0, wt, lb, ub;
    bool terminal;
    aps_problem c() const {
        return {n, T, nf, kappa, b, gross, alpha.data(), D.data(), X.data(), Sigma.data(), spread.data(), impact.data(),
                w0.data(), terminal ? wt.data() : nullptr, lb.data(), ub.data()};
    }
};

// Shaped like the market data: small alphas, exposures of order one, uniform start.
Instance make(int n, int T, int nf, bool terminal, double kappa, double b, unsigned seed) {
    std::mt19937 g(seed);
    std::normal_distribution<double> N;
    std::uniform_real_distribution<double> U;
    Instance p{n, T, nf, kappa, b};
    p.terminal = terminal;
    p.wt.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        p.alpha.push_back(0.02 * N(g));
        p.D.push_back(std::pow(0.1 + 0.5 * U(g), 2));
        p.w0.push_back(1.0 / n);
    }
    for (int i = 0; i < n * nf; ++i) p.X.push_back(N(g) + (i < n ? 1.0 : 0.0));
    std::vector<double> L(nf * nf);
    for (auto &x : L) x = 0.1 * N(g);
    p.Sigma.assign(nf * nf, 0.0);
    for (int i = 0; i < nf; ++i)
        for (int j = 0; j < nf; ++j) {
            for (int k = 0; k < nf; ++k) p.Sigma[i * nf + j] += L[i * nf + k] * L[j * nf + k];
            if (i == j) p.Sigma[i * nf + j] += 1e-3;
        }
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < n; ++i) {
            p.spread.push_back(0.002 * U(g) / T);
            p.impact.push_back(0.02 * std::pow(10, -2 * U(g)));
        }
    p.lb.assign(nf + 1, -0.1); p.ub.assign(nf + 1, 0.1);
    p.lb[0] = -1e-3; p.ub[0] = 1e-3;
    if (terminal) {  // box spanned by the exposures of w0 and of the zero target
        p.lb[0] = 0; p.ub[0] = 1;
        for (int k = 0; k < nf; ++k) {
            double e = 0;
            for (int i = 0; i < n; ++i) e += p.X[k * n + i] / n;
            p.lb[k + 1] = std::min(e, 0.0); p.ub[k + 1] = std::max(e, 0.0);
        }
    }
    return p;
}

double objective(const Instance &p, const std::vector<double> &w) {
    double f = 0;
    for (int t = 0; t < p.T; ++t) {
        std::vector<double> u(p.nf, 0.0);
        for (int i = 0; i < p.n; ++i) {
            const double x = w[t * p.n + i], d = std::fabs(x - (t ? w[(t - 1) * p.n + i] : p.w0[i]));
            f += -p.alpha[i] * x + p.kappa * p.D[i] * x * x + p.spread[t * p.n + i] * d + p.impact[t * p.n + i] * std::pow(d, p.b);
            for (int k = 0; k < p.nf; ++k) u[k] += p.X[k * p.n + i] * x;
        }
        for (int k = 0; k < p.nf; ++k)
            for (int h = 0; h < p.nf; ++h) f += p.kappa * u[k] * p.Sigma[k * p.nf + h] * u[h];
    }
    return f;
}

double violation(const Instance &p, const std::vector<double> &w) {
    double v = 0;
    for (int t = 0; t < p.T; ++t) {
        double l1 = 0;
        std::vector<double> e(p.nf + 1, 0.0);
        for (int i = 0; i < p.n; ++i) {
            const double x = w[t * p.n + i];
            l1 += std::fabs(x); e[0] += x;
            for (int k = 0; k < p.nf; ++k) e[k + 1] += p.X[k * p.n + i] * x;
            if (p.terminal && t == p.T - 1) v = std::max(v, std::fabs(x - p.wt[i]));
        }
        v = std::max(v, l1 - p.gross);
        for (int k = 0; k <= p.nf; ++k) v = std::max({v, p.lb[k] - e[k], e[k] - p.ub[k]});
    }
    return v;
}

aps_result solve(const Instance &p, std::vector<double> &w, int threads = 1, double tol = 1e-8, int method = APS_AUTO) {
    aps_problem c = p.c();
    aps_options o; aps_default_options(&o);
    o.threads = threads; o.tol_gap = o.tol_feas = tol; o.method = method;
    aps_result r;
    w.assign(size_t(p.n) * p.T, 0.0);
    aps_solve(&c, &o, w.data(), &r);
    return r;
}

// Solve, then check the reported numbers and that no feasible nearby point beats the bound.
void verify(const Instance &p, const char *name, int method = APS_AUTO) {
    if (p.T == 1 && method == APS_AUTO) verify(p, name, APS_IPM);
    std::vector<double> w;
    const aps_result r = solve(p, w, 1, 1e-8, method);
    CHECK(r.status == APS_OPTIMAL, "%s status %d after %d its, gap %g viol %g", name, r.status, r.iterations, r.pobj - r.dobj, r.viol);
    const double f = objective(p, w), sc = std::max(1.0, std::fabs(f));
    CHECK(std::fabs(f - r.pobj) <= 1e-10 * sc, "%s objective %.14g reported %.14g", name, f, r.pobj);
    CHECK(violation(p, w) <= 1e-7, "%s violation %g", name, violation(p, w));
    CHECK(r.dobj <= f + 1e-10 * sc, "%s bound above objective", name);

    // Moving toward another feasible point must not go below the claimed lower bound.
    std::vector<double> other;
    Instance q = p;
    std::mt19937 g(99);
    std::normal_distribution<double> N;
    for (int rep = 0; rep < 3; ++rep) {
        for (auto &x : q.alpha) x += 0.005 * N(g);
        if (solve(q, other).status != APS_OPTIMAL) continue;
        for (double s : {1.0, 0.1, 1e-2, 1e-3, 1e-4}) {
            std::vector<double> z(w);
            for (size_t i = 0; i < z.size(); ++i) z[i] += s * (other[i] - w[i]);
            CHECK(objective(p, z) >= r.dobj - 1e-7 * sc, "%s feasible point %.12g below bound %.12g", name, objective(p, z), r.dobj);
        }
    }
}

// Two assets, no factors: compare with a fine grid search.
void test_small() {
    Instance p = make(2, 1, 0, false, 0.5, 1.5, 3);
    p.alpha = {0.05, -0.03}; p.D = {0.04, 0.09}; p.w0 = {0.2, -0.1}; p.spread = {0.001, 0.002}; p.impact = {0.01, 0.02};
    p.lb = {-0.05}; p.ub = {0.3};
    std::vector<double> w, z(2);
    const aps_result r = solve(p, w);
    double best = 1e9;
    for (int i = -1000; i <= 1000; ++i)
        for (int j = -1000; j <= 1000; ++j) {
            z = {i * 1e-3, j * 1e-3};
            if (violation(p, z) <= 1e-12) best = std::min(best, objective(p, z));
        }
    CHECK(r.status == APS_OPTIMAL, "status %d", r.status);
    CHECK(r.dobj <= best + 1e-12 && r.pobj <= best + 1e-9 && r.pobj >= best - 1e-4, "solver %.10g grid %.10g", r.pobj, best);
}

void test_random() {
    int id = 0;
    for (int n : {10, 65, 700})
        for (int T : {1, 2, 5, 12})
            for (double kappa : {1e-3, 0.1, 100.0})
                for (double b : {1.2, 1.5, 2.0}) {
                    const bool terminal = T > 1 && id % 3 != 0;
                    char name[96];
                    std::snprintf(name, sizeof name, "n=%d T=%d kappa=%g b=%g terminal=%d", n, T, kappa, b, terminal);
                    verify(make(n, T, id % 2 ? 6 : 3, terminal, kappa, b, 100 + id), name);
                    ++id;
                }
}

void test_edge() {
    for (int T : {1, 6}) {
        Instance p = make(200, T, 4, T > 1, 0.1, 1.5, 7);
        Instance q = p; std::fill(q.spread.begin(), q.spread.end(), 0.0); verify(q, "zero spread");
        q = p; std::fill(q.impact.begin(), q.impact.end(), 0.0); verify(q, "zero impact");
        q = p; q.kappa = 0; verify(q, "zero risk");
        q = p; std::fill(q.alpha.begin(), q.alpha.end(), 0.0); verify(q, "zero alpha");
        q = p; for (auto &x : q.lb) x = -INFINITY; for (auto &x : q.ub) x = INFINITY; verify(q, "no exposure bounds");
        if (T == 1) { q = p; q.lb[0] = q.ub[0] = 0; q.lb[2] = q.ub[2] = 0.05; verify(q, "equality exposures"); }
        q = p; q.gross = 3; verify(q, "gross 3");
        if (T == 1) { q = p; for (auto &x : q.lb) x = 0.05; for (auto &x : q.ub) x = 0.06; verify(q, "box away from zero"); }
    }
    Instance p = make(50, 1, 3, true, 0.1, 1.5, 8);  // only the fixed target remains
    std::vector<double> w;
    const aps_result r = solve(p, w);
    CHECK(r.status == APS_OPTIMAL && std::fabs(r.pobj - objective(p, w)) < 1e-12, "T=1 with target");
}

// Single period: the dual Newton method must handle these itself, and since both methods claim
// rigorous bounds, neither bound may exceed the other method's objective.
void test_dual() {
    int id = 0;
    for (int n : {10, 65, 700, 3000})
        for (double b : {1.01, 1.05, 1.2, 1.5, 1.8, 2.0})
            for (double kappa : {0.01, 0.1, 10.0})
                for (int start = 0; start < 4; ++start) {
                    Instance p = make(n, 1, id % 2 ? 6 : 3, false, kappa, b, 500 + id);
                    if (start == 1) for (int i = 0; i < n; ++i) p.w0[i] *= i % 3 - 1.0;               // long, short, flat
                    if (start == 2) std::fill(p.w0.begin(), p.w0.end(), 0.0);
                    if (start == 3) for (int i = 0; i < n; ++i) p.w0[i] = i % 7 ? 0.0 : -3.0 / n;
                    char name[96];
                    std::snprintf(name, sizeof name, "n=%d b=%g kappa=%g start=%d", n, b, kappa, start);
                    std::vector<double> w, wi;
                    const aps_result d = solve(p, w), i = solve(p, wi, 1, 1e-8, APS_IPM);
                    CHECK(d.status == APS_OPTIMAL && d.method == APS_DUAL_NEWTON, "%s status %d method %d", name, d.status, d.method);
                    CHECK(i.status == APS_OPTIMAL && i.method == APS_IPM, "%s status %d method %d", name, i.status, i.method);
                    const double fd = objective(p, w), fi = objective(p, wi), sc = std::max(1.0, std::fabs(fi));
                    CHECK(std::fabs(fd - d.pobj) <= 1e-12 * sc, "%s objective %.14g reported %.14g", name, fd, d.pobj);
                    CHECK(violation(p, w) <= 2e-9, "%s violation %g", name, violation(p, w));
                    CHECK(violation(p, wi) > 1e-13 || d.dobj <= fi + 1e-13 * sc, "%s dual bound %.15g above a feasible objective %.15g", name, d.dobj, fi);
                    CHECK(i.dobj <= fd + 1e-8 * sc, "%s interior-point bound %.15g above %.15g", name, i.dobj, fd);
                    ++id;
                }
}

aps_result solve_warm(const Instance &p, std::vector<double> &dual, std::vector<double> &w) {
    const aps_problem c = p.c();
    aps_result r;
    w.assign(size_t(p.n) * p.T, 0.0);
    aps_solve_warm(&c, nullptr, dual.data(), w.data(), &r);
    return r;
}

void test_warm() {
    Instance p = make(3000, 1, 6, false, 0.1, 1.5, 40);
    std::vector<double> w, dual(p.nf + 2, 0.0);
    const aps_result cold = solve(p, w), first = solve_warm(p, dual, w), again = solve_warm(p, dual, w);
    CHECK(first.pobj == cold.pobj && first.iterations == cold.iterations, "zero multipliers are not a cold start");
    CHECK(dual[p.nf + 1] > 0, "no multipliers returned");
    CHECK(again.status == APS_OPTIMAL && again.iterations == 0, "restart at the solution took %d iterations", again.iterations);

    // A sequence of similar problems: same answers as from scratch, in fewer iterations (4 against
    // 6.7 on average here, where every alpha moves by 2.5% of their spread at each step).
    std::mt19937 g(41);
    std::normal_distribution<double> N;
    int warm_its = 0, cold_its = 0;
    for (int k = 0; k < 20; ++k) {
        for (auto &x : p.alpha) x += 0.0005 * N(g);
        const aps_result a = solve_warm(p, dual, w), c = solve(p, w);
        CHECK(a.status == APS_OPTIMAL && std::fabs(a.pobj - c.pobj) <= 2e-8, "step %d warm %.12g cold %.12g", k, a.pobj, c.pobj);
        warm_its += a.iterations; cold_its += c.iterations;
    }
    CHECK(4 * warm_its < 3 * cold_its, "warm %d iterations, cold %d", warm_its, cold_its);

    // Useless starting points must not change the answer.
    const aps_result ref = solve(p, w);
    for (double bad : {1e6, -1e6, 1e-300, 1e300, double(NAN), double(INFINITY)}) {
        std::vector<double> z(p.nf + 2, bad);
        const aps_result r = solve_warm(p, z, w);
        CHECK(r.status == APS_OPTIMAL && std::fabs(r.pobj - ref.pobj) <= 2e-8 && violation(p, w) <= 2e-9, "start %g: status %d obj %.12g vs %.12g", bad, r.status, r.pobj, ref.pobj);
    }

    // Multi-period problems do not use the multipliers: they must come back as zeros.
    const Instance m = make(100, 4, 3, true, 0.1, 1.5, 42);
    dual.assign(m.nf + 2, 1.0);
    const aps_result r = solve_warm(m, dual, w);
    CHECK(r.status == APS_OPTIMAL && r.method == APS_IPM, "multi-period status %d method %d", r.status, r.method);
    CHECK(std::all_of(dual.begin(), dual.end(), [](double x) { return x == 0; }), "stale multipliers");
}

void test_invalid() {
    std::vector<double> w;
    const Instance p = make(20, 1, 2, false, 0.1, 1.5, 1);
    Instance q = p; q.lb[0] = 1; q.ub[0] = 0; CHECK(solve(q, w).status == APS_INVALID, "crossed bounds");
    q = p; q.alpha[3] = NAN; CHECK(solve(q, w).status == APS_INVALID, "NaN");
    q = p; q.spread[3] = -1; CHECK(solve(q, w).status == APS_INVALID, "negative spread");
    q = p; q.D[3] = -1; CHECK(solve(q, w).status == APS_INVALID, "negative variance");
    q = p; q.w0[3] = INFINITY; CHECK(solve(q, w).status == APS_INVALID, "infinite start");
    q = p; q.gross = 0; CHECK(solve(q, w).status == APS_INVALID, "zero gross bound");
    q = p; q.b = 2.5; CHECK(solve(q, w).status == APS_INVALID, "b > 2");
    q = p; q.n = 0; CHECK(solve(q, w).status == APS_INVALID, "no stocks");
    q = p; q.b = 1; CHECK(solve(q, w).status == APS_INVALID, "b = 1");
    q = p; q.lb[0] = 1.5; q.ub[0] = 2; CHECK(solve(q, w).status == APS_INVALID, "net above gross");
    q = p; q.lb = {0.9, -0.1, -0.1}; q.ub = {1.0, -0.09, -0.09};  // may or may not be feasible: must not claim a bad optimum
    const aps_result r = solve(q, w);
    CHECK(r.status != APS_OPTIMAL || violation(q, w) <= 1e-7, "claimed optimum violates constraints");

    q = make(50, 4, 3, true, 0.1, 1.5, 9); q.wt[0] = 1.5;
    CHECK(solve(q, w).status == APS_INVALID, "target outside the gross bound");

    // A run cut short must still report the numbers of the point it returns.
    q = make(300, 5, 4, true, 0.1, 1.5, 10);
    aps_problem c = q.c();
    for (int its : {1, 5, 12}) {
        aps_options o; aps_default_options(&o);
        o.threads = 1; o.max_iter = its;
        aps_result e;
        w.assign(size_t(q.n) * q.T, 0.0);
        aps_solve(&c, &o, w.data(), &e);
        CHECK(e.status == APS_MAX_ITER && std::fabs(e.pobj - objective(q, w)) < 1e-10, "its=%d status %d obj %g vs %g", its, e.status, e.pobj, objective(q, w));
        CHECK(e.dobj <= e.pobj + 1e-9 || e.viol > 1e-9, "its=%d bound above a feasible objective", its);
    }
    // Contradictory exposure bounds within the implied range: no point satisfies them.
    q = make(100, 1, 2, false, 0.1, 1.5, 11);
    for (int i = 0; i < q.n; ++i) q.X[q.n + i] = q.X[i];
    q.lb = {-1, 0.1, -0.2}; q.ub = {1, 0.2, -0.1};
    c = q.c();
    aps_result e;
    w.assign(q.n, 0.0);
    aps_solve(&c, nullptr, w.data(), &e);
    CHECK(e.status == APS_MAX_ITER || e.status == APS_NUMERICAL, "infeasible problem returned status %d", e.status);
    CHECK(std::isfinite(e.pobj) && std::fabs(e.pobj - objective(q, w)) < 1e-8 * (1 + std::fabs(e.pobj)), "infeasible: obj %g vs %g", e.pobj, objective(q, w));
}

void test_threads() {
    const Instance p = make(3000, 8, 6, true, 0.1, 1.5, 5);
    std::vector<double> w1, w2;
    const aps_result r1 = solve(p, w1, 1);
    for (int th : {2, 3, 8}) {
        const aps_result r2 = solve(p, w2, th);
        CHECK(r1.iterations == r2.iterations && !std::memcmp(w1.data(), w2.data(), w1.size() * 8), "threads=%d changes the result", th);
    }
    // Many short solves, oversubscribed and from several callers at once.
    const Instance s = make(400, 3, 4, true, 0.1, 1.5, 6);
    solve(s, w1, 1);
    std::atomic<int> wrong{0};
    std::vector<std::thread> callers;
    for (int k = 0; k < 3; ++k)
        callers.emplace_back([&] {
            std::vector<double> w;
            for (int rep = 0; rep < 60; ++rep) {
                solve(s, w, 2 + rep % 15);
                if (std::memcmp(w1.data(), w.data(), w1.size() * 8)) ++wrong;
            }
        });
    for (auto &c : callers) c.join();
    CHECK(wrong == 0, "%d of 180 concurrent solves differ", wrong.load());
}

int main(int argc, char **argv) {
    const std::string s = argc > 1 ? argv[1] : "";
    if (s.empty() || s == "small") test_small();
    if (s.empty() || s == "random") test_random();
    if (s.empty() || s == "edge") test_edge();
    if (s.empty() || s == "dual") test_dual();
    if (s.empty() || s == "warm") test_warm();
    if (s.empty() || s == "invalid") test_invalid();
    if (s.empty() || s == "threads") test_threads();
    std::printf("%s\n", failures ? "FAILED" : "ok");
    return failures != 0;
}
