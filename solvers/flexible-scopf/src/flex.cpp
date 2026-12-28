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

// GO Competition Challenge 2: security-constrained optimal power flow with flexible demand.
//   flex case_directory solution_directory [division] [threads] [seconds for the base case] [seconds for the outages]
// 1. base case with continuous controls; 2. units on and off; 3. rounding of ratios, phase shifts and shunts;
// 4. the average state after an outage, with its own starts and stops; 5. every outage, from that state.
#include <filesystem>

#include "joint.hpp"
#include "steps.hpp"

using namespace flex;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "flex case_directory solution_directory [division] [threads] [base seconds] [outage seconds]\n");
    return 2;
  }
  auto arg = [&](int k, double d) { return argc > k ? std::atof(argv[k]) : d; };
  const string dir = argv[1], out = argv[2];
  const int division = (int)arg(3, 1), nt = std::max(1, (int)arg(4, std::thread::hardware_concurrency()));
  const double tb = arg(5, 270), tc = arg(6, 1800);
  const auto t0 = Clock::now();
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const Net N = read_net(dir + "/case.raw", dir + "/case.con", dir + "/case.json");
  const bool write = out != "-";
  if (write) std::filesystem::create_directories(out);
  std::printf("%zu buses, %zu branches, %zu loads, %zu units, %zu outages; division %d, %d threads\n", N.bus.size(),
              N.br.size(), N.load.size(), N.gen.size(), N.ctg.size(), division, nt);

  // base case
  const auto end_base = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(tb));
  const Sol prior = prior_point(N, false);
  const State from = state_of(N, prior);
  const Spec all = free_spec(N, -1, nullptr);
  const bool lines = division > 2;  // branches may be switched
  vector<char> may = all.sw;       // branches that can be in service
  if (lines)
    for (size_t j = 0; j < N.br.size(); ++j) may[j] |= N.br[j].sw;
  vector<std::unique_ptr<Ipm>> P(nt);
  parallel(nt, nt, [&](int k, int) { P[k] = std::make_unique<Ipm>(N, may, 1); });
  auto limit = [&](double share) {  // no solve runs past this share of the time for the base case
    const auto t = t0 + std::chrono::duration_cast<Clock::duration>((end_base - t0) * share);
    for (auto& p : P) p->o.until = t;
    return t;
  };
  limit(0.5);
  Sol base = prior;
  Score sb = score(N, base, -1, nullptr);
  std::printf("%7.1f s  operating point before: %.2f, violation %.1e\n", since(t0), sb.z, sb.viol);
  Trial first = race_from(P, all, from, 1);
  std::printf("%7.1f s  relaxation: status %d, %d iterations\n", since(t0), first.status, first.iters);
  Commit cb(N, P);
  cb.t0 = t0;
  cb.until = limit(0.5);
  cb.slow = 1e-5;  // the joint search goes on
  cb.run(all, first);
  Joint J(N, P, prior, lines);
  J.effort = cb.effort;
  J.cold = from;
  J.t0 = t0;
  J.until = limit(0.6);  // the rest is for the steps
  J.best = J.race_eval({cb.s.on, cb.s.sw}, {cb.s.on, cb.s.sw}, cb.best.x, State(), cb.s);
  if (J.best.b.status == 0) {
    std::printf("%7.1f s  with the state after an average outage: %.2f + %.2f = %.2f\n", since(t0), J.best.z0, J.best.z1,
                J.best.total);
    J.run(lines ? 3 : 1);
    const auto end = J.until;
    J.until = std::min(end, Clock::now() + (end - Clock::now()) * 6 / 10);
    if (lines) J.kicks();
    J.until = end;
    J.explore(lines);
    // the value after an outage at the latest prices
    for (int k = 0; k < 3 && Clock::now() < J.until; ++k) {
      Pair r = J.race_eval(J.best.r0(), J.best.r1(), J.best.a.x, J.best.b.x, J.best.s0);
      if (r.total < J.best.total + 1e-7 * std::fabs(J.best.total)) break;
      J.best = std::move(r);
    }
    cb.s = J.best.s0;
    cb.best = J.best.a;
    std::printf("%7.1f s  units decided: %.2f + %.2f = %.2f\n", since(t0), J.best.z0, J.best.z1, J.best.total);
  }
  limit(1);
  Rounded rb = round_all(N, P, cb.s, cb.best, prior, from, nullptr, 0);
  if (rb.way >= 0) {
    std::printf("%7.1f s  rounded: %.2f\n", since(t0), rb.e.z);
    Steps S(N, P);
    S.t0 = t0;
    S.until = limit(0.95);
    for (auto& p : P) p->o.until = end_base;
    S.improve(rb, nullptr);
  }
  if (rb.way >= 0 && rb.e.z > sb.z) {
    base = rb.y;
    sb = rb.e;
  }
  double fx = 0;
  for (size_t j = 0; j < N.gen.size(); ++j) {
    const Gen& g = N.gen[j];
    if (cb.s.on[j]) fx += g.con * N.dt[0] + (g.on0 ? 0 : g.csu);
    if (!cb.s.on[j] && g.on0) fx += g.csd;
  }
  for (size_t j = 0; j < N.br.size(); ++j)
    if (cb.s.sw[j] != (char)N.br[j].on0) fx += N.br[j].csw;
  std::printf("%7.1f s  base case: %.2f (way %d, relaxed %.2f), violation %.1e, overload %.0f, imbalance %.0f\n", since(t0),
              sb.z, rb.way, (cb.best.value - future_part(N, cb.s, cb.best.x)) * N.dt[0] - fx, sb.viol, sb.over, sb.bus);
  if (write) write_sol(N, base, -1, out);
  const double time_base = since(t0);

  // average state after an outage
  const auto t1 = Clock::now();
  for (auto& p : P) p->o.until = Clock::time_point::max();
  const auto end_ctg = t1 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(tc));
  Spec sa = free_spec(N, -1, &base);
  State sf = rb.t.x;
  Spec fixed = sa;
  if (J.best.b.status == 0 && base.on == J.best.s0.on)
    for (size_t j = 0; j < N.gen.size(); ++j)
      if (fixed.on[j] != J.best.s1.on[j]) {
        fixed.on[j] = J.best.s1.on[j];
        fixed.plo[j] = fixed.phi[j] = 0;
        if (fixed.on[j]) gen_range(N.gen[j], 1, base.on[j], base.p[j], fixed.plo[j], fixed.phi[j]);
      }
  if (J.best.b.status == 0 && base.sw == J.best.s0.sw) fixed.sw = J.best.s1.sw;
  const Spec open = fixed;
  fix_controls(N, base, fixed);
  for (size_t j = 0; j < N.br.size(); ++j)
    if (fixed.sw[j] && !base.sw[j]) fixed.ulo[j] = open.ulo[j], fixed.uhi[j] = open.uhi[j];  // its step was never chosen
  Trial ta = race_from(P, fixed, sf, 0.1);
  if (ta.status && !J.best.b.x.v.empty()) ta = race_from(P, fixed, J.best.b.x, 0.1);
  if (ta.status) {  // a branch that comes back can have a step that does not fit: free the controls
    std::printf("%7.1f s  no solution with the controls of the base case\n", since(t0));
    fixed = open;
    ta = race_from(P, fixed, J.best.b.x.v.empty() ? sf : J.best.b.x, 0.1);
  }
  Commit ca(N, P, &base);
  ca.t0 = t0;
  ca.until = t1 + (end_ctg - t1) / 10;
  ca.run(fixed, ta);
  Sol avg = finish(N, ca.s, ca.best.x, base);
  Score sc = score(N, avg, -1, &base);
  std::printf("%7.1f s  after an average outage: %.2f, violation %.1e\n", since(t0), sc.z, sc.viol);
  Rounded ra = round_all(N, P, [&] {
    Spec q = sa;
    q.on = ca.s.on;
    q.sw = ca.s.sw;
    q.plo = ca.s.plo;
    q.phi = ca.s.phi;
    return q;
  }(), ca.best, base, ca.best.x, &base, 0);
  State start = ca.best.x;
  if (ra.way >= 0) {
    std::printf("%7.1f s  rounded: %.2f\n", since(t0), ra.e.z);
    Steps S(N, P);
    S.t0 = t0;
    S.until = t1 + (end_ctg - t1) / 10;
    S.improve(ra, &base);
  }
  if (ra.way >= 0 && ra.e.z > sc.z) {
    avg = ra.y;
    sc = ra.e;
    start = ra.t.x;
  }
  // never worse than the base case as it is
  if (const Score still = score(N, base, -1, &base); still.viol < 1e-6 && (still.z > sc.z || sc.viol > 1e-6)) {
    std::printf("%7.1f s  the base case as it is does better\n", since(t0));
    avg = base;
    sc = still;
    start = rb.t.x;
  }
  std::printf("%7.1f s  with its own controls: %.2f (way %d), violation %.1e\n", since(t0), sc.z, ra.way, sc.viol);

  // outages
  const int K = (int)N.ctg.size();
  vector<Score> ec(K);
  vector<int> bad(nt, 0);
  vector<double> secs(K);
  parallel(nt, K, [&](int k, int w) {
    const auto ts = Clock::now();
    // two answers without solving: the average state, and the base case as it is
    Sol y = avg;
    ec[k] = score(N, y, k, &base);
    const Score still = score(N, base, k, &base);
    if (ec[k].viol > 1e-6 || (still.viol < 1e-6 && still.z > ec[k].z)) {
      y = base;
      ec[k] = still;
    }
    Trial t;
    if (Clock::now() < end_ctg) {
      P[w]->o.until = end_ctg;
      Sol x;
      Score e;
      t = solve_outage(N, *P[w], k, base, avg, start, x, e, ca.skip, lines);
      if (!x.v.empty() && e.viol < 1e-6 && (e.z > ec[k].z || ec[k].viol > 1e-6)) {
        y = std::move(x);
        ec[k] = e;
      }
    }
    if (t.status) ++bad[w];
    if (write) write_sol(N, y, k, out);
    secs[k] = since(ts);
  });
  double zc = 0, viol = sb.viol, work = 0;
  string what = sb.what;
  int nb = 0;
  for (int b : bad) nb += b;
  for (int k = 0; k < K; ++k) {
    zc += ec[k].z / K;
    work += secs[k];
    if (ec[k].viol > viol) {
      viol = ec[k].viol;
      what = N.ctg[k].label + ": " + ec[k].what;
    }
  }
  std::printf("%7.1f s  outages: mean %.2f, %d not solved, %.2f s each\n", since(t0), zc, nb, work / std::max(K, 1));
  vector<std::pair<double, int>> o;
  for (int k = 0; k < K; ++k) o.push_back({ec[k].z - sc.z, k});
  std::sort(o.begin(), o.end());
  for (int k = 0; k < std::min(K, 5); ++k)
    std::printf("           %s %s: %.2f against the average state\n", N.ctg[o[k].second].label.c_str(),
                N.ctg[o[k].second].gen >= 0 ? "unit" : "branch", o[k].first);
  // the parts of the objective, and the demand (MW) before and in the base case
  auto line = [&](const char* name, auto get) {
    double c = 0;
    for (int k = 0; k < K; ++k) c += get(ec[k]) / K;
    std::printf("%s %.2f %.2f\n", name, get(sb), c);
  };
  line("part benefit", [](const Score& e) { return e.benefit; });
  line("part generation", [](const Score& e) { return e.energy; });
  line("part running", [](const Score& e) { return e.on; });
  line("part starts", [](const Score& e) { return e.start; });
  line("part switching", [](const Score& e) { return e.sw; });
  line("part overload", [](const Score& e) { return e.over; });
  line("part imbalance", [](const Score& e) { return e.bus; });
  double now = 0, met = 0;
  for (size_t j = 0; j < N.load.size(); ++j) {
    now += N.load[j].p0 * N.s;
    met += N.load[j].p0 * base.t[j] * N.s;
  }
  std::printf("demand %.2f %.2f\n", now, met);
  std::printf("objective %.4f base %.4f outages %.4f violation %.2e %s seconds %.1f %.1f\n", sb.z + zc, sb.z, zc, viol,
              what.c_str(), time_base, since(t1));
}
