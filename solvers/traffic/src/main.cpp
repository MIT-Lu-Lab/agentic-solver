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

#include <sched.h>
#include <unistd.h>
#include <cstdlib>
#include <string>
#include "export.hpp"

// One allowed core per thread, starting with the current one. Without this, two threads can share a core and wait for each
// other at every barrier. OpenMP reads its settings when a program starts, so set them and start again. Settings of the
// user come first.
static void pin(int threads, char** argv) {
    cpu_set_t may;
    if (threads == 1 || std::getenv("OMP_PROC_BIND") || sched_getaffinity(0, sizeof may, &may) || CPU_COUNT(&may) < threads) return;
    const int here = std::max(0, sched_getcpu());
    std::string places;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        const int c = (here + i) % CPU_SETSIZE;
        if (CPU_ISSET(c, &may)) places += (places.empty() ? "{" : ",{") + std::to_string(c) + "}";
    }
    setenv("OMP_PLACES", places.c_str(), 1);
    setenv("OMP_PROC_BIND", "close", 1);
    execv("/proc/self/exe", argv);                       // returns only if it fails; then go on without
}

int main(int argc, char** argv) {
    std::string net, trips, flows;
    double toll = 0, dist = 0;
    Params P;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto val = [&] { if (++i >= argc) { std::fprintf(stderr, "missing value for %s\n", s.c_str()); std::exit(2); } return std::atof(argv[i]); };
        if (s == "--toll") toll = val();
        else if (s == "--dist") dist = val();
        else if (s == "--rg") P.target = val();
        else if (s == "--threads") P.threads = (int)val();
        else if (s == "--time-limit") P.time_limit = val();
        else if (s == "--sweeps") P.sweeps = (int)val();
        else if (s == "--direct") P.direct_until = val();
        else if (s == "--refresh") P.refresh = (int)val();
        else if (s == "--rounds") P.rounds = (int)val();
        else if (s == "--near") P.near = val();
        else if (s == "--grain") P.grain = val();
        else if (s == "--seed") P.seed = (unsigned)val();
        else if (s == "-v") P.verbose = true;
        else if (s == "--out") { if (++i < argc) flows = argv[i]; }
        else if (net.empty()) net = s;
        else trips = s;
    }
    pin(P.threads, argv);
    Instance I = read_instance(net, trips);
    auto t = Solver::now();
    Core g = build_core(I, toll, dist, P.threads, P.seed);
    double t_core = Solver::since(t);
    // more threads than this only wait for each other
    P.threads = std::min(P.threads, 1 + int(std::min(1e6, double(g.origins.size()) * g.m / P.grain)));
    Solver s(g, P);
    double t_setup = Solver::since(t);
    Result r = s.solve(t);
    std::printf("{\"time_s\": %.6f, \"rg\": %.6e, \"iterations\": %d, \"converged\": %s, \"core_s\": %.4f, \"setup_s\": %.4f, \"init_s\": %.4f, \"threads\": %d}\n",
        r.time, r.rg, r.iterations, r.converged ? "true" : "false", t_core, t_setup, r.init_time, P.threads);
    std::fflush(stdout);
    if (!flows.empty()) export_flows(flows, I, g, s);
    return r.converged ? 0 : 1;
}
