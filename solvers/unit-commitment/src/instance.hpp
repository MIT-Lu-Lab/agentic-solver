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

// Unit commitment instance, with the semantics of UnitCommitment.jl's default MILP.
// Production is modeled above minimum: p[t] = pmin[t]*u[t] + x[t], 0 <= x[t] <= cap[t].
#pragma once
#include <string>
#include <vector>

namespace uc {

constexpr double kInf = 1e20;
constexpr int kEdge = 3;           // largest number of periods told apart after a start or before a stop

struct Unit {
  std::string name;
  int bus = 0;
  bool must_run = false;
  bool reserve = false;           // may provide spinning reserve
  int min_up = 1, min_down = 1;   // periods
  int init_status = 1;            // >0: periods already on, <0: periods already off
  double init_power = 0;
  int K = 0;                      // number of cost segments above minimum
  std::vector<double> pmin, cap;  // [T]
  std::vector<double> c0;         // [T] cost of running at minimum
  std::vector<double> seg_mw, seg_cost;  // [T*K]
  std::vector<int> su_delay;      // startup categories, increasing delay and cost
  std::vector<double> su_cost;
  std::vector<double> su_after;   // [T+1] startup_cost(d)
  std::vector<signed char> fixed;  // [T] -1 free, 0/1 forced commitment

  // Limits on x and on q = x + reserve, derived from the ramp/startup/shutdown data.
  // Continuing from t-1 to t: q[t] <= x[t-1] + ru[t], q[t-1] <= x[t] + rd[t].
  std::vector<double> ru, rd;     // [T]; entry 0 refers to the initial state x0
  std::vector<double> start_q;    // [T] limit on q in the first period on
  std::vector<double> stop_x;     // [T] limit on x in the last period before shutting down (<0: cannot stop)
  std::vector<double> stop_q;     // [T] limit on q in the last period before shutting down
  double x0 = 0;                  // initial power above pmin[0] (only if initially on)
  bool can_stop_at_0 = true;      // may an initially-on unit be off in period 0
  int first_off = 0;              // earliest period an initially-on unit may be off
  int first_on = 0;               // earliest period an initially-off unit may be on
  bool scalar = false;            // no ramp, startup or shutdown limit can ever bind
  // Shortly after a start and shortly before a stop, ramping keeps x and q below cap. This matters in
  // the first `edge_up` periods on and in the last `edge_down` ones; min_up >= edge_up + edge_down, so a
  // period is never both.
  int edge_up = 0, edge_down = 0;
  double start_limit(int t, int j) const {  // on q[t] in the j-th period on (j >= 1)
    double q = start_q[t - j + 1];
    for (int r = t - j + 2; r <= t; ++r) q += ru[r];
    return q < cap[t] ? (q > 0 ? q : 0) : cap[t];
  }
  // On x[t] in the j-th last period on, t + j being the first one off; or on q[t], which the shutdown
  // limit does not restrict in the very last period.
  double stop_limit(int t, int j, bool with_reserve) const {
    if (with_reserve && j == 1) return stop_q[t] < cap[t] ? stop_q[t] : cap[t];
    double q = stop_x[t + j - 1] < stop_q[t + j - 1] ? stop_x[t + j - 1] : stop_q[t + j - 1];
    for (int r = t + 1; r < t + j; ++r) q += rd[r];
    return q < cap[t] ? (q > 0 ? q : 0) : cap[t];
  }

  bool init_on() const { return init_status > 0; }
  // Startup cost after `d` periods offline.
  double startup_cost(int d) const {
    int S = int(su_delay.size());
    if (d < su_delay[0]) return su_cost[S - 1];
    int s = 0;
    while (s + 1 < S && su_delay[s + 1] <= d) ++s;
    return su_cost[s];
  }
};

struct Line {
  std::string name;
  int from = 0, to = 0;
  double susceptance = 0;
  std::vector<double> normal, emergency, penalty;  // [T]
};

struct Instance {
  std::string name;
  int T = 0;
  int nbus = 0;
  std::vector<std::string> bus_names;
  std::vector<double> load;        // [nbus*T]
  std::vector<double> demand;      // [T] total load
  std::vector<double> reserve;     // [T] spinning reserve requirement (0 if none)
  std::vector<double> curtail_cost;  // [T]
  std::string reserve_name;
  std::vector<Unit> units;
  std::vector<int> twin;           // [units] the first unit with the same data (and bus, if there are lines)
  std::vector<std::vector<int>> kin;  // [units] of a first unit: all units with its data, in ascending order
  std::vector<Line> lines;
  std::vector<int> outages;        // lines with an N-1 contingency
};

void derive_tables(Unit& g, int T);  // sets su_after, edge_up and edge_down from the other data

// Throws std::runtime_error on malformed or unsupported input.
Instance read_instance(const std::string& path);

}  // namespace uc
