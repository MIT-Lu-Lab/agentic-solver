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

// TNTP input files. All of this is file I/O and is excluded from the reported solve time.
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

struct Instance {
    int zones = 0, nodes = 0, links = 0, first_thru = 1;
    std::vector<int> tail, head;                                 // 0-based
    std::vector<double> cap, length, fft, b, power, toll;
    struct Trip { int o, d; double q; };
    std::vector<Trip> trips;                                     // q > 0 and o != d, sorted by origin
};

namespace tntp {
inline std::string slurp(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string s;
    std::fseek(f, 0, SEEK_END);
    s.resize(std::ftell(f));
    std::rewind(f);
    size_t n = std::fread(s.data(), 1, s.size(), f);
    std::fclose(f);
    s.resize(n);
    return s;
}
inline double meta(const std::string& s, const char* key, double missing) {
    size_t p = s.find(key);
    if (p == std::string::npos || p > s.find("<END OF METADATA>")) return missing;
    return std::strtod(s.c_str() + p + std::strlen(key), nullptr);
}
inline const char* body(const std::string& s) {
    size_t p = s.find("<END OF METADATA>");
    if (p == std::string::npos) throw std::runtime_error("missing <END OF METADATA>");
    return s.c_str() + p + 17;
}
}  // namespace tntp

inline Instance read_instance(const std::string& net, const std::string& trips) {
    Instance I;
    std::string s = tntp::slurp(net);
    I.zones = (int)tntp::meta(s, "<NUMBER OF ZONES>", 0);
    I.nodes = (int)tntp::meta(s, "<NUMBER OF NODES>", 0);
    I.first_thru = (int)tntp::meta(s, "<FIRST THRU NODE>", 1);
    int expect = (int)tntp::meta(s, "<NUMBER OF LINKS>", 0);
    for (const char* p = tntp::body(s); *p;) {
        const char* e = std::strchr(p, '\n');
        if (!e) e = p + std::strlen(p);
        double x[9];
        int k = 0;
        for (const char* q = p; k < 9 && q < e;) {
            while (q < e && (std::isspace((unsigned char)*q) || *q == ';')) ++q;
            if (q >= e || *q == '~') break;
            char* r;
            x[k] = std::strtod(q, &r);
            if (r == q) break;
            q = r;
            ++k;
        }
        if (k >= 7) {
            for (; k < 9; ++k) x[k] = 0;
            I.tail.push_back((int)x[0] - 1);
            I.head.push_back((int)x[1] - 1);
            I.cap.push_back(x[2]);
            I.length.push_back(x[3]);
            I.fft.push_back(x[4]);
            I.b.push_back(x[5]);
            I.power.push_back(x[6]);
            I.toll.push_back(x[8]);
            if (I.tail.back() < 0 || I.tail.back() >= I.nodes || I.head.back() < 0 || I.head.back() >= I.nodes)
                throw std::runtime_error("link end point out of range");
        }
        p = *e ? e + 1 : e;
    }
    I.links = (int)I.tail.size();
    if (I.links != expect) throw std::runtime_error("number of links differs from the header");

    s = tntp::slurp(trips);
    int o = -1;
    for (const char* p = tntp::body(s); *p;) {
        if (*p == '~') {
            while (*p && *p != '\n') ++p;
        } else if (*p == 'O' || *p == 'o') {
            while (std::isalpha((unsigned char)*p)) ++p;
            char* r;
            o = (int)std::strtol(p, &r, 10) - 1;
            p = r;
        } else if (std::isdigit((unsigned char)*p)) {
            char* r;
            int d = (int)std::strtol(p, &r, 10) - 1;
            for (p = r; *p == ' ' || *p == '\t' || *p == ':';) ++p;
            double q = std::strtod(p, &r);
            if (r == p) throw std::runtime_error("bad trip table");
            p = r;
            if (o < 0 || o >= I.zones || d < 0 || d >= I.zones) throw std::runtime_error("zone out of range");
            if (q > 0 && o != d) I.trips.push_back({o, d, q});
        } else ++p;
    }
    std::stable_sort(I.trips.begin(), I.trips.end(), [](const auto& a, const auto& b) { return a.o < b.o; });
    return I;
}
