// Every job of a region must run exactly once and no other index may be called, while the number
// of threads in use changes from one session to the next and threads are descheduled at random.
#include "pool.h"

#include <sys/wait.h>

#include <cstdio>
#include <vector>

// A forked child can use a pool of its own, or just end.
static bool fork_works(bool use) {
    auto run = [] {
        Pool::Session session(Pool::get(4));
        session.p.run(64, [](int) {});
    };
    run();
    const pid_t child = fork();
    if (child == 0) {
        alarm(10);  // ends a child that hangs
        if (use) run();
        exit(0);
    }
    int status;
    waitpid(child, &status, 0);
    return status == 0;
}

int main() {
    if (!fork_works(false) || !fork_works(true)) {
        std::printf("FAILED: a forked child does not finish\n");
        return 1;
    }
    std::atomic<int> bad{0};
    auto caller = [&](unsigned seed) {
        std::vector<int> hits(Pool::MAX_JOBS);
        for (int rep = 0; rep < 4000; ++rep) {
            seed = seed * 1664525u + 1013904223u;
            const int threads = 1 + int(seed >> 16) % 12;
            Pool &pool = Pool::get(threads);
            Pool::Session session(pool);
            for (int r = 0; r < 4; ++r) {
                const int n = 1 + int(seed >> (8 + r)) % 64;
                std::fill(hits.begin(), hits.end(), 0);
                std::atomic<int> outside{0};
                pool.run(n, [&](int j) {
                    if (j < 0 || j >= n) { ++outside; return; }
                    ++hits[j];
                });
                for (int j = 0; j < n; ++j) if (hits[j] != 1) ++bad;
                if (outside) ++bad;
            }
        }
    };
    std::vector<std::thread> callers;
    for (unsigned k = 0; k < 4; ++k) callers.emplace_back(caller, 17 + k);
    for (auto &c : callers) c.join();
    std::printf(bad ? "FAILED: %d bad regions\n" : "ok\n", bad.load());
    return bad != 0;
}
