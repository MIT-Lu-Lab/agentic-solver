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

// Fork-join thread pool for regions that last tens of microseconds.
//
// OpenMP runtimes make every region wait for every thread. If one thread is not scheduled (at
// startup, or when other processes share the cores) the others spin and a millisecond solve can
// take a second. Here a region is a set of jobs claimed one by one. Each thread does its own static
// share, and takes over unclaimed jobs of others only after waiting as long as its share took:
// normally data stays with its thread (moving a job's dirty cache lines costs more than the job),
// but an absent thread cannot stall the region. Waiting threads yield their core.
//
// Threads are kept between solves, asleep, because freshly created ones are often badly placed.
// Each calling thread owns its pool (Pool::get), so concurrent solves do not interact.
//
// The kernel tends to leave two yielding threads on one core even when others are idle, which
// doubles the solve time. Workers therefore check for that and move themselves (see separate()).
#pragma once

#include <immintrin.h>
#include <sched.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

class Pool {
public:
    static constexpr int MAX_JOBS = 1024;

    explicit Pool(int threads) : size(threads), nt(threads), pid(getpid()), claim(new std::atomic<uint64_t>[MAX_JOBS]) {
        for (int i = 0; i < MAX_JOBS; ++i) claim[i].store(0, std::memory_order_relaxed);
        for (auto &c : cpu) c.store(-1, std::memory_order_relaxed);
        try {
            for (int t = 1; t < size; ++t) workers.emplace_back([this, t] { loop(t); });
        } catch (const std::system_error &) {
            // Fewer threads than requested: the remaining ones claim all jobs.
        }
    }
    ~Pool() {
        { std::lock_guard<std::mutex> g(m); stop = true; }
        cv.notify_all();
        for (auto &w : workers) w.join();
    }
    Pool(const Pool &) = delete;

    // The workers do not exist in a forked child, and destroying what they wait on would wait for them forever.
    // So a child leaves the pool of its parent alone.
    struct Delete {
        void operator()(Pool *p) const { if (p->pid == getpid()) delete p; }
    };

    // The calling thread's pool, with at least `threads` threads of which run() uses `threads`.
    static Pool &get(int threads) {
        static thread_local std::unique_ptr<Pool, Delete> pool;
        if (!pool || pool->size < threads || pool->pid != getpid()) { pool.reset(); pool.reset(new Pool(threads)); }
        pool->nt = threads;
        return *pool;
    }

    // Workers stay awake while a Session exists.
    struct Session {
        Pool &p;
        explicit Session(Pool &p_) : p(p_) {
            if (p.nt == 1) return;
            { std::lock_guard<std::mutex> g(p.m); p.active.store(p.nt, std::memory_order_release); }
            p.cv.notify_all();
        }
        ~Session() { p.active.store(0, std::memory_order_release); }
        Session(const Session &) = delete;
    };

    static int available() {
        cpu_set_t set;
        return sched_getaffinity(0, sizeof set, &set) == 0 ? CPU_COUNT(&set) : 1;
    }

    // Calls f(j) once for each j in [0, n), n <= MAX_JOBS, and returns when all calls have finished.
    template <class F>
    void run(int n, F &&f) {
        if (nt == 1 || n == 1) {
            for (int j = 0; j < n; ++j) f(j);
            return;
        }
        using Fn = std::remove_reference_t<F>;
        fn.store([](void *c, int j) { (*static_cast<Fn *>(c))(j); }, std::memory_order_relaxed);
        ctx.store(const_cast<void *>(static_cast<const void *>(&f)), std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        const uint64_t tag = (++seq << 24) | (uint64_t(nt) << 12) | uint64_t(n);
        region.store(tag, std::memory_order_release);
        work(0, tag);
        Backoff b;
        while (done.load(std::memory_order_acquire) != n) b.wait();
    }

private:
    static constexpr int MAX_TRACKED = 32;
    static constexpr uint64_t MIN_WAIT = 20000;  // cycles before taking over jobs, about 7 us

    struct Backoff {
        int k = 0;
        void wait() {
            if (++k < 2000) _mm_pause();
            else sched_yield();
        }
    };

    // Claims compare the full region tag. A thread that is late for a region finds all of its jobs
    // claimed, because run() returned only after that; so it never calls a stale function.
    void work(int id, uint64_t tag) {
        const int n = int(tag & 0xfff), k = int(tag >> 12 & 0xfff);
        if (id >= k) return;  // left over from a session with more threads
        separate(id, k);
        const int lo = int(int64_t(n) * id / k), hi = int(int64_t(n) * (id + 1) / k);
        auto claim_and_call = [&](int j) {
            uint64_t seen = claim[j].load(std::memory_order_relaxed);
            if (seen >= tag || !claim[j].compare_exchange_strong(seen, tag, std::memory_order_acq_rel)) return;
            fn.load(std::memory_order_relaxed)(ctx.load(std::memory_order_relaxed), j);
            done.fetch_add(1, std::memory_order_release);
        };
        const uint64_t t0 = __rdtsc();
        for (int j = lo; j < hi; ++j) claim_and_call(j);
        const uint64_t t1 = __rdtsc(), until = t1 + (t1 - t0) + MIN_WAIT;
        Backoff b;
        while (__rdtsc() < until) {
            if (done.load(std::memory_order_relaxed) == n || region.load(std::memory_order_relaxed) != tag) return;
            b.wait();
        }
        for (int i = hi; i < n; ++i) claim_and_call(i);
        for (int i = 0; i < lo; ++i) claim_and_call(i);
    }
    // If a teammate with a smaller id runs on this core, move to the closest core no teammate uses
    // (closest by number, which usually means a shared cache). The affinity mask is restored at once,
    // so nothing stays pinned; the caller's thread is never moved.
    void separate(int id, int k) {
        const int me = sched_getcpu();
        if (k > MAX_TRACKED || me < 0) return;
        if (cpu[id].load(std::memory_order_relaxed) != me) cpu[id].store(me, std::memory_order_relaxed);
        bool shared = false;
        for (int t = 0; t < id; ++t) shared = shared || cpu[t].load(std::memory_order_relaxed) == me;
        if (!shared) return;
        cpu_set_t all, one;
        if (sched_getaffinity(0, sizeof all, &all) != 0) return;
        for (int t = 0; t < k; ++t) {
            const int c = cpu[t].load(std::memory_order_relaxed);
            if (c >= 0 && c < CPU_SETSIZE) CPU_CLR(c, &all);
        }
        int best = -1;
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &all) && (best < 0 || std::abs(c - me) < std::abs(best - me))) best = c;
        if (best < 0) return;  // more threads than cores
        cpu[id].store(best, std::memory_order_relaxed);
        CPU_ZERO(&one);
        CPU_SET(best, &one);
        sched_getaffinity(0, sizeof all, &all);
        if (sched_setaffinity(0, sizeof one, &one) == 0) sched_setaffinity(0, sizeof all, &all);
    }
    void loop(int id) {
        uint64_t last = 0;
        Backoff b;
        for (;;) {
            if (id >= active.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> g(m);
                cv.wait(g, [&] { return stop || id < active.load(std::memory_order_relaxed); });
                if (stop) return;
                b.k = 0;
            }
            const uint64_t tag = region.load(std::memory_order_acquire);
            if (tag == last) { b.wait(); continue; }
            last = tag;
            b.k = 0;
            work(id, tag);
        }
    }

    const int size;   // threads including the caller
    int nt;           // threads in use, set by the caller between solves
    const pid_t pid;
    std::mutex m;
    std::condition_variable cv;
    bool stop = false;             // guarded by m
    std::atomic<int> active{0};    // workers with id < active stay awake
    uint64_t seq = 0;
    std::unique_ptr<std::atomic<uint64_t>[]> claim;
    alignas(64) std::atomic<int> cpu[MAX_TRACKED];  // where each thread was last seen, -1 if not yet
    alignas(64) std::atomic<uint64_t> region{0};
    std::atomic<void (*)(void *, int)> fn{nullptr};
    std::atomic<void *> ctx{nullptr};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::vector<std::thread> workers;  // last: started after everything above exists
};
