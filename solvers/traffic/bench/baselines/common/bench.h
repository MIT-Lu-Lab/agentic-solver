/* Timing, multi-target stopping and flow export shared by all baselines (C99 and C++).
 *
 * Clock: CLOCK_MONOTONIC, started after input parsing, paused while dumping flows.
 *   time_s          = everything since bench_start (own gap evaluations included)
 *   time_excl_gap_s = time_s minus the time between bench_gap_begin / bench_gap_end
 * Environment: BENCH_OUT (directory), BENCH_LIMIT (seconds), BENCH_TARGETS (comma separated,
 * decreasing), BENCH_NODUMP (record times only). Records go to BENCH_OUT/records.txt.
 * All state lives in one translation unit that defines BENCH_MAIN before the include. */
#ifndef BENCH_H
#define BENCH_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double start, paused, gap, pause_t, gap_t, limit;
    double targets[16];
    int ntargets, next, started, exact;
    const char *out;
    int nodump;
    FILE *rec;
} bench_state;
extern bench_state bench;

double bench_now(void);
void bench_start(void);                 /* input parsed: start the clock */
void bench_pause(void);
void bench_resume(void);
void bench_gap_begin(void);
void bench_gap_end(void);
double bench_time(void);                /* time_s so far */
int bench_timeout(void);
/* Returns 1 if gap reaches at least one new target. The caller then dumps flows between
 * bench_dump_open and bench_dump_close. */
int bench_reached(double gap);
double bench_last_target(void);         /* smallest target: use as the solver's own tolerance */
FILE *bench_dump_open(double gap, long iteration, int kind, int nlinks);
void bench_dump_close(FILE *f);
void bench_final(double gap, long iteration, const char *why);

#ifdef BENCH_MAIN
bench_state bench;
double bench_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static void bench_init(void) {
    if (bench.out) return;
    const char *s = getenv("BENCH_LIMIT");
    bench.limit = s ? atof(s) : 1e30;
    bench.nodump = getenv("BENCH_NODUMP") != NULL;
    bench.out = getenv("BENCH_OUT") ? getenv("BENCH_OUT") : ".";
    s = getenv("BENCH_TARGETS") ? getenv("BENCH_TARGETS") : "1e-4,1e-6,1e-10";
    while (*s && bench.ntargets < 16) {
        char *e;
        bench.targets[bench.ntargets++] = strtod(s, &e);
        s = *e ? e + 1 : e;
    }
    char p[4096];
    snprintf(p, sizeof p, "%s/records.txt", bench.out);
    bench.rec = fopen(p, "w");
    if (!bench.rec) { perror(p); exit(3); }
}
void bench_start(void) { bench_init(); bench.start = bench_now(); bench.paused = bench.gap = 0; bench.started = 1; }
void bench_pause(void) { bench.pause_t = bench_now(); }
void bench_resume(void) { bench.paused += bench_now() - bench.pause_t; }
void bench_gap_begin(void) { bench.gap_t = bench_now(); }
void bench_gap_end(void) { bench.gap += bench_now() - bench.gap_t; }
double bench_time(void) { return bench_now() - bench.start - bench.paused; }
int bench_timeout(void) { return bench_time() > bench.limit; }
double bench_last_target(void) { bench_init(); return bench.targets[bench.ntargets - 1]; }
int bench_reached(double gap) { return bench.next < bench.ntargets && gap <= bench.targets[bench.next]; }
FILE *bench_dump_open(double gap, long iteration, int kind, int nlinks) {
    bench_pause();
    double t = bench.pause_t - bench.start - bench.paused;
    char p[4096];
    snprintf(p, sizeof p, "%s/flow_%.0e.bin", bench.out, bench.targets[bench.next]);
    while (bench.next < bench.ntargets && gap <= bench.targets[bench.next]) {
        fprintf(bench.rec, "%.0e %.6f %.6f %.17g %ld %s\n", bench.targets[bench.next], t, t - bench.gap,
                gap, iteration, bench.nodump ? "-" : p);
        bench.next++;
    }
    fflush(bench.rec);
    if (bench.nodump) return NULL;
    FILE *f = fopen(p, "wb");
    if (!f) { perror(p); exit(3); }
    setvbuf(f, NULL, _IOFBF, 1 << 22);
    int32_t h[2] = {kind, nlinks};
    fwrite("TAPFLOW1", 1, 8, f);
    fwrite(h, 4, 2, f);
    return f;
}
void bench_dump_close(FILE *f) {
    if (f && fclose(f)) { perror("dump"); exit(3); }
    bench_resume();
}
void bench_final(double gap, long iteration, const char *why) {
    double t = bench_time();
    fprintf(bench.rec, "end %.6f %.6f %.17g %ld %s\n", t, t - bench.gap, gap, iteration, why);
    fflush(bench.rec);
}
#endif
#ifdef __cplusplus
}
#endif
#endif
