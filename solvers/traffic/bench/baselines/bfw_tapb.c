/* Driver for the bi-conjugate Frank-Wolfe method in tap-b (convexcombination.c); tap-b's own main.c only calls
 * Algorithm B. Usage: bfw_tapb NET TRIPS THREADS. Settings: initializeCCparameters(BICONJUGATE_FRANK_WOLFE), i.e.
 * bisection with 10 steps and Pape shortest paths; objective evaluation off (it is only printed). */
#include "convexcombination.h"
#include "fileio.h"
#include "bench.h"
#if PARALLELISM
#include "thpool.h"
#endif

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    verbosity = FULL_NOTIFICATIONS;
#ifdef DEBUG_MODE
    debugFile = openFile("full_log.txt", "w");
#endif
    network_type *network = newScalar(network_type);
    char *trips = argv[2];
    readOBANetwork(network, argv[1], &trips, 1, 1.0); /* starts the clock after parsing */
    network->batchSize = network->numOrigins;
    network->numBatches = 1;
    network->curBatch = 0;
    CCparameters_type parameters = initializeCCparameters(BICONJUGATE_FRANK_WOLFE);
    parameters.calculateBeckmann = FALSE;
    parameters.convergenceGap = bench_last_target();
#if PARALLELISM
    parameters.numThreads = atoi(argv[3]);
#endif
    convexCombinations(network, &parameters);
    return 0;
}
