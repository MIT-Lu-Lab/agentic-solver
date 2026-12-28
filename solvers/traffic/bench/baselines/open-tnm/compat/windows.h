/* Linux stand-in for the few Windows names that open-TNM uses. Nothing here is part of an algorithm. */
#ifndef COMPAT_WINDOWS_H
#define COMPAT_WINDOWS_H
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <iostream>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <vector>
#define TNM_SHUTMYSQL
#define _TNM_DLL_LOADED
#define TNM_EXT_CLASS
#define __min(a, b) ((a) < (b) ? (a) : (b))
#define __max(a, b) ((a) > (b) ? (a) : (b))
#include "bench.h"
/* system("PAUSE") waits for a key on Windows after an internal error message: report it and go on. */
static inline int tnm_pause(const char *s) { fprintf(stderr, "open-TNM: system(\"%s\")\n", s); return 0; }
#define system(x) tnm_pause(x)
#endif
