#include <unistd.h>
#include <limits.h>
#define _getcwd getcwd
#ifndef _MAX_PATH
#define _MAX_PATH PATH_MAX
#endif
#ifndef MAX_PATH
#define MAX_PATH PATH_MAX
#endif
