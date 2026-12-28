// TNM_EnumIO.cpp cannot be built: it includes tnm_enum.io, which the repository does not contain.
// These four operators only print warnings and parse textual link/toll types, which TNTP files do not use.
#include "stdafx.h"
ostream &operator<<(ostream &o, const TNM_LINKTYPE &t) { return o << (int) t; }
ostream &operator<<(ostream &o, const TNM_NODETYPE &t) { return o << (int) t; }
istringstream &operator>>(istringstream &i, TNM_LINKTYPE &) { fprintf(stderr, "open-TNM: textual link type\n"); exit(1); return i; }
istringstream &operator>>(istringstream &i, TNM_TOLLTYPE &) { fprintf(stderr, "open-TNM: textual toll type\n"); exit(1); return i; }
