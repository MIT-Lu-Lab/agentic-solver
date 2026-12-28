// Power function of the BPR link cost in the ported open-TNM solvers.
// Default: std::pow(double, double), as in the authors' Greedy and iGP code.
// ALG_ITAPAS, INT_POWER: repeated multiplication for integer powers. The authors' iTAPAS code declares the power as
// int, so it had this fast path; INT_POWER gives it to Greedy and iGP too (solvers opentnm-*-ipow).
#ifndef BPR_POW_H
#define BPR_POW_H
#include <cmath>
static inline double bpr_pow(double x, double b)
{
#if defined(ALG_ITAPAS) || defined(INT_POWER)
	int ib = (int) b;
	if (ib == b) return std::pow(x, ib);
#endif
	return std::pow(x, b);
}
#endif
