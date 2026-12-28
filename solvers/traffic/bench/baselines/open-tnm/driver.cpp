// Linux driver for the ported open-TNM solvers: driver NET_NAME (reads NET_NAME_net.tntp and NET_NAME_trips.tntp).
// ALG_GREEDY / ALG_ITAPAS / ALG_IGP selects the solver. Settings are those of the authors' TNADriver.cpp except:
//  - convergence tolerance = smallest benchmark target, iteration limit = 100000 (time limit instead)
//  - distance coefficient 1 (converted networks carry the full constant generalized cost as length)
//  - Greedy: cost scalar 60 (link times in the units of the file) as in the authors' iTAPAS and iGP drivers;
//    their Greedy driver leaves it at 1 (hours), which would weight the distance term wrongly
#include "stdafx.h"
#if defined(ALG_GREEDY)
typedef TAP_Greedy TAP0;
#elif defined(ALG_ITAPAS)
typedef TAP_iTAPAS TAP0;
#else
typedef TAP_iGP TAP0;
#endif
struct TAP : TAP0 { using TAP0::convIndicator; using TAP0::curIter; };

int main(int argc, char **argv)
{
	if (argc != 2) return 2;
	TNM_FloatFormat::SetFormat(18, 6);
	TAP *a = new TAP;
	a->SetConv(bench_last_target());
	a->SetMaxIter(100000);
	a->SetLPF(BPRLK);
	a->SetCostScalar(60);
#if defined(ALG_ITAPAS)
	a->SetInnerConv(1e-12);
	a->totalExcessPrecision = 1e-12;
	a->DoProportionality = false;
	a->SetMaxInnerIter(20);
#elif !defined(ALG_GREEDY)
	a->SetInnerConv(1e-10);
	a->SetMaxLsIter(15);
	a->SetMaxInnerIter(20);
#endif
#if !defined(ALG_IGP)
	a->SetCostCoef(1.0, 1.0);
#endif
	if (a->Build(argv[1], "out", NETTAPAS) != 0) return 1;
#if !defined(ALG_IGP)
	a->SetCentroidsBlocked(false);
#endif
	a->SetTollType(TT_NOTOLL);
	bench_start();
	TERMFLAGS r = a->Solve();
	bench_final(a->convIndicator, a->curIter, r == ConvergeTerm ? "converged" : bench_timeout() ? "time limit" : "stopped");
	return 0;
}
