#!/usr/bin/env python3
"""Score solutions with the evaluator of the competition (https://github.com/GOCompetition/C2DataUtilities).

    python3 tools/evaluate.py evaluator_directory scenario_directory solution_directory [processes] [division] [outages]

The outages are split among the processes. Prints one line of JSON: the objective in dollars, its two parts, whether a
hard constraint is violated, and the largest violation.
"""
import contextlib, io, json, multiprocessing, os, sys

def part(a):
    ev, case, sol, division, me, n, most = a
    sys.path.insert(0, ev)
    import numpy
    if not hasattr(numpy, "float_"): numpy.float_ = numpy.float64  # the evaluator was written for NumPy 1
    with contextlib.redirect_stdout(io.StringIO()):
        from data_utilities import data, evaluation as E
        E.log_fileobject = io.StringIO()
        p = data.Data()
        p.raw.read(case + "/case.raw"); p.con.read(case + "/case.con"); p.sup.read(case + "/case.json")
        e = E.Evaluation()
        e.check_contingencies = False
        e.line_switching_allowed = e.xfmr_switching_allowed = division > 2
        e.set_data(p); e.set_sol_initialize(); e.eval_min_max_total_load_benefit()
        s = E.CaseSolution(); s.set_array_dims(e); s.set_maps(e); s.init_arrays()
        def run(label, k):
            e.summary_written = True
            e.summary = E.create_new_summary()
            if k >= 0: s.set_ctg(e)
            s.set_read_dims()
            s.read(f"{sol}/solution_{label}.txt"); s.set_arrays_from_dfs()
            e.set_sol(s); e.round_sol(); e.eval_case()
            worst = max(((v["val"], key) for key, v in e.summary.items() if isinstance(v, dict) and key.endswith("viol") and "max_" not in key[:4] and v.get("val") is not None), default=(0, ""))
            return label, float(e.obj), int(e.infeas), float(worst[0]), worst[1]
        e.set_data_for_base(); e.set_prior_from_data_for_base()
        out = [run("BASECASE", -1)]
        labels = list(p.con.contingencies.keys())
        labels = labels[:most] if most else labels
        e.set_data_for_ctgs(); e.set_prior_from_base_for_ctgs()
        for k in range(me, len(labels), n):
            e.ctg_current = k
            e.set_service_status_for_ctg()
            out.append(run(labels[k], k))
    return out

if __name__ == "__main__":
    ev, case, sol = (os.path.abspath(x) for x in sys.argv[1:4])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count()
    division = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    most = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
    with multiprocessing.Pool(n) as pool:
        parts = pool.map(part, [(ev, case, sol, division, i, n, most) for i in range(n)], 1)
    base = parts[0][0]
    ctg = sorted(r for q in parts for r in q[1:])
    worst = max([base] + ctg, key=lambda r: r[3])
    mean = sum(r[1] for r in ctg) / max(len(ctg), 1)
    print(json.dumps(dict(objective=base[1] + mean, base=base[1], outages=mean, n=len(ctg), infeasible=base[2] or sum(r[2] for r in ctg), violation=worst[3], where=f"{worst[4]} {worst[0]}")))
