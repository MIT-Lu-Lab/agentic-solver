#!/usr/bin/env python3
"""Builds the website: python3 scripts/build.py writes site/. See README.md."""
import csv, json, math, re, shutil
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
URL = "https://mit-lu-lab.github.io/agentic-solver/"  # the address of the public site, also in the citation on the homepage
CODE = "https://github.com/MIT-Lu-Lab/agentic-solver"
SPLIT = dict(heldout="new instances that were not used during development", dev="instances that were also used during development")


# ---------- numbers ----------

def read(name):
    with open(ROOT / f"data/{name}.csv") as f:
        return list(csv.DictReader(f))


def load(pid):
    """The runs of a problem, only those on held-out instances if there are any. The split is a column, or in a file of its own."""
    rows = [r for name in (pid, f"{pid}_others") if (ROOT / f"data/{name}.csv").exists() for r in read(name) if r["status"] != "infeasible"]
    if rows and "split" not in rows[0]:
        split = {r["instance"]: r["split"] for r in read(f"{pid}_instances")}
        rows = [r | dict(split=split[r["instance"]]) for r in rows]
    held = [r for r in rows if r["split"] == "heldout"]
    return held or rows, "heldout" if held else "dev"


def counted_time(r, limit=None):
    if r["status"] == "solved":
        return float(r["time_s"])
    if limit:
        return limit
    if not r["time_limit_s"]:
        raise SystemExit(f"{r['instance']} / {r['solver']}: not solved and no time_limit_s")
    return float(r["time_limit_s"])


def per_instance(rows, solver, prefix, limit=None):
    """instance -> dict(solver, time: as counted in the speedup, wall: as measured, solved). Of a list of solvers, the fastest one on every instance."""
    if isinstance(solver, list):
        runs = [per_instance(rows, s, prefix, limit) for s in solver]
        return {i: min((d[i] for d in runs if i in d), key=lambda x: x["time"]) for i in sorted(set().union(*runs))}
    steps = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["solver"] == solver and r["instance"].startswith(prefix):
            steps[r["instance"].removeprefix(prefix)][r.get("step") or "0"].append(r)
    if not steps:
        raise SystemExit(f"no rows for solver {solver!r}, instances {prefix!r}")
    agg = lambda s, f: mean(median(map(f, runs)) for runs in s.values())
    return {i: dict(solver=solver, time=agg(s, lambda r: counted_time(r, limit)), wall=agg(s, lambda r: float(r["time_s"]) if r["time_s"] else counted_time(r, limit)),
                    solved=all(median(r["status"] == "solved" for r in runs) == 1 for runs in s.values()))
            for i, s in sorted(steps.items())}


def shifted_geomean(times, shift):
    return math.exp(mean(math.log(t + shift) for t in times)) - shift


class Comparison:
    """One of our solvers against one baseline on one group of instances."""

    def __init__(self, rows, c, shift):
        self.__dict__ |= dict(key=c["key"], label=c["label"], than=c.get("than", ""), note=c.get("note", ""), names=c.get("names", {}))
        prefix, limit = c.get("prefix", ""), c.get("limit_s")  # limit_s: what an unsolved run counts, if the solvers had different limits
        baseline = c.get("baseline") or [r["name"] for r in c["rivals"]]
        self.ours, self.base = (per_instance(rows, solver, prefix, limit) for solver in (c["ours"], baseline))
        if self.ours.keys() != self.base.keys():
            raise SystemExit(f"{self.key}: the two solvers ran on different instances")
        self.t_ours, self.t_base = (shifted_geomean([x["time"] for x in d.values()], shift) for d in (self.ours, self.base))
        self.speedup = self.t_base / self.t_ours
        self.ratios = {i: self.base[i]["time"] / self.ours[i]["time"] for i in self.ours}
        self.shown = [(s["label"], per_instance(rows, s["name"], prefix, limit)) for s in c.get("show", [])]
        self.rivals = []  # every other solver on the same instances, the fastest first
        for r in c.get("rivals", []):
            d = per_instance(rows, r["name"], prefix, limit)
            if not self.ours.keys() <= d.keys():
                raise SystemExit(f"{self.key}: {r['name']} did not run on all instances")
            d = {i: d[i] for i in self.ours}
            self.rivals.append(dict(r, runs=d, time=shifted_geomean([x["time"] for x in d.values()], shift), solved=sum(x["solved"] for x in d.values())))
        self.rivals.sort(key=lambda r: r["time"])
        self.prefix, self.solved, self.also = prefix, {}, []
        self.featured = self.rivals
        if c.get("head_to_head"):
            self.featured = [r for r in self.rivals if r["name"] == baseline]
            if len(self.featured) != 1:
                raise SystemExit(f"{self.key}: expected exactly one rival named {baseline}")
        self.rival = "the best other solver" if isinstance(baseline, list) else self.featured[0]["label"] if self.featured else ""
        if self.than and self.featured and baseline not in (self.featured[0]["name"], [r["name"] for r in c["rivals"]]):
            raise SystemExit(f"{self.key}: the speedup has to be over the fastest other solver, {self.rivals[0]['name']}")
        self.values = dict(n=len(self.ours), speedup=times(self.speedup), min=times(min(self.ratios.values())),
                           max=times(max(self.ratios.values())), ours=seconds(self.t_ours), base=seconds(self.t_base),
                           ours_total=duration(sum(x["time"] for x in self.ours.values())),
                           base_total=duration(sum(x["time"] for x in self.base.values())),
                           ours_1000=duration(1000 * self.t_ours), base_1000=duration(1000 * self.t_base))
        for s, (_, d) in zip(c.get("show", []), self.shown):
            mine = [r for r in rows if r["solver"] == s["name"] and r["instance"].startswith(prefix)]
            self.values[f"solved.{s['name']}"] = sum(x["solved"] for x in d.values())
            self.values[f"speedup.{s['name']}"] = times(shifted_geomean([x["time"] for x in d.values()], shift) / self.t_ours)
            for col in ("gap", "primal_res"):
                if all(r[col] for r in mine):
                    self.values[f"{col}.{s['name']}"] = f"{max(float(r[col]) for r in mine):.1e}".replace("e-0", "e-")


        for r in self.rivals:
            self.values |= {f"{r['name']}.speedup": times(r["time"] / self.t_ours), f"{r['name']}.time": clock(r["time"]), f"{r['name']}.solved": r["solved"]}
        if self.rivals:  # the best of the others on every single instance
            best = [min(r["runs"][i]["time"] for r in self.rivals) / x["time"] for i, x in self.ours.items()]
            self.values |= dict(best=times(shifted_geomean(best, 0)), best_min=times(min(best)), rival=self.rival, lineup=lineup(self))


def times(x):
    return f"{x:.1g}×" if x < .095 else f"{x:.1f}×" if x < 10 else f"{x:,.0f}×"


def duration(t):
    return f"{t / 3600:.1f} hours" if t >= 3600 else f"{t / 60:.0f} minutes" if t >= 120 else seconds(t)


def seconds(t, zeros=False):
    unit, k = ("s", 1) if t >= 1 else ("ms", 1e3) if t >= 1e-3 else ("µs", 1e6)
    v = t * k
    return (f"{v:,.0f}" if v >= 100 else f"{v:#.3g}" if zeros else f"{v:.3g}") + "\u00a0" + unit


def short(t):
    """Like seconds(), but 0.73 s instead of 730 ms."""
    return f"{t:.2f}\u00a0s" if .1 <= t < 1 else seconds(t)


# ---------- figures ----------

def clock(t):
    return f"{t / 60:.0f}\u00a0min" if t >= 120 else seconds(t)


def versus(ours, base, rival):
    """The two times as bars on the same scale."""
    lane = lambda name, kind, x, t: f'<div class="{kind}"><b>{name}</b><span><i style="--x:{x:.5f}"></i><output>{clock(t)}</output></span></div>'
    return lane("Our solver", "ours", ours / base, ours) + lane(rival, "base", 1, base)


def overall(text):
    """The average under the speedup of a single instance in the page head, the same number as on the homepage."""
    return f'<span class="overall">{text}</span>'


def race(cases, verdict, scene="", legend="Instance"):
    """Both solvers start together and run in real time (static/site.js). The markup shows the end of the race.
    A case is (label, our time, time of the rival, name of the rival)."""
    data = [dict(ours=a, base=b, oursText=clock(a), baseText=clock(b), speedup=times(b / a), scaled=duration(b / a), rival=rival) for _, a, b, rival in cases]
    first = data[0]
    rival = f'<span class="rival">{escape(first["rival"])}</span>'
    scene = re.sub(r'data-case="[^0]"', r"\g<0> hidden", scene)   # one picture for each case, site.js changes it
    return (f'<div class="race" data-race="{escape(json.dumps(data))}"><form>{switch("race", legend, [(k, escape(label)) for k, (label, *_) in enumerate(cases)])}'
            f'<button type="button">Run again</button></form>{versus(first["ours"], first["base"], first["rival"])}'
            f'<p class="verdict"><output class="speedup">{first["speedup"]}</output> {verdict.format(rival=rival, scaled=first["scaled"])}</p>{scene}</div>')


def spread(comps):
    """Speedup of every instance on a logarithmic axis, the geometric mean as a diamond."""
    every = [r for c in comps for r in c.ratios.values()]
    ticks = [float(f"{m}e{e}") for e in range(-3, 7) for m in (1, 2, 5)]
    lo, hi = max(t for t in ticks if t <= min(every)), min(t for t in ticks if t >= max(every))
    if hi / lo > 60:
        ticks = [t for t in ticks if math.log10(t) % 1 < 1e-9 or t in (lo, hi) and t >= 1]
    ticks = [t for t in ticks if lo <= t <= hi]
    x = lambda v: 100 * math.log(v / lo) / math.log(hi / lo)
    out = []
    for c in comps:
        placed, dots = [], ""
        for i, v in sorted(c.ratios.items(), key=lambda kv: kv[1]):
            for y in (0, -13, 13, -26, 26):  # first free row; 13 px dots in a plot of about 640 px
                if all(abs(x(v) - px) * 6.4 >= 13 or py != y for px, py in placed):
                    break
            placed.append((x(v), y))
            dots += f'<i style="left:{x(v):.2f}%;top:calc(50% + {y}px)" title="{escape(c.names.get(i, i))}: {times(v)}"></i>'
        out.append(f'<div class="swarm"><span class="name">{escape(c.label)}</span><div class="plot">{dots}<b style="left:{x(c.speedup):.2f}%"><span>{times(c.speedup)}</span></b></div></div>')
    minor = lambda k: ' class="minor"' * (len(ticks) > 6 and (k - ticks.index(1)) % 2)  # left out on narrow screens
    axis = "".join(f'<span{minor(k)} style="left:{x(t):.2f}%">{t:,g}×</span>' for k, t in enumerate(ticks))
    return f'<div class="spread">{"".join(out)}<div class="swarm axis"><span></span><div class="plot">{axis}</div></div></div>'


def coverage(comps):
    out = ""
    for c in comps:
        out += f"<h3>{escape(c.label)}</h3>"
        for k, (label, d) in enumerate(c.shown):
            cells = "".join(f'<i{"" if x["solved"] else " class=no"} title="{escape(i)}: {"solved" if x["solved"] else "not solved"}"></i>' for i, x in d.items())
            out += (f'<div class="strip"><span>{escape(label)}</span><div class="{"was" if k else "now"}" style="--n:{len(d)}">{cells}</div>'
                    f'<b>{sum(x["solved"] for x in d.values())} of {len(d)}</b></div>')
    return f'<div class="strips">{out}</div>'


def lineup(c):
    """The average times of all solvers as bars on one scale, ours first."""
    n, top = len(c.ours), max(r["time"] for r in c.rivals)
    def line(kind, name, t, solved):
        more = f"<b>{times(t / c.t_ours) if not kind else ''}</b><span>{c.solved.get(name, f'{solved} of {n}')}</span>"
        return f'<div class="{kind}"><span class="name">{escape(name)}</span><span class="bar" style="--x:{t / top:.5f}"><i></i><output>{short(t)}</output></span>{more}</div>'
    rows = line("ours", "Our solver", c.t_ours, sum(x["solved"] for x in c.ours.values())) + "".join(line("", r["label"], r["time"], r["solved"]) for r in c.rivals)
    return f'<div class="lineup"><div class="head"><span>Solver</span><span>Average time</span><span>Our speedup</span><span>Solved</span></div>{rows}</div>'


def join(words, last="and"):
    return f" {last} ".join(filter(None, [", ".join(words[:-1]), words[-1]]))


def key(was, now):
    return f'<div class="key"><span><i class="was"></i>{was}</span><span><i class="now"></i>{now}</span></div>'


def pair(name, *bars):
    """Two bars under each other, baseline first. Each bar is (length from 0 to 1, text)."""
    tracks = "".join(f'<span class="track {kind}"><i style="--x:{x:.4f}"></i><output>{text}</output></span>' for kind, (x, text) in zip(("was", "now"), bars))
    return f'<div class="pair"><span class="name">{name}</span>{tracks}</div>'


def pairs(c, ours, base):
    top = max(x["wall"] for x in c.base.values())
    rows = "".join(pair(escape(name), (c.base[i]["wall"] / top, seconds(c.base[i]["wall"])),
                        (c.ours[i]["wall"] / top, f'{seconds(c.ours[i]["wall"])}, {times(c.ratios[i])}')) for i, name in c.names.items())
    return f'{key(base, ours)}<div class="pairs">{rows}</div>'


def table(c, corner=("Instance",), rows=None, text=lambda t: seconds(t, zeros=True)):
    """All times of one comparison: ours, the other solvers from the fastest to the slowest, and the speedup over the featured baseline.
    The rows are given as instance -> first cells."""
    each = [("Our solver", c.ours)] + [(r["label"], r["runs"]) for r in c.rivals]
    cell = lambda x: text(x["wall"]) + "<sup>*</sup>" * (not x["solved"])
    head = "".join(f"<th>{escape(label)}</th>" for label in (*corner, *(label for label, _ in each), f"Speedup over {c.rival}"))
    body = "".join("<tr>" + "".join(f"<th>{escape(k)}</th>" for k in first) + "".join(f"<td>{cell(d[i])}</td>" for _, d in each) + f"<td><b>{times(c.ratios[i])}</b></td></tr>" for i, first in (rows or {i: (i,) for i in c.ours}).items())
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def more_times(corner, names, groups, cell):
    """The solvers that are not in the first table. A group is (title, rivals)."""
    each = [(k, r) for _, g in groups for k, r in enumerate(g)]
    head = "".join(f'<th colspan="{len(g)}" class="g">{title}</th>' for title, g in groups)
    sub = "".join(f'<th{" class=g" * (k == 0)}>{escape(r["label"])}</th>' for k, r in each)
    body = "".join(f"<tr><th>{escape(i)}</th>" + "".join(f'<td{" class=g" * (k == 0)}>{cell(r["runs"][i])}</td>' for k, r in each) + "</tr>" for i in names)
    return f'<div class="scroll"><table><thead><tr><th rowspan="2">{corner}</th>{head}</tr><tr>{sub}</tr></thead><tbody>{body}</tbody></table></div>'


def either(name, legend, options):
    """Several views of one thing with a switch, as (value from a to d, label, html). The stylesheet hides all but the chosen one."""
    return (f'<div class="either"><form>{switch(name, legend, [o[:2] for o in options])}</form>' + "".join(f'<div data-case="{v}">{html}</div>' for v, _, html in options) + "</div>")


def plain(head, rows, groups="", size=16):
    """A table from ready cells. The first one of a row is its title. A smaller font size makes room for many columns."""
    body = "".join(f"<tr><th>{r[0]}</th>" + "".join(f"<td>{x}</td>" for x in r[1:]) + "</tr>" for r in rows)
    small = f' class="wide" style="font-size:{size}px"' if size < 16 else ""
    return f'<div class="scroll"><table{small}><thead>{groups}<tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead><tbody>{body}</tbody></table></div>'


def details(name):
    with open(ROOT / f"data/{name}_details.csv") as f:
        return {r["instance"]: r for r in csv.DictReader(f)}


# ---------- AC optimal power flow ----------

GRID = [("typ", "Typical"), ("api", "Heavily loaded"), ("sad", "Small angles")]


def switch(name, legend, options):
    return (f'<fieldset><legend>{legend}</legend>' + "".join(
        f'<label><input type="radio" name="{name}" value="{v}"{" checked" * (k == 0)}><span>{t}</span></label>' for k, (v, t) in enumerate(options)) + "</fieldset>")


GRID_LINES = {1354: (.7, 1.3, 2.4, 4.2, 7), 9241: (.4, .7, 1.2, 2.1, 3.6), 78484: (.15, .3, .6, 1.2, 2.4)}   # widths, by number of buses


def grids(names):
    """The drawings in the page head, one for every case of the race: real networks, every line as wide as its power flow."""
    paths = json.loads((ROOT / "data/acopf_network.json").read_text())
    kind = lambda n: "dense" if n > 50000 else "sparse"   # too many lines to animate their width
    return '<div class="scene city">' + "".join(
        f'<svg viewBox="0 0 600 600" data-case="{k}" class="{kind(n)}" style="--thin:{GRID_LINES[n][0]}" role="img" aria-label="Map of a power network with {n:,} buses. The more power a line carries, the thicker it is.">'
        + "".join(f'<path style="--w:{w}" d="{d}"/>' for w, d in zip(GRID_LINES[n], paths[str(n)])) + "</svg>" for k, n in enumerate(names)) + "</div>"


def acopf(comps, rows):
    main, = comps
    by = {(r["instance"], r["solver"]): r for r in rows}
    time = lambda i, s: float(by[i, s]["time_s"])
    cases = {k: [i.split("/")[1] for i, s in by if i.startswith(k + "/") and s == "acopf-1e-6"] for k, _ in GRID}
    size = lambda n: int(re.match(r"\d+", n)[0])
    big = [n for n in cases["typ"] if size(n) > 10000]
    label = lambda n: "<b>{:,}</b> {}".format(size(n), escape(n.split("_", 1)[1]))
    solved = lambda k, n: all(by[f"{k}/{n}", f"acopf-{tol}"]["status"] == "solved" for tol in ("1e-6", "1e-8"))
    tols = ("1e-6", "1e-8")
    t6 = [time(f"{k}/{n}", "acopf-1e-6") for k, _ in GRID for n in big]
    t8 = [time(f"{k}/{n}", "acopf-1e-8") for k, _ in GRID for n in big]
    small = [time(f"{k}/{n}", "acopf-1e-6") for k, _ in GRID for n in big[:-1]]

    out = {}
    if not all(solved(k, n) for k in cases for n in cases[k]):
        raise SystemExit("acopf: the text says that every instance is solved")

    ratio = {k: [time(f"warm-{k}/{n}", "acopf-1e-6-cold") / time(f"warm-{k}/{n}", "acopf-1e-6-warm") for n in big] for k, _ in GRID}
    warm = {k: [[time(f"warm-{k}/{n}", f"acopf-1e-6-{s}") for s in ("cold", "warm")] for n in big] for k, _ in GRID}
    wtop = max(max(p) for v in warm.values() for p in v)
    text = {k: [[f"{a:.2f} s", f"{b:.2f} s, {q:.1f}×"] for (a, b), q in zip(warm[k], ratio[k])] for k in warm}
    sets = {k: [[[a / wtop, x], [b / wtop, y]] for (a, b), (x, y) in zip(warm[k], text[k])] for k in warm}
    legend = key("From scratch", "Warm start")
    out["warm"] = (f'<div class="switched" data-sets="{escape(json.dumps(sets))}"><form>{switch("w", "Operating condition", GRID)}</form>{legend}<div class="pairs">'
                   + "".join(pair(label(n), *bars) for n, bars in zip(big, sets["typ"])) + "</div></div>")
    with open(ROOT / "data/acopf_iterations.csv") as f:
        its = list(csv.DictReader(f))
    out["iterations"] = f'{legend}<div class="pairs">' + "".join(
        pair(escape(r["change"]), *((int(r[k]) / 52, r[k]) for k in ("cold", "warm"))) for r in its) + "</div>"

    heads = [("typ/1354_pegase", "1,354 buses"), ("typ/9241_pegase", "9,241 buses"), ("typ/78484_epigrids", "78,484 buses")]
    rivals = main.rivals
    fastest = lambda i: min(((r["runs"][i]["time"], r["label"]) for r in rivals), key=lambda x: x[0])
    lead = rivals[0]
    if any(not lead["runs"][i]["solved"] for i, _ in heads):
        raise SystemExit("acopf: the race in the page head needs a rival that solved the problem")
    out["race"] = race([(label, main.ours[i]["time"], lead["runs"][i]["time"], lead["short"]) for i, label in heads], 'faster than {rival} on this network. ' + overall(f"{times(main.speedup)} on average over all {len(main.ours)} instances.") + '<span class="left"></span>', grids([size(i.split("/")[1]) for i, _ in heads]))
    sizes = [(1, 100, "Under 100"), (101, 1000, "100 to 1,000"), (1001, 3000, "1,000 to 3,000"), (3001, 10000, "3,000 to 10,000"), (10001, 99999, "Over 10,000")]
    groups = [(name, [i for i in main.ours if lo <= size(i.split("/")[1]) <= hi]) for lo, hi, name in sizes]
    average = lambda d, names: shifted_geomean([d[i]["time"] for i in names], 0)
    by_size = [(f"{name} buses<br><small>{len(g)} instances</small>", average(main.ours, g), average(lead["runs"], g)) for name, g in groups]
    out["sizes"] = dumbbells(by_size, 5e-4, 200, [(1e-3, "1 ms"), (1e-2, "10 ms"), (.1, "0.1 s"), (1, "1 s"), (10, "10 s"), (100, "100 s")])
    cell = lambda x: seconds(x["time"]) if x["solved"] else "not solved"
    def tight(i, s):  # a run at 1e-8; like at 1e-6, an unsolved problem counts as the time limit
        r = by[i, s]
        return dict(solved=r["status"] == "solved", time=float(r["time_s"] if r["status"] == "solved" else r["time_limit_s"]))
    ours8 = {i: tight(i, "acopf-1e-8") for i in main.ours}
    rivals8 = [dict(r, runs={i: tight(i, f"{r['name']}-1e-8") for i in main.ours}) for r in rivals]
    for r in rivals8:
        r |= dict(time=average(r["runs"], main.ours), solved=sum(x["solved"] for x in r["runs"].values()))
    rivals8.sort(key=lambda r: r["time"])
    out["lineup8"] = lineup(SimpleNamespace(ours=ours8, rivals=rivals8, t_ours=average(ours8, main.ours), solved={}))
    lead8 = rivals8[0]
    main.also = [("faster than", r["label"].removesuffix(" (MA27)"), r["time"] / main.t_ours) for r in rivals[1:] if "MUMPS" not in r["label"]]  # on the homepage: every solver once, at its best
    order = lambda rs: sorted(rs, key=lambda r: (["madnlp", "ipopt", "gurobi-14"].index(r["name"].removesuffix("-mumps")), r["name"]))  # in the table: the two versions of a solver next to each other
    if lead8["name"] != lead["name"]:
        raise SystemExit("acopf: the fastest other solver is not the same at both tolerances")
    gpu, gpu8, det, det8 = ({i: tight(i, s) for i in main.ours} for s in ("madnlp-gpu", "madnlp-gpu-1e-8", "madnlp-gpu-det", "madnlp-gpu-det-1e-8"))  # det: with the deterministic mode of its linear solver
    def half(i, ours, others, gpu, det):
        return [seconds(ours[i]["time"])] + [cell(r["runs"][i]) for r in others] + [f'<b>{times(others[0]["runs"][i]["time"] / ours[i]["time"])}</b>', cell(gpu[i]), cell(det[i]), f'<b>{times(gpu[i]["time"] / ours[i]["time"])}</b>']
    names = ["Our solver"] + [r["label"] for r in order(rivals)] + [f"Speedup over {lead['label']}", "MadNLP on the GPU (default)", "MadNLP on the GPU (deterministic)", "Speedup over the GPU (default)"]
    top = "<tr><th></th>" + "".join(f'<th colspan="{len(names)}" class="g">Tolerance {tol}</th>' for tol in tols) + "</tr>"
    out["rivals"] = either("d", "Operating condition", [(v, name, plain(["Network"] + names * 2,
        [[n] + half(i, main.ours, order(rivals), gpu, det) + half(i, ours8, order(rivals8), gpu8, det8) for n in cases[k] for i in [f"{k}/{n}"]], top, 11.5)) for v, (k, name) in zip("abc", GRID)])
    both = [("1e-6", main.ours, gpu, lead["runs"]), ("1e-8", ours8, gpu8, lead8["runs"])]
    if min(g[i]["time"] / x["time"] for ours, *versions in ((main.ours, gpu, det), (ours8, gpu8, det8)) for g in versions for i, x in ours.items()) <= 1:
        raise SystemExit("acopf: the text says that our solver was faster than MadNLP on the GPU on every problem")
    top_i = heads[-1][0]
    if not 7.5 <= gpu[top_i]["time"] < 8.5:
        raise SystemExit("acopf: the page head says about eight seconds for MadNLP on the GPU")
    longest_bar = max(c[top_i]["time"] for *_, c in both)
    where = ("Our solver, 8 CPU cores", "MadNLP, H100 GPU, default", "MadNLP, H100 GPU, deterministic", "MadNLP, 1 CPU core")
    four = [("1e-6", main.ours, gpu, det, lead["runs"]), ("1e-8", ours8, gpu8, det8, lead8["runs"])]
    out["gpu_largest"] = "".join(f'<div class="lineup parts modes"{" style=margin-top:24px" if tol == "1e-8" else ""}><div class="head"><span>Tolerance {tol}</span><span>Time</span><span>Our speedup</span></div>' + "".join(
        f'<div class="{"" if k else "ours"}"><span class="name">{name}</span><span class="bar" style="--x:{d[top_i]["time"] / longest_bar:.5f}"><i></i><output>{short(d[top_i]["time"])}</output></span>'
        f'<b>{times(d[top_i]["time"] / runs[0][top_i]["time"]) if k else ""}</b></div>' for k, (name, d) in enumerate(zip(where, runs))) + "</div>" for tol, *runs in four)
    worst = lambda s: f'{max(float(by[i, s]["primal_res"]) for i in main.ours if by[i, s]["status"] == "solved"):.1e}'.replace("e-0", "e-")
    pair_head = lambda first, k: f'<tr><th colspan="{first}"></th>' + "".join(f'<th colspan="{k}" class="g">Tolerance {tol}</th>' for tol in tols) + "</tr>"
    d = {"acopf-1e-6": main.ours, "acopf-1e-8": ours8, "madnlp-gpu": gpu, "madnlp-gpu-1e-8": gpu8, "madnlp-gpu-det": det, "madnlp-gpu-det-1e-8": det8, "madnlp": lead["runs"], "madnlp-1e-8": lead8["runs"]}
    modes = [(name, s + "-1e-6" * (s == "acopf"), s + "-1e-8") for name, s in zip(where, ("acopf", "madnlp-gpu", "madnlp-gpu-det", "madnlp"))]
    out["gpu_all"] = plain(["Solver"] + ["Average time", "Solved", "Largest violation"] * 2, [[name] + [x for s in keys for x in (
        short(average(d[s], main.ours)), sum(x["solved"] for x in d[s].values()), worst(s))] for name, *keys in modes], pair_head(1, 3))
    if not all(average(a, main.ours) < average(b, main.ours) and sum(x["solved"] for x in a.values()) < sum(x["solved"] for x in b.values()) for a, b in ((gpu, det), (gpu8, det8))):
        raise SystemExit("acopf: the text says that the deterministic mode solved more instances and was slower on average")
    bands = [("Under 1,000", 1, 999), ("1,000 to 20,000", 1000, 20000), ("Over 20,000", 20001, 99999), ("All", 1, 99999)]
    inside = [(name, [i for i in main.ours if lo <= size(i.split("/")[1]) <= hi]) for name, lo, hi in bands]
    out["gpu_sizes"] = plain(["Buses", "Instances"] + ["Our solver", "MadNLP, default", "MadNLP, deterministic", "Our speedup"] * 2, [[name, len(names_)] + [x for _, ours, g, d, _ in four for x in (
        short(average(ours, names_)), short(average(g, names_)), short(average(d, names_)), f"<b>{times(average(g, names_) / average(ours, names_))}</b>")] for name, names_ in inside], pair_head(2, 4), 14)
    done = [i for i in inside[2][1] if gpu8[i]["solved"]]
    out |= dict(gpu_done=len(done), gpu_done_det=sum(det8[i]["solved"] for i in inside[2][1]), gpu_big=len(inside[2][1]), gpu_done_speedup=times(average(gpu8, done) / average(ours8, done)), gpu_violation6=worst("madnlp-gpu"), gpu_violation8=worst("madnlp-gpu-1e-8"),
                gpu_118=f'{float(by["typ/118_ieee", "madnlp-gpu"]["primal_res"]):.1e}'.replace("e-0", "e-"))
    gain = [times(c[top_i]["time"] / g[top_i]["time"]) for _, _, g, c in both]
    out["gpu_gain"] = f"{gain[0]} faster at both tolerances" if gain[0] == gain[1] else f"{gain[0]} faster at a tolerance of 1e-6 and {gain[1]} at 1e-8"
    checked = lambda tail: max(float(r["primal_res"]) for r in rows if r["solver"] in {x["name"] + tail for x in rivals} and r["status"] == "solved" and r["primal_res"])
    if any(worst("madnlp" + tail) != f"{checked(tail):.1e}".replace("e-0", "e-") for tail in ("", "-1e-8")):
        raise SystemExit("acopf: the text says that the largest violations are the ones of MadNLP")
    out |= {f"rival_violation{k}": f"{checked(tail):.1e}".replace("e-0", "e-") for k, tail in (("", ""), ("8", "-1e-8"))}
    out |= dict(smallest=times(by_size[0][2] / by_size[0][1]), middle=times(by_size[3][2] / by_size[3][1]),
                rival_largest=seconds(lead["runs"][heads[-1][0]]["time"]))
    if [i for i, x in main.ours.items() if fastest(i)[0] <= x["time"]] != ["typ/3_lmbd"] or fastest("typ/3_lmbd")[0] < .9 * main.ours["typ/3_lmbd"]["time"]:
        raise SystemExit("acopf: the text says that our solver was faster on every instance but one with three buses, where MadNLP takes about as long")

    more, dollars = details("acopf"), lambda x: f"{float(x):,.2f}"
    head = ["Network", "Buses", "Lines", "Generators", "Cost ($/hour)", "Published cost", "Difference"] + ["Time (ms)", "Iterations", "Violation"] * 2
    groups = '<tr><th colspan="7"></th>' + "".join(f'<th colspan="3" class="g">Tolerance {tol}</th>' for tol in tols) + "</tr>"
    def line(i):
        r = more[i]
        return ([i.split("/")[1], *(f"{int(r[k]):,}" for k in ("buses", "lines", "generators")), dollars(r["cost_1e-6"]), f"{float(r['published']):,}".removesuffix(".0"), f"{100 * float(r['difference']):+.4f}%"]
                + [x for tol in tols for x in (f"{1000 * time(i, f'acopf-{tol}'):,.1f}", r[f"iterations_{tol}"], by[i, f"acopf-{tol}"]["primal_res"])])
    out["times"] = either("c", "Operating condition", [(v, name, plain(head, [line(f"{k}/{n}") for n in cases[k]], groups, 13)) for v, (k, name) in zip("abc", GRID)])
    every = {tol: [time(f"{k}/{n}", f"acopf-{tol}") for k in cases for n in cases[k]] for tol in tols}
    violation = lambda tol: f'{max(float(r["primal_res"]) for (_, s), r in by.items() if s == f"acopf-{tol}"):.1e}'.replace("e-0", "e-")
    steps = [int(more[i][f"iterations_{tol}"]) for i in more for tol in tols]
    parts = {k: mean(float(more[f"typ/{n}"][f"{k}_1e-6"]) / 1000 / time(f"typ/{n}", "acopf-1e-6") for n in big) for k in ("setup", "functions", "factorisation", "linear_solves")}
    out |= dict(off=f'{100 * max(abs(float(r["difference"])) for r in more.values()):.3f}%', violation6=violation("1e-6"), violation8=violation("1e-8"),
                fast=sum(t < .1 for t in every["1e-6"]), slow=sum(t > 1 for t in every["1e-6"]), usual=seconds(median(every["1e-6"])), longest=f'{max(every["1e-8"]):.1f} s',
                steps_min=min(steps), steps_max=max(steps), **{f"share_{k}": f"{100 * v:.0f}%" for k, v in parts.items()})

    gm = lambda v: shifted_geomean(v, 0)
    # where the speed comes from: the number of steps and the time for one. The model as in ExaModelsPower
    ours_steps, rival_steps = ({i: int(x) for i, x in d.items()} for d in ({i: more[i]["iterations_1e-6"] for i in main.ours}, {i: by[i, lead["name"]]["iterations"] for i in main.ours}))
    per_step = gm([lead["runs"][i]["time"] / rival_steps[i] / (x["time"] / ours_steps[i]) for i, x in main.ours.items()])
    if per_step < 5 * gm([rival_steps[i] / ours_steps[i] for i in main.ours]):
        raise SystemExit("acopf: the text says that most of the speedup comes from cheaper steps")
    b, l, g = (int(more["typ/" + big[-1]][k]) for k in ("buses", "lines", "generators"))
    rounded = lambda x: f"{round(x, -3):,}"
    out |= dict(steps_ours=f"{gm(list(ours_steps.values())):.0f}", steps_rival=f"{gm(list(rival_steps.values())):.0f}", per_step=times(per_step), unknowns=rounded(4 * b),
                model_variables=rounded(2 * b + 2 * g + 4 * l), model_constraints=rounded(2 * b + 7 * l + 1))
    out |= dict(n=sum(map(len, cases.values())), networks=len(cases["typ"]),
                low=f"{min(small):.2f}", high=f"{max(small):.2f}", largest=f"{time('typ/' + big[-1], 'acopf-1e-6'):.1f} s",
                tighter=f"{100 * (gm(t8) / gm(t6) - 1):.0f}%", warm_all=times(gm(sum(ratio.values(), []))),
                slower={3: "three"}.get(sum(q < 1 for q in ratio["api"]), sum(q < 1 for q in ratio["api"])), **{f"warm_{k}": times(gm(v)) for k, v in ratio.items()})
    return out


# ---------- model predictive control: the recorded landing, and what holds for all steps ----------

AHEAD = [("16", "0.8 s"), ("64", "3.2 s"), ("256", "12.8 s")]  # 16, 64 and 256 steps of 50 ms


def chart(limits, yticks, xticks, series, marks=""):
    """Two series on a logarithmic vertical axis. A series is a list of (x in percent, value); long ones are drawn as dots."""
    lo, hi = limits
    y = lambda v: 100 * (1 - math.log(v / lo) / math.log(hi / lo))
    grid = "".join(f'<div class="y" style="top:{y(v):.2f}%"><span>{text}</span></div>' for v, text in yticks)
    grid += "".join(f'<span class="x" style="left:{x:.2f}%">{text}</span>' for x, text in xticks)
    paths = "".join(f'<path class="{kind}" d="' + "".join(f"M{x:.2f} {y(v):.1f}h0" if len(points) > 50 else f'{"L" if k else "M"}{x:.2f} {y(v):.1f}'
                    for k, (x, v) in enumerate(points)) + '"/>' for kind, points in zip(("was", "now"), series))
    return (f'<div class="chart{" dots" * (len(series[0]) > 50)}"><div class="plot">{grid}<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">{paths}</svg>'
            + "".join(f'<{tag} style="left:{x:.2f}%;top:{y(v):.2f}%">{text}</{tag.split()[0]}>' for tag, x, v, text in marks) + "</div></div>")


def flight(record, c, labels):
    """The landing in the page head. static/site.js moves it; the markup shows the state after 2.4 s."""
    px = lambda p: [round(150 + 25 * p[0], 1), round(700.6 - 25 * p[1], 1)]  # 25 pixels per meter, pad at 0
    sets = {}
    for n, f in record.items():
        base, ours = (d[f"rocket_Nh_{n}-new"] for d in (c.base, c.ours))
        t = base["wall"], ours["wall"]
        sets[n] = dict(path=[px(p) + [round(math.degrees(math.atan2(*u)), 1), round(u[1] / 105, 2)] for p, u in zip(f["state"], f["thrust"])],
                       plan=[sum(map(px, plan), []) for plan in f["plan"]], rival=labels[base["solver"]], base=seconds(t[0], zeros=True),
                       ours=seconds(t[1], zeros=True), share=round(t[1] / t[0], 4), speedup=times(t[0] / t[1]))
    s = sets["64"]
    x, y, tilt, thrust = s["path"][24]
    flown = " ".join(f"{a},{b}" for a, b, *_ in s["path"][:25])
    options = "".join(f'<label><input type="radio" name="n" value="{n}"{" checked" * (n == "64")}><span>{t}</span></label>' for n, t in AHEAD)
    return (f'<div class="flight" data-sets="{escape(json.dumps(sets, separators=(",", ":")))}">'
            f'<form><b aria-hidden="true">Look ahead</b><fieldset><legend>Look ahead</legend>{options}</fieldset><button type="button">Land again</button></form>'
            f'<div class="lane"><b>Our solver, one plan</b><span class="bar"><i class="share" style="width:{100 * s["share"]:.2f}%"></i></span><output class="ours">{s["ours"]}</output></div>'
            f'<div class="lane"><b><span class="rival">{s["rival"]}</span>, one plan</b><span class="bar"><i></i></span><output class="base">{s["base"]}</output></div>'
            f'<p class="verdict"><output class="speedup">{s["speedup"]}</output> faster at this look-ahead. {overall(f"{times(c.speedup)} on average over all {len(c.ours)} landings.")}</p>'
            f'<svg class="sky" viewBox="0 0 440 760" preserveAspectRatio="xMidYMax meet" role="img" aria-label="Side view of a rocket that lands on a platform. A dotted line shows its current plan.">'
            f'<g class="height"><path d="M372 200.6h68M372 450.6h68"/><text x="440" y="192">20 m</text><text x="440" y="442">10 m</text></g>'
            f'<polyline class="flown" points="{flown}"/><polyline class="plan" points="{",".join(map(str, s["plan"][8]))}"/>'
            f'<g class="rocket" transform="translate({x},{y}) rotate({tilt})"><g transform="scale(1.7)"><path class="flame" transform="translate(0 22) scale(1 {thrust})" d="M-7 0L0 20L7 0Z"/>'
            f'<path d="M0-30C9-20 11-8 11 4V20H-11V4C-11-8-9-20 0-30ZM-11 6L-20 22H-11ZM11 6L20 22H11Z"/><circle cy="-5" r="4.5"/></g></g>'
            f'<path d="M80 738h140v8H80zM96 746h10v14H96zM194 746h10v14h-10z"/><text x="246" y="752">Plan <tspan class="count">49</tspan> of 301</text></svg></div>')


def mpc(comps):
    """Three kinds of problems, each with its own other solvers. The baseline is the fastest one on every single problem. All steps count, solved or not."""
    every, *families = comps
    rocket = families[-1]
    labels = {r["name"]: r["label"] for c in families for r in c.rivals}
    if any(every.base[c.prefix + i] != x for c in families for i, x in c.base.items()):
        raise SystemExit("mpc: the first comparison needs all solvers of the others in its baseline")
    with open(ROOT / "data/mpc_details.csv") as f:
        rows = {r.pop("instance"): {k: float(v) for k, v in r.items()} for r in csv.DictReader(f)}
    with open(ROOT / "data/mpc_others.csv") as f:
        more = list(csv.DictReader(f))
    others = {(r["solver"], r["instance"]): r for r in more}
    record = json.loads((ROOT / "data/mpc_rocket.json").read_text())
    for c in comps:
        c.names = {k: f'{r["states"]:.0f} states, {r["inputs"]:.0f} inputs, {r["ahead"]:.0f} steps ahead' for i, r in rows.items() for k in (i, i.split("/")[1]) if k in c.ours}
    total = lambda col, rs=rows.values(): int(sum(r[col] for r in rs))
    ratio = lambda col: [r[f"{col}_base"] / r[f"{col}_ours"] for r in rows.values()]
    gm = lambda v: shifted_geomean(v, 0)
    fewer, tiny = gm(ratio("iters")), gm(ratio("common"))
    least = min(every.ratios, key=every.ratios.get)
    if every.ratios[least] <= 1 or rows[least]["inputs"] > 1 or not least.startswith("safety_filter/"):
        raise SystemExit("mpc: the benchmark requires a speedup on every test, with the smallest lead on a safety filter with one axis")
    rocket.note = f'The best other solver is {join(sorted({labels[x["solver"]] for x in rocket.base.values()}), "or")}, depending on the instance.'

    def worst(col):
        """How much longer the slowest step of the best other solver takes than ours, for every problem."""
        base = lambda r, i: rows[i][f"{col}_base"] if r["label"] == "TinyMPC" else 1e6 * float(others[r["name"], i][f"{col}_s"])
        return [min(base(r, c.prefix + i) for r in c.rivals) / rows[c.prefix + i][f"{col}_ours"] for c in families for i in c.ours]

    out = dict(race=flight(record["flights"], rocket, labels), spread=spread(families))
    its = [[(100 * (k + .5) / 301, v) for k, v in enumerate(record["iterations"][s])] for s in ("tinympc", "ampc")]
    out["iterations"] = key("TinyMPC", "Our solver") + chart((.8, 700), [(1, "1"), (10, "10"), (100, "100"), (500, "500")],
                                                             [(100 * k / 301, f"step {k}") for k in (1, 100, 200, 300)], its)

    ahead = sorted((r["ahead"], i.split("/")[1]) for i, r in rows.items() if i.startswith("rocket/"))
    x = lambda n: 100 * math.log2(n / 2) / 7
    lines = [[(x(n), d[i]["wall"] * 1e6) for n, i in ahead] for d in (rocket.base, rocket.ours)]
    marks = [(f'i class="{kind}"', px, v, "") for kind, line in zip(("was", "now"), lines) for px, v in line]
    marks += [(f'b class="{kind}"', *line[-1], seconds(line[-1][1] * 1e-6)) for kind, line in zip(("was", "now"), lines)]
    marks += [("em", a[0], math.sqrt(a[1] * b[1]), times(a[1] / b[1])) for a, b in (list(zip(*lines))[k] for k in (1, 3, 5, 8))]
    first = [labels[rocket.base[i]["solver"]] for _, i in ahead]
    turn = first.index(first[-1])
    longest = ahead[-1][1]
    if first != ["TinyMPC"] * turn + ["QOCO"] * (len(first) - turn) or not turn or rocket.ratios[longest] < max(rocket.ratios.values()):
        raise SystemExit(f"mpc: the text says that TinyMPC leads for short look-aheads and QOCO for long ones, and that the speedup is largest for the longest, but it is {first}")
    out["ahead"] = key("Best alternative", "Our solver") + chart((.03, 5000), [(.1, "0.1 µs"), (1, "1 µs"), (10, "10 µs"), (100, "100 µs"), (1000, "1 ms")],
                                                        [(x(n), f"{n * .05:g} s") for n in (2, 8, 32, 128)] + [(x(256), "12.8 s")], lines, marks)

    percent = lambda x: "100%" if x == 1 else f"{min(100 * x, 99.9):.1f}%" if x > .99 else f"{100 * x:.0f}%"
    shares = []
    for c in families:
        mine = {i.removeprefix(c.prefix): r for i, r in rows.items() if i.startswith(c.prefix)}
        feasible = total("feasible", mine.values())
        c.solved = {name: percent(total(col, mine.values()) / feasible) for name, col in (("Our solver", "solved_ours"), ("TinyMPC", "solved_base"))}
        c.values["solved"] = c.solved["Our solver"]
        c.values["rounds"] = f'{mean(r["rounds"] for r in mine.values()):.1f}'
        for r in c.rivals:
            if r["label"] != "TinyMPC":
                runs = [others[r["name"], c.prefix + i] for i in mine]
                shares.append(sum(int(o["solved"]) for o in runs) / feasible)
                c.solved[r["label"]] = percent(shares[-1])
                c.values[f"rounds.{r['name']}"] = f'{mean(float(o["iterations"]) for o in runs):.1f}'
        c.values["lineup"] = lineup(c)
        out[f"times_{c.key}"] = table(c, ("States", "Inputs", "Steps ahead"), {i: [f"{r[k]:.0f}" for k in ("states", "inputs", "ahead")] for i, r in mine.items()},
                                      lambda t: f"{1e6 * t:,.0f}" if t >= 1e-4 else f"{1e6 * t:#.3g}")
    rocket.also = [("faster on", tests, c.speedup) for tests, c in zip((f"all {len(every.ours)} instances", "random tracking", "safety filters"), (every, *families[:2]), strict=True)]

    # the original simulations, used during development
    with open(ROOT / "data/mpc.csv") as f:
        runs = [*csv.DictReader(f), *more]
    over = lambda split, solvers: Comparison([r for r in runs if r["split"] == split], dict(key=split, label="", ours="ampc", baseline=solvers), 0).speedup
    dev = over("dev", list(labels))
    if min(shares) < .995 or times(over("heldout", [*labels, "daqp-0.12.1-loose"])) != times(every.speedup):
        raise SystemExit("mpc: the text says that the others solve 99.5 % of the solvable steps, and that the speedup is the same if DAQP has to solve only as many as our solver")
    together = [(others["daqp-0.12.1-together", i], others["daqp-0.12.1", i]) for i in rows if i.startswith("safety_filter/")]
    if any((r["name"] + "-together", i) not in others for r in families[1].rivals if r["label"] != "TinyMPC" for i in rows if i.startswith("safety_filter/")):
        raise SystemExit("mpc: the text says that one axis at a time is the faster way for every solver except TinyMPC")
    early = gm([r["impossible_ours"] / (1e6 * float(others["daqp-0.12.1", i]["impossible_s"])) for i, r in rows.items() if i.startswith("safety_filter/")])
    if early <= 1:
        raise SystemExit("mpc: the text says that DAQP is faster on the safety filter steps without a solution")

    safety, landings = ([r for i, r in rows.items() if i.startswith(prefix)] for prefix in ("safety_filter/", "rocket/"))
    return out | dict(
        turn=f"{ahead[turn][0] * .05:g}", landing_rival=first[-1], landing_base=seconds(301 * rocket.base[longest]["wall"]), landing_ours=seconds(301 * rocket.ours[longest]["wall"]),
        rocket_steps=f'{total("steps", landings):,}', rocket_later=seconds(1e-6 * max(r["later_ours"] for r in landings)),
        tiny=times(tiny), fewer=times(fewer), cheaper=times(tiny / fewer), rounds=f'{mean(r["rounds"] for r in rows.values()):.1f}', dev=times(dev),
        early=times(early), by_axis=times(gm([float(a["time_s"]) / float(b["time_s"]) for a, b in together])), rounds_together=f'{mean(float(a["iterations"]) for a, _ in together):.1f}',
        failed=record["iterations"]["failed"], steps=f'{total("steps"):,}', solvable=f'{total("feasible", safety):,}', unsolved=total("feasible", safety) - total("solved_ours", safety),
        impossible=f'{total("steps", safety) - total("feasible", safety):,}', safety_steps=f'{total("steps", safety):,}', accepted=total("accepted_ours"),
        closer=sum(r["err_ours"] < r["err_base"] and r["errmax_ours"] < r["errmax_base"] for r in rows.values()), errors=times(gm(ratio("err"))),
        setup_min=seconds(1e-6 * min(r["setup_us"] for r in rows.values())), setup_max=seconds(1e-6 * max(r["setup_us"] for r in rows.values())),
        slowest=sum(q > 1 for q in worst("max")), later=times(min(worst("later"))), slowest_ours=seconds(1e-6 * max(r["max_ours"] for r in rows.values())))


# ---------- portfolio optimization: a race on the average instance ----------

def rebalancing():
    """The drawings in the page head, one for every case of the race: made-up trades in ten periods, and holdings before and after one period."""
    plan = json.loads((ROOT / "data/portfolio_plan.json").read_text())
    trades = sorted(plan["trades"], key=sum, reverse=True)
    most, y = max(abs(x) for row in trades for x in row), lambda k: 44 + 29 * k
    turn = sum(sum(row) > 0 for row in trades)
    line = f'<path class="line" d="M0 {y(turn) - 14.5:g}H470"/>'
    columns = ""
    for t in range(10):
        dots = ""
        for k, row in enumerate(trades):
            r, sell = 14 * math.sqrt(abs(row[t]) / most), "" if row[t] > 0 else ' class="sell"'
            if r > 1.2:
                dots += f'<circle{sell} cx="{84 + 41 * t}" cy="{y(k)}" r="{r if row[t] > 0 else max(r - 1.25, .6):.1f}"/>'
        columns += f'<g style="--t:{t}"><text x="{84 + 41 * t}" y="16">{t + 1}</text>{dots}</g>'
    names = f'<text class="side" x="0" y="16">Period</text><text class="side" x="0" y="{y(0) + 6}">Buy</text><text class="side" x="0" y="{y(turn) + 6}">Sell</text>'
    ten = f'<svg viewBox="0 0 470 446" data-case="0" role="img" aria-label="Trades of 14 stocks in ten periods. The larger a circle, the larger the trade.">{names}{line}{columns}</svg>'
    order = sorted(range(len(plan["now"])), key=lambda i: plan["now"][i] - plan["after"][i])
    x, bars = lambda v: 400 * v / .2, ""
    for k, i in enumerate(order):
        a, b = plan["now"][i], plan["after"][i]
        bars += f'<rect class="after" x="60" y="{y(k) - 10}" width="{max(x(b), 1.5):.1f}" height="20"/><rect class="now" x="60" y="{y(k) - 10}" width="{x(a):.1f}" height="20"/>'
    more = sum(plan["after"][i] > plan["now"][i] for i in order)
    names = f'<text class="side" x="0" y="{y(0) + 6}">Buy</text><text class="side" x="0" y="{y(more) + 6}">Sell</text><text class="side" x="60" y="16">Outline: now. Filled: afterward.</text>'
    one = f'<svg viewBox="0 0 470 446" data-case="1" role="img" aria-label="Holdings of 14 stocks before and after rebalancing.">{names}{bars}</svg>'
    return f'<div class="scene trades">{ten}{one}</div>'


def portfolio(comps):
    multi, single, warm = comps
    return dict(race=race([(c.label, c.t_ours, c.t_base, c.rival) for c in (multi, single)], 'faster. If our solver took one second, {rival} would take <span class="scaled">{scaled}</span>.', rebalancing(), "Problem"),
                times_multi=table(multi), times_single=table(single))


# ---------- radiation therapy: a race on single problems, and the treatment of a made-up patient ----------

def treatment():
    """The drawing in the page head, 10 units per cm around the point that the machine turns around. static/site.js adds the machine and the dose."""
    text = (ROOT / "data/cancer_plan.json").read_text().strip()
    plan = json.loads(text)
    (a, b), (x, y, r), (cx, cy), (inner, outer, opening) = plan["body"], plan["cord"], plan["center"], plan["tumor"]
    ellipse = lambda x, y, a, b: f'<ellipse cx="{10 * (x - cx):.0f}" cy="{10 * (y - cy):.0f}" rx="{10 * a:.0f}" ry="{10 * b:.0f}"/>'
    at = lambda r, side: f"{10 * (x - cx + side * r * math.cos(math.radians(opening))):.1f} {10 * (y - cy + r * math.sin(math.radians(opening))):.1f}"
    arc = lambda r, side, sweep: f"A{10 * r:.0f} {10 * r:.0f} 0 1 {sweep} {at(r, side)}"
    tumor = f'<path d="M{at(outer, -1)}{arc(outer, 1, 1)}L{at(inner, 1)}{arc(inner, -1, 0)}Z"/>'
    top, cord = 10 * (y - cy - outer), 10 * (y - cy + r)
    leads = f'd="M0 -142V{top:.0f}M0 118V{cord:.0f}"/>'
    return (f'<div class="scene" data-plan="{escape(text)}"><canvas></canvas><svg viewBox="-235 -235 470 470" role="img" aria-label="Cross-section of a made-up patient. The tumor bends around the spinal cord. '
            f'A beam moves around the body, and the dose adds up in the tumor."><circle class="ring" r="215"/><path class="halo" {leads}{ellipse(0, 0, a, b)}{"".join(ellipse(*o) for o in plan["organs"])}{tumor}{ellipse(x, y, r, r)}'
            f'<path {leads}<text y="-150">Tumor</text><text y="136">Spinal cord</text></svg></div>')


def dumbbells(rows, lo, hi, marks):
    """Our time and the other one on a logarithmic axis, and the speedup in between. A row is (name, our time, the other time)."""
    x = lambda t: 100 * math.log(t / lo) / math.log(hi / lo)
    out = "".join(f'<div class="gap{" tight" * (b / a < 6)}"><span class="name">{name}</span><div class="plot"><i style="left:{x(a):.2f}%;right:{100 - x(b):.2f}%"></i>'
                  f'<output class="now" style="right:{100 - x(a):.2f}%">{clock(a)}</output><output class="was" style="left:{x(b):.2f}%">{clock(b)}</output><b style="left:{(x(a) + x(b)) / 2:.2f}%">{times(b / a)}</b></div></div>' for name, a, b in rows)
    axis = "".join(f'<span style="left:{x(t):.2f}%">{text}</span>' for t, text in marks)
    return f'<div class="gaps">{out}<div class="gap axis"><span></span><div class="plot">{axis}</div></div></div>'


def cancer(comps):
    main, cpu, replan = comps
    with open(ROOT / "data/cancer_details.csv") as f:
        more = {r["instance"]: {k: float(v) if v else None for k, v in r.items() if k != "instance"} for r in csv.DictReader(f)}
    order = sorted(more, key=lambda i: more[i]["unknowns"])
    top, middle = order[-1], sorted(order, key=lambda i: main.base[i]["time"])[len(order) // 2]
    replan.names = {i: f'{more[i]["unknowns"]:,.0f} unknowns' for i in sorted(replan.ours, key=lambda i: replan.ours[i]["wall"])}
    top_best, top_rival = min((r["runs"][top]["time"], r["label"]) for r in main.rivals)
    top_cpu_best, top_cpu_rival = min((r["runs"][top]["time"], r["label"]) for r in cpu.rivals)
    cases = [(label, main.ours[i]["time"], main.base[i]["time"], main.rivals[0]["label"])
             for i, label in ((top, "Largest instance"), (middle, "Middle"), (order[0], "Smallest"))]
    average = lambda d, names: shifted_geomean([d[i]["time"] for i in names], 0)
    sizes = [(name, [i for i in order if lo < more[i]["core"] <= hi]) for lo, hi, name in ((0, 1500, "Up to 1,500"), (1500, 2500, "1,500 to 2,500"), (2500, 5000, "2,500 to 5,000"), (5000, 10000, "5,000 to 10,000"), (10000, 1e9, "More than 10,000"))]
    number = lambda t: f"{t:,.0f}" if t >= 100 else f"{t:#.3g}" if t >= 1 else f"{t:.2f}"
    body = "".join(f'<tr><th>{i}</th><td>{more[i]["unknowns"]:,.0f}</td><td>{more[i]["core"]:,.0f}</td><td class="g">{number(main.base[i]["wall"])}</td>'
                   f'<td class="g">{number(main.ours[i]["wall"])}</td><td><b>{times(main.ratios[i])}</b></td><td>{number(cpu.ours[i]["wall"])}</td></tr>' for i in order)
    head = '<tr><th>Instance</th><th>Unknowns</th><th>Decisions</th><th class="g">CuClarabel</th><th class="g">Our solver</th><th>Speedup</th><th>Our solver, CPU</th></tr>'
    cell = lambda x: number(x["wall"]) if x["solved"] else "not solved"
    col = lambda k: [r[k] for r in more.values() if r[k]]
    share = more[top]["core"] / more[top]["unknowns"]
    return dict(
        race=race(cases, "faster than {rival} on this instance. " + overall(f"{times(main.speedup)} on average over all {len(main.ours)} instances.") + '<span class="left"></span>', treatment()),
        lineup=lineup(main), cores=lineup(cpu),
        others=more_times("Instance", order, [("On a GPU", main.rivals[1:]), ("On a CPU", cpu.rivals)], cell), top_best=duration(top_best), top_rival=top_rival,
        median=short(median(x["time"] for x in main.ours.values())), longest=short(max(x["time"] for x in main.ours.values())), cpu_gpu=f"{cpu.t_ours / main.t_ours:.1f}",
        gaps=dumbbells([(f"{name} ({len(g)})", average(main.ours, g), average(main.base, g)) for name, g in sizes], .035, 6500, [(.1, "0.1 s"), (1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min")]), times=f'<div class="scroll"><table><thead>{head}</thead><tbody>{body}</tbody></table></div>',
        top_ours=seconds(main.ours[top]["time"]), top_base=duration(main.base[top]["time"]), top_cpu=seconds(cpu.ours[top]["time"]), top_cpu_base=duration(top_cpu_best), top_cpu_rival=top_cpu_rival,
        top_replan=seconds(replan.ours[top]["time"]), top_unknowns=f'{more[top]["unknowns"]:,.0f}', top_core=f'{more[top]["core"]:,.0f}',
        side=f"{266 * share:.1f}", corner=f"{268 - 266 * share:.1f}", inner=f"{268 - 266 * share:.1f}",
        steps_min=f'{min(col("steps")):,.0f}', steps_max=f'{max(col("steps")):,.0f}')


# ---------- unit commitment: speedups by test set and by size ----------

def schedule():
    """The drawing in the page head: a plan for ten plants over one day, computed by our solver. Every block is one plant in one hour, as high as its output."""
    plan = json.loads((ROOT / "data/uc_plan.json").read_text())
    order = sorted(plan, key=lambda row: (-sum(x > 0 for x in row), -sum(row)))
    top, hours, blocks = max(map(sum, zip(*plan))), len(plan[0]), ""
    for t in range(hours):
        y, column = 400, ""
        for row in order:
            part = "" if min(row) > 0 else ' class="part"'
            if row[t] > 0:
                h = 380 * row[t] / top
                column += f'<rect x="{19 * t + 7}" y="{y - h:.1f}" width="16" height="{h - 3:.1f}"{part}/>'
                y -= h
        blocks += f'<g style="--t:{t}">{column}</g>'
    hour = "".join(f'<text x="{19 * t + 15}" y="426">{name}</text>' for t, name in ((0, "12 am"), (6, "6 am"), (12, "12 pm"), (18, "6 pm")))
    return f'<div class="scene plan"><svg viewBox="-12 0 482 436" role="img" aria-label="Output of ten power plants in each hour of a day, stacked. Some run all day, others only while demand is high.">{blocks}<path d="M0 401H470"/>{hour}</svg></div>'


def uc(comps, rows):
    every, *sets = comps
    more, average = details("uc"), lambda d, names: shifted_geomean([d[i]["time"] for i in names], 0)
    number = lambda i, k: int(more[i][k])
    span = lambda v: f"{min(v):,}" if min(v) == max(v) else f"{min(v):,} to {max(v):,}"
    every.also = [("faster on", name, c.speedup) for c, name in zip(sets, ("950 plants", "610 plants"))] + [("faster on", "power networks", c.speedup) for c in sets if c.key == "network"]
    sizes = [(1, 20, "10 to 20"), (21, 59, "36 to 58"), (60, 110, "75 to 100"), (111, 250, "125 to 250"), (251, 700, "290 to 650"), (701, 9999, "More than 800")]
    single = [i for i in every.ours if not number(i, "failures")]
    groups = [(name, [i for i in single if lo <= number(i, "plants") <= hi]) for lo, hi, name in sizes]
    by_size = [(f"{name} plants", average(every.ours, g), average(every.base, g)) for name, g in groups]
    count = lambda d, names: sum(d[i]["solved"] for i in names)
    summary = plain(["Test set", "Instances", "Plants", "Hours", "Gurobi", "Our solver", "Our speedup", "Solved by Gurobi", "Solved by ours"],
                    [[c.label, len(c.ours), span([number(c.prefix + i, "plants") for i in c.ours]), span([number(c.prefix + i, "hours") for i in c.ours]).replace("24 to 168", "24 to 168" if c is every else "24 or 168"),
                      short(c.t_base), short(c.t_ours), f"<b>{times(c.speedup)}</b>", count(c.base, c.ours), count(c.ours, c.ours)] for c in sets + [every]])
    ours, base = every.ours, every.base
    ferc = max((i for i in more if i.startswith("ferc/")), key=lambda i: number(i, "plants"))
    again = {r["instance"] for r in rows if r["solver"] == "ucsolve" and r["time_limit_s"] == "3600"}  # still open after the first runs, which had one minute
    minute = lambda d, late=(): sum(x["solved"] and x["time"] <= 60 for i, x in d.items() if i not in late)
    if any(r["status"] != "solved" and r["time_limit_s"] != "3600" for i in ours if not ours[i]["solved"] for r in rows if r["instance"] == i):
        raise SystemExit("uc: the text says that both solvers had one hour")
    heads = [(c, min((i for i in c.ratios if c.ours[i]["solved"] and c.base[i]["solved"]), key=lambda i: abs(math.log(c.ratios[i] / c.speedup)))) for c in (sets[0], sets[1], sets[-1])]  # the most typical instance of each set, not the best one
    first, typical = heads[0]
    if number(first.prefix + typical, "hours") != 48:
        raise SystemExit("uc: the text says that the first instance covers two days")
    return dict(race=race([(f'{number(c.prefix + i, "plants"):,} plants', c.ours[i]["time"], c.base[i]["time"], c.rival) for c, i in heads], 'faster than {rival} on this instance. ' + overall(f"{times(every.speedup)} on average over all {len(ours)} instances.") + '<span class="left"></span>', schedule()),
                head_plants=f'{number(first.prefix + typical, "plants"):,}', head_ours=clock(first.ours[typical]["time"]), head_base=clock(first.base[typical]["time"]),
                sizes=dumbbells(by_size, .004, 300, [(.1, "0.1 s"), (1, "1 s"), (10, "10 s")]), sets=summary, single=len(single),
                solved=count(ours, ours), solved_base=count(base, base), slower=sum(r < 1 for r in every.ratios.values()), neither=sum(not ours[i]["solved"] and not base[i]["solved"] for i in ours),
                only_base=sum(base[i]["solved"] and not ours[i]["solved"] for i in ours), hundred=sum(r >= 100 for r in every.ratios.values()),
                minute=minute(ours, again), minute_base=minute(base), ferc_base=duration(base["ferc/2015-10-01_hw"]["time"]),
                worst_gap=f'{100 * max(float(r["gap"]) for r in rows if r["solver"] == "ucsolve" and not ours[r["instance"]]["solved"]):.1f}%', violation=f'{max(float(r["primal_res"]) for r in rows if r["primal_res"]):.1e}'.replace("e-0", "e-"),
                plants=f'{number(ferc, "plants"):,}', variables=f'{number(ferc, "variables"):,}', prices=2 * number(ferc, "hours"),
                largest=times(by_size[-1][2] / by_size[-1][1]), smallest=times(by_size[0][2] / by_size[0][1]), longest_failures=f'{max(number(i, "failures") for i in more):,}',
                times="".join(f"<h3>{escape(c.label)}</h3>" + table(c, ("Instance", "Plants", "Hours"), {i: (i, f'{number(c.prefix + i, "plants"):,}', more[c.prefix + i]["hours"]) for i in c.ours}) for c in sets))


# ---------- traffic assignment: three new road networks, and six that were used during development ----------

CITIES = {"Sydney": "Sydney", "Philadelphia": "Philadelphia", "Berlin-Center": "Berlin", "ChicagoRegional": "Chicago", "ChicagoSketch": "Chicago, main roads", "Winnipeg": "Winnipeg", "Barcelona": "Barcelona", "Anaheim": "Anaheim", "SiouxFalls": "Sioux Falls"}


def city(names):
    """The maps in the page head, one for every case of the race: all roads with traffic, in five widths."""
    maps = json.loads((ROOT / "data/traffic_map.json").read_text())
    return '<div class="scene city">' + "".join(
        f'<svg viewBox="0 0 600 600" data-case="{k}" role="img" aria-label="Map of the roads in and around {CITIES[i]}. The more traffic a road carries, the thicker its line.">'
        + "".join(f'<path style="--w:{w}" d="{d}"/>' for w, d in zip((.9, 1.6, 2.8, 4.6, 7.5), maps[i])) + "</svg>" for k, i in enumerate(names)) + "</div>"


def traffic(comps):
    """The headline is about the new networks with one thread. The other tables come from the longer list of runs."""
    main, = comps
    size = {r["instance"]: {k: int(r[k]) for k in ("zones", "nodes", "links", "pairs")} | dict(split=r["split"]) for r in read("traffic_instances")}
    every, extra = defaultdict(list), read("traffic_extra")
    for r in extra:
        every[r["instance"], r["solver"], int(r["threads"]), r["target_rg"]].append(r)
    labels = {r["name"]: r["label"] for r in main.rivals}
    limit = lambda i: float(every[i, "tap", 1, "1e-06"][0]["time_limit_s"])

    def time(i, solver, threads=1, gap="1e-06"):
        """Median in seconds. Infinite if a run did not reach the gap, None if there are no runs."""
        rs = every.get((i, solver, threads, gap))
        return rs and (median(float(r["time_s"]) for r in rs) if all(r["status"] == "solved" for r in rs) else math.inf)

    def fastest(i, threads=1):
        """The fastest other solver on one network with at most this many threads. Most of them can only use one."""
        return min((t, labels[s], k) for s in labels for k in {1, threads} if (t := time(i, s, k)))

    new = list(main.ours)
    if new != ["Berlin-Center", "Philadelphia", "Sydney"] or any(time(i, "tap") != main.ours[i]["time"] for i in new):
        raise SystemExit("traffic: the two result files differ, or the new networks are not the three that the text names")
    new.sort(key=lambda i: -size[i]["links"])
    old = sorted((i for i in size if i not in new), key=lambda i: -size[i]["links"])
    gaps = {"1e-06": "1e-6", "1e-04": "1e-4", "1e-10": "1e-10"}
    ours = [r for r in extra if r["solver"] == "tap"]
    if any(r["status"] != "solved" for r in ours) or any(r["checker_pass"] != "true" for r in extra if r["status"] == "solved"):
        raise SystemExit("traffic: the text says that our solver solved everything, and that the checker accepted every result")
    lead = min(t / time(i, "tap", k, g) for (i, s, k, g) in every if s in labels and (t := time(i, s, k, g)))
    cross = min(min(t for s in labels for m in {1, k} if (t := time(i, s, m, g))) / time(i, "tap", k, g) for i in size for k in (1, 8) for g in gaps)
    if min(lead, cross) <= 1 or any(time("Sydney", s, 1, "1e-10") < math.inf for s in labels):
        raise SystemExit("traffic: the text says that our solver was always the fastest, and the only one to reach 1e-10 on Sydney with one thread")

    average = lambda solver, threads: shifted_geomean([min(limit(i), time(i, solver, threads) or time(i, solver)) for i in new], 0)
    ours8, (base8, name8) = average("tap", 8), min((average(s, 8), labels[s]) for s in labels)
    best = {i: fastest(i) for i in new + old}
    summary = plain(["Network", "Zones", "Road links", "Our solver", "Fastest alternative", "Speedup", "Our solver", "Fastest alternative", "Speedup"],
                    [[CITIES[i], f'{size[i]["zones"]:,}', f'{size[i]["links"]:,}'] + [x for k in (1, 8) for t, name, m in [fastest(i, k)] for x in
                     (short(time(i, "tap", k)), f'{short(t)}<br><small>{name}{", 1 thread" * (m < k)}</small>', f'<b>{times(t / time(i, "tap", k))}</b>')] for i in new],
                    '<tr><th colspan="3"></th><th colspan="3" class="g">One thread</th><th colspan="3" class="g">Eight threads</th></tr>', 15)

    def cell(i, s, k, g):
        t = time(i, s, k, g)
        failed = t == math.inf and all(r["status"] == "failed" for r in every[i, s, k, g])
        return "" if not t else seconds(t) if t < math.inf else "out of memory" if failed else f"> {limit(i):.0f} s"
    def view(g):
        head, groups = ["Solver"] + [CITIES[i] for i in new + old], f'<tr><th></th><th colspan="{len(new)}" class="g">New networks</th><th colspan="{len(old)}" class="g">Used during development</th></tr>'
        lines = lambda k, names: [[name] + [cell(i, s, k, g) for i in new + old] for s, name in names if any((i, s, k, g) in every for i in size)]
        order = [("tap", "<b>Our solver</b>")] + [(r["name"], r["label"]) for r in main.rivals]
        return "".join(f"<h3>{title}</h3>" + plain(head, lines(k, order), groups, 13) for k, title in ((1, "One thread"), (8, "Eight threads")))

    parts = [("full", "The full solver"), ("scalar-labels", "One zone at a time"), ("dijkstra", "No road hierarchy"), ("no-pool", "No shared choices")]
    spent = [(name, time("ChicagoRegional", f"tap:{k}")) for k, name in parts]
    if [t < math.inf for _, t in spent] != [True, True, True, False]:
        raise SystemExit("traffic: the text says that only the version without shared choices does not finish")
    bars = "".join(f'<div class="{"ours" * (k == 0)}"><span class="name">{name}</span><span class="bar" style="--x:{min(t, 120) / 120:.5f}"><i></i><output>{seconds(t) if t < 120 else "> 120 s"}</output></span>'
                   f'<span>{times(t / spent[0][1]) if 120 > t > spent[0][1] else ""}</span></div>' for k, (name, t) in enumerate(spent))

    exact = lambda split: [r for r in extra if r["target_rg"] == "1e-10" and r["status"] == "solved" and size[r["instance"]]["split"] == split]
    values = defaultdict(list)
    for r in exact("heldout"):
        values[r["instance"]].append(float(r["objective"]))
    power = lambda x: f"{x:.1e}".replace("e-0", "e-")
    top, words = new[0], {6: "six", 9: "nine"}
    # the homepage and the text name the three codes, each with its best method
    main.also = [("faster than", code, min(r["time"] for r in main.rivals if r["label"].startswith(code)) / main.t_ours) for code in ("tap-b", "TAsK")]
    if times(main.also[0][2]) != times(main.speedup) or not name8.startswith("tap-b"):
        raise SystemExit("traffic: the text says that open-TNM and tap-b are tied, and that tap-b is the fastest alternative with eight threads")
    return dict(race=race([(CITIES[i], main.ours[i]["time"], *best[i][:2]) for i in new], 'faster than {rival} on this network. ' + overall(f"Over all three networks: {times(main.speedup)} faster than open-TNM, the fastest of nine alternatives on average.") + '<span class="left"></span>', city(new)),
                summary=summary, times=either("g", "Precision", [(v, name, view(g)) for v, (g, name) in zip("abc", gaps.items())]),
                without=f'<div class="lineup plain parts"><div class="head"><span>Version</span><span>Time for Chicago</span><span>Slower by</span></div>{bars}</div>',
                gaps=dumbbells([(CITIES[i] + ("<br><small>new</small>" if i in new else ""), time(i, "tap"), best[i][0]) for i in sorted(size, key=lambda i: -size[i]["links"])], 3e-5, 4000, [(1e-3, "1 ms"), (1e-2, "10 ms"), (.1, "0.1 s"), (1, "1 s"), (10, "10 s"), (100, "100 s")]),
                ours=seconds(main.ours[top]["time"]), base=duration(best[top][0]), hundred_ours=f"{100 * main.ours[top]['time'] / 60:.0f} minutes", hundred_base=f"{100 * best[top][0] / 3600:.0f} hours",
                zones=f'{size[top]["zones"]:,}', links=f'{size[top]["links"]:,}', pairs=f'{size[top]["pairs"] / 1e6:.1f} million', chicago=f'{size["ChicagoRegional"]["zones"]:,}',
                each=times(shifted_geomean([best[i][0] / main.ours[i]["time"] for i in new], 0)), each_min=times(min(best[i][0] / main.ours[i]["time"] for i in new)), each_max=times(max(best[i][0] / main.ours[i]["time"] for i in new)),
                rivals=words[len(main.rivals)],
                eight=times(base8 / ours8), eight_max=short(max(time(i, "tap", 8) for i in new)), scale_min=f"{min(time(i, 'tap') / time(i, 'tap', 8) for i in new):.1f}", scale_max=f"{max(time(i, 'tap') / time(i, 'tap', 8) for i in new):.1f}",
                smallest=times(cross), sioux=times(best["SiouxFalls"][0] / time("SiouxFalls", "tap")), networks=words[len(size)], old=words[len(old)],
                strict=seconds(time("Sydney", "tap", 1, "1e-10")), strict_all=seconds(max(time(i, "tap", 1, "1e-10") for i in size)),
                off=power(max(abs(float(r["obj_rel_diff_to_reference"])) for r in exact("dev") if r["solver"] == "tap")), agree=power(max(max(v) / min(v) - 1 for v in values.values())),
                accepted=f'{sum(r["status"] == "solved" and r["solver"] in {"tap", *labels} for r in extra):,}')


# ---------- GO Competition: our results against those of the teams, by objective ----------

AHEAD_GO = {"D1": "8 hours", "D2": "48 hours", "D3": "7 days"}


def percent(x):
    return "no valid plan" if math.isinf(x) else f"{100 * x:.3f}%" if abs(x) < .1 else f"{100 * x:.1f}%"


def signed(x):
    digits = next((d for d in (3, 4) if round(abs(100 * x), d)), 5) if x and not math.isinf(x) else 3
    return "no valid plan" if math.isinf(x) else f"{100 * x:+.{digits}f}%"


def final(rows, sign):
    """Our result and the best one of any team for every case. gain: by which part ours is better. The sign is -1 for a cost and 1 for a value.
    In two cases no team had a valid plan that is worth more than nothing; there the gain is infinite."""
    ours = {r["instance"]: r for r in rows if r["solver"] == "ours"}
    best = {r["instance"]: float(r["objective"]) for r in rows if r["solver"] == "best-team"}
    gain = {i: math.inf if best[i] <= 0 else sign * (float(ours[i]["objective"]) / best[i] - 1) for i in ours if i in best}
    t = [float(r["time_s"]) for r in ours.values()]
    values = dict(n=len(gain), total=len(ours), share=f"{100 * sum(g > 0 for g in gain.values()) / len(gain):.0f}%", better=sum(g > 0 for g in gain.values()), worse=sum(g <= 0 for g in gain.values()), behind=percent(-min(gain.values())), gain=percent(median(gain.values())),
                  most=percent(max(g for g in gain.values() if g < math.inf)), time=seconds(median(t)), longest=f"{max(t) / 60:.1f} minutes", minute=sum(x < 60 for x in t), under_ten=sum(x < 600 for x in t), typical_time=f"{median(t):.1f} seconds" if median(t) < 60 else f"{median(t) / 60:.1f} minutes")
    return ours, best, gain, values


def closest(challenge, group):
    """The four teams that come closest to our results, and by how much they are behind."""
    with open(ROOT / "data/go_teams.csv") as f:
        near = [(r["team"], float(r["median_gap"])) for r in csv.DictReader(f) if r["challenge"] == challenge and r["group"] == group and "Benchmark" not in r["team"].title()][:4]
    names = {"Lawrence Livermore National Laboratory": "Lawrence Livermore National Lab", "Georgia Institute of Technology (Sun)": "Georgia Tech (Sun)", "gravityx": "GravityX", "NU_Columbia_Artelys": "NU, Columbia, Artelys"}
    return [(names.get(t, t), g) for t, g in near]


def teams(challenge, group, label):
    near = closest(challenge, group)
    line = lambda name, x, text: f'<div class="team" style="--x:{x:.4f}"><span>{escape(name)}</span><i></i><output>{text}</output></div>'
    return f"<p>{label}</p>" + line("Our solver", 0, "0") + "".join(line(t, g / near[-1][1], f"{100 * g:#.2g}%") for t, g in near)


def lead(challenge, words, note):
    """What the homepage says about the teams, in the same form as the times of the other problems."""
    first, *rest = closest(challenge, "all")
    also = [(f"{100 * g:#.2g}%", words, t.removesuffix(" University").removesuffix(" (Sun)")) for t, g in rest]
    return behind([("ours", "Our solver", 0, "0"), ("", "Next best", 1, f"{100 * first[1]:#.2g}%")], also, note.format(first[0]))


def by_grid(ours, more):
    """grid -> its cases, in the order of the size"""
    grids = defaultdict(list)
    for i in ours:
        grids[i.rsplit("/", 1)[0].split("/")[1]].append(i)
    return dict(sorted(grids.items(), key=lambda kv: (int(more[kv[1][0]]["buses"]), kv[0])))


def network():
    """A made-up grid with two plants and three cities. Shows for two plans what every line carries if one of them fails (linear power flow, equal lines)."""
    lines, limit, demand, price = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4)], 100, {1: 50, 2: 70, 4: 60}, (20, 30)
    def loads(first, out):
        a = [[0.] * 5 for _ in range(4)]  # node 4 has angle zero
        for k, (i, j) in enumerate(lines):
            if k != out:
                for x, y in ((i, j), (j, i)):
                    if x < 4:
                        a[x][x] += 1
                        if y < 4:
                            a[x][y] -= 1
        for x in range(4):
            a[x][4] = {0: first, 3: sum(demand.values()) - first}.get(x, 0) - demand.get(x, 0)
        for x in range(4):
            for y in range(4):
                if x != y:
                    f = a[y][x] / a[x][x]
                    a[y] = [p - f * q for p, q in zip(a[y], a[x])]
        angle = [a[x][4] / a[x][x] for x in range(4)] + [0]
        return [0 if k == out else round(100 * abs(angle[i] - angle[j]) / limit) for k, (i, j) in enumerate(lines)]
    safe = lambda g, outs: all(max(loads(g, out)) <= 100 for out in outs)
    total = sum(demand.values())
    first = {"cheap": max(g for g in range(0, total + 1, 5) if safe(g, [None])), "safe": max(g for g in range(0, total + 1, 5) if safe(g, [None, *range(len(lines))]))}
    data = {plan: dict(plants=[g, total - g], cost=f"${g * price[0] + (total - g) * price[1]:,} per hour", loads=[loads(g, None)] + [loads(g, k) for k in range(len(lines))]) for plan, g in first.items()}
    at = [(48, 176), (196, 62), (196, 290), (412, 62), (412, 290)]
    now, wires = data["cheap"]["loads"][1], ""
    for k, (i, j) in enumerate(lines):
        (x1, y1), (x2, y2) = at[i], at[j]
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        text = "fails" if k == 0 else f"{now[k]}%"
        wires += (f'<g class="wire{" out" * (k == 0)}{" over" * (now[k] > 100)}" style="--w:{now[k] / 100}" tabindex="0" role="button" aria-label="Line {k + 1}"><path class="hit" d="M{x1} {y1}L{x2} {y2}"/>'
                  f'<path d="M{x1} {y1}L{x2} {y2}"/><rect x="{x - 29:g}" y="{y - 14:g}" width="58" height="28"/><text x="{x:g}" y="{y + 6:g}">{text}</text></g>')
    plants = "".join(f'<circle cx="{at[n][0]}" cy="{at[n][1]}" r="33"/><text class="in plant" x="{at[n][0]}" y="{at[n][1] + 7}">{data["cheap"]["plants"][k]}</text>'
                     f'<text x="{at[n][0]}" y="{at[n][1] - 44}">${price[k]}</text>' for k, n in enumerate((0, 3)))
    cities = "".join(f'<path class="city" d="M{at[n][0] - 26} {at[n][1] - 26}h52v52h-52z"/><text class="in" x="{at[n][0]}" y="{at[n][1] + 7}">{mw}</text>' for n, mw in demand.items())
    return (f'<div class="outage" data-plans="{escape(json.dumps(data))}"><form>{switch("plan", "Plan", [("cheap", "Cheapest plan"), ("safe", "Safe plan")])}<button type="button">Next failure</button></form>'
            f'<svg viewBox="0 0 460 330" role="group" aria-label="A grid with two plants, three cities and six lines">{wires}{plants}{cities}</svg><p aria-live="polite"><b>{data["cheap"]["cost"]}</b> <span>{failure(now)}</span></p></div>')


def flexible():
    """The same grid for Challenge 2: after a failure the plants change their output, and with flexible demand the cities use less. From art/go2_plan.py."""
    grid = json.loads((ROOT / "data/go2_plan.json").read_text())
    data = {}
    for name in ("flexible", "fixed"):
        plan = grid["plans"][name]
        states = []
        for k, now in enumerate(plan["states"]):
            less = sum(grid["demand"]) - sum(now["cities"])
            say = "All lines work." if k == 0 else "One line fails. " + (f"The cities use {less} MW less for a while." if less else "All cities still get their full demand.")
            states.append(now | dict(say=say))
        data[name] = dict(cost=f"${plan['cost']:,} per hour", states=states)
    at = [(48, 176), (196, 62), (196, 290), (412, 62), (412, 290)]
    now, wires, plants, cities = data["flexible"]["states"][1], "", "", ""
    for k, (i, j) in enumerate(grid["lines"]):
        (x1, y1), (x2, y2) = at[i], at[j]
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        wires += (f'<g class="wire{" out" * (k == 0)}" style="--w:{now["loads"][k] / 100}" tabindex="0" role="button" aria-label="Line {k + 1}"><path class="hit" d="M{x1} {y1}L{x2} {y2}"/>'
                  f'<path d="M{x1} {y1}L{x2} {y2}"/><rect x="{x - 29:g}" y="{y - 14:g}" width="58" height="28"/><text x="{x:g}" y="{y + 6:g}">{"fails" if k == 0 else str(now["loads"][k]) + "%"}</text></g>')
    for k, (x, y) in enumerate((at[0], at[3])):
        plants += f'<circle cx="{x}" cy="{y}" r="33"/><text class="in plant" x="{x}" y="{y + 7}">{now["plants"][k]}</text><text x="{x}" y="{y - 44}">${grid["price"][k]}</text>'
    for k, (x, y) in enumerate((at[1], at[2], at[4])):
        full = grid["demand"][k]
        cities += (f'<g class="uses{" less" * (now["cities"][k] < full)}" data-full="{full}" style="--full:{now["cities"][k] / full:g}"><path class="most" d="M{x - 26} {y - 26}h52v52h-52z"/>'
                   f'<path class="city" d="M{x - 26} {y - 26}h52v52h-52z"/><text class="in" x="{x}" y="{y + 18}">{now["cities"][k]}</text></g>')
    return (f'<div class="outage" data-plans="{escape(json.dumps(data))}"><form>{switch("plan", "Demand", [("flexible", "Flexible"), ("fixed", "Fixed")])}<button type="button">Next failure</button></form>'
            f'<svg viewBox="0 0 460 330" role="group" aria-label="A grid with two plants, three cities and six lines">{wires}{plants}{cities}</svg><p aria-live="polite"><b>{data["flexible"]["cost"]}</b> <span>{now["say"]}</span></p></div>')


def failure(loads):
    return f"One line fails, and another one has to carry {max(loads)}% of its limit."


def go1(rows):
    ours, best, gain, values = final(rows, -1)
    more = details("go1")
    grids, money = by_grid(ours, more), lambda x: f"{float(x):,.0f}"
    top = max(median(gain[i] for i in v) for v in grids.values())
    bars = "".join(f'<div class="ours"><span class="name">{int(more[v[0]]["buses"]):,} buses</span><span class="bar" style="--x:{median(gain[i] for i in v) / top:.4f}"><i></i><output>{percent(median(gain[i] for i in v))}</output></span>'
                   f'<span>{sum(gain[i] > 0 for i in v)} of {len(v)}</span><span>{short(median(float(ours[i]["time_s"]) for i in v))}</span></div>' for v in grids.values())
    cost, clocks = "", ""
    steps = [("Read", "read"), ("First plan", "first_plan"), ("Improve plan", "improve_plan"), ("Check failures", "check_failures"), ("Set limits", "set_limits"), ("Hard failures", "hard_failures"), ("Other", "other"), ("Saving to disk", "saving_to_disk")]
    for name, v in grids.items():
        title = f'<h3>{int(more[v[0]]["buses"]):,} buses ({name})</h3>'
        cost += title + plain(["Case", "Failures", "Our cost", "Best team", "Saving", "Generation", "Penalty, normal operation", "Penalty, failures"],
                              [[i.rsplit("/", 1)[1], money(more[i]["failures_checked"]), money(ours[i]["objective"]), money(best[i]), signed(gain[i]), money(more[i]["generation_cost"]), f'{float(more[i]["penalty_normal_operation"]):,.2f}', f'{float(more[i]["penalty_failures"]):,.2f}'] for i in v])
        clocks += title + plain(["Case", "Total"] + [s for s, _ in steps], [[i.rsplit("/", 1)[1], ours[i]["time_s"]] + [more[i][k] for _, k in steps] for i in v])
    dollars = {n: median(best[i] - float(ours[i]["objective"]) for i in v) for n, v in grids.items()}
    values |= dict(lead=lead("go1", "extra cost", f"Extra cost compared with our plans, median over {len(gain)} cases. {{}} came closest. Our median time is {values['time']}."),
                   race=f'<div class="teams">{teams("go1", "all", "Extra cost compared with our plans, median over all cases")}</div>{network()}', grids=f'<div class="lineup finals"><div class="head"><span>Grid</span><span>Saving over the best team</span><span>Cheaper in</span><span>Our time</span></div>{bars}</div>',
                   results=either("r", "Table", [("a", "Costs", cost), ("b", "Times", clocks)]), dollars=f"${max(dollars.values()):,.0f}", networks=len(grids), largest=f'{max(int(r["buses"]) for r in more.values()):,}',
                   failures=f'{max(int(r["failures_checked"]) for r in more.values()):,}', penalty=f'{100 * median(float(r["penalty_share"]) for r in more.values()):.2f}%', most_penalty=f'{100 * max(float(r["penalty_share"]) for r in more.values()):.2f}%',
                   hard=f'{100 * sum(float(r["hard_failures"]) for r in more.values()) / sum(float(r["time_s"]) for r in ours.values()):.0f}%', check=f'{100 * sum(float(r["check_failures"]) for r in more.values()) / sum(float(r["time_s"]) for r in ours.values()):.0f}%')
    return values


def go2(rows):
    ours, best, gain, values = final(rows, 1)
    more, money = details("go2"), lambda x: f"{float(x):,.0f}"
    first = {r["instance"]: float(r["objective"]) for r in rows if r["solver"] == "first-version"}  # finished before the final was downloaded, and never switched lines
    earlier = {i: first[i] / best[i] - 1 for i in ours}
    groups, cost, clocks, lines = by_grid(ours, more), "", "", ""
    parts = [("Value to consumers", "value_to_consumers"), ("Generation", "generation"), ("Running", "running"), ("Starts and stops", "starts_and_stops"), ("Penalties", "penalties")]
    wins = lambda g, v: f"{sum(g[i] > 0 for i in v)} of {len(v)}"
    for name, v in groups.items():
        size = f'{int(more[v[0]]["buses"]):,}'
        most = max(int(more[i]["failures"]) for i in v)
        lines += f'<tr><th>{size}</th><td>{most:,}</td><td>{signed(median(gain[i] for i in v))}</td><td>{wins(gain, v)}</td><td>{wins(earlier, v)}</td><td>{short(median(float(ours[i]["time_s"]) for i in v))}</td></tr>'
        title, number = f"<h3>{size} buses ({name})</h3>", lambda i: i.rsplit("/", 1)[1]
        cost += title + plain(["Scenario", "Our value", "Best team", "Gain", "Our first version", "Gain"] + [s for s, _ in parts],
                              [[number(i), money(ours[i]["objective"]), money(best[i]), signed(gain[i]), money(first[i]), signed(earlier[i])] + [money(more[i][k]) for _, k in parts] for i in v], size=14)
        clocks += title + plain(["Scenario", "Failures", "Normal operation", "All failures", "Total"], [[number(i), money(more[i]["failures"]), more[i]["time_plan"], more[i]["time_failures"], ours[i]["time_s"]] for i in v])
    head = "<tr><th>Buses</th><th>Failures, up to</th><th>Gain</th><th>Better in</th><th>First version better in</th><th>Our time</th></tr>"
    label, example = "Value lost compared with our plans, median over all scenarios", json.loads((ROOT / "data/go2_plan.json").read_text())["plans"]
    plan, failures = ([float(r[k]) for r in more.values()] for k in ("time_plan", "time_failures"))
    twice = "go2/02020/260"  # the one scenario that was also in the sandbox
    fresh = [i for i in gain if i.split("/")[1] in ("03288", "03970", "04601", "08718", "10480", "17700", "19402")]  # grids that were not in the data used for development
    lost = 100 * median(float(r["penalties"]) / float(ours[i]["objective"]) for i, r in more.items())
    if {i.split("/")[1] for i, g in gain.items() if g <= 0} != {"12209"}:
        raise SystemExit("go2: the text says that all scenarios with a better team are on the grid with 12,209 buses")
    if max(plan) > 300:
        raise SystemExit("go2: the text says that no plan for normal operation took longer than 5 minutes")
    values |= dict(lead=lead("go2", "value lost", f"Value lost compared with our plans, median over {len(gain)} scenarios. {{}} came closest. As in Division 3, our plans had 5 minutes and could switch lines."),
                   race=f'<div class="teams">{teams("go2", "all", label)}</div>{flexible()}', grids=f'<div class="scroll"><table class="narrow"><thead>{head}</thead><tbody>{lines}</tbody></table></div>',
                   results=either("r", "Table", [("a", "Values", cost), ("b", "Times", clocks)]), networks=len(groups), largest=f'{max(int(r["buses"]) for r in more.values()):,}',
                   failures=f'{max(int(r["failures"]) for r in more.values()):,}', checked=f'{sum(int(r["failures"]) for r in more.values()):,}', first_better=sum(g > 0 for g in earlier.values()), first_fresh=wins(earlier, fresh),
                   plan_time=short(median(plan)), failures_time=short(median(failures)), without=wins(gain, [i for i in gain if i != twice]), fresh=len({i.split("/")[1] for i in fresh}), fresh_wins=wins(gain, fresh), fixed_mw=example["fixed"]["states"][0]["plants"][0], flexible_mw=example["flexible"]["states"][0]["plants"][0],
                   penalty=f"{lost:.2g}%" if lost >= .001 else "under 0.001%")
    return values


def hours():
    """The drawing in the page head: a made-up grid at four times of one day. The plan is from art/go3_plan.py."""
    plan = json.loads((ROOT / "data/go3_plan.json").read_text())
    at, cells = [(22, 118), (196, 56), (196, 180), (82, 56), (82, 180), (139, 118)], ""
    for k, (hour, name) in enumerate(((3, "3 am"), (10, "10 am"), (18, "6 pm"), (23, "11 pm"))):
        now = plan["hours"][hour]
        lines = "".join(f'<path style="--w:{w}" d="M{at[i][0]} {at[i][1]}L{at[j][0]} {at[j][1]}"/>' for (i, j), w in zip(plan["lines"], now["loads"]))
        plants = "".join(f'<circle class="{"on" if p else "off"}" cx="{x}" cy="{y}" r="19"/>' + (f'<text class="in" x="{x}" y="{y + 5}">{p}</text>' if p else "") for (x, y), p in zip(at, now["plants"]))
        cities = "".join(f'<path class="on" d="M{x - 17} {y - 17}h34v34h-34z"/><text class="in" x="{x}" y="{y + 5}">{mw}</text>' for (x, y), mw in zip(at[3:], now["cities"]))
        cells += f'<g transform="translate({244 * (k % 2) + 2} {226 * (k // 2) + 4})"><text class="side" x="0" y="20">{name}</text>{lines}{plants}{cities}</g>'
    return ('<div class="scene hours"><svg viewBox="0 0 470 440" role="img" aria-label="A small grid with three plants and three cities at four times of a day. '
            f'One plant runs at 3 am, two at 10 am, three at 6 pm and two at 11 pm.">{cells}</svg></div>')


def go3(rows):
    ours, best, gain, values = final(rows, 1)
    more = details("go3")
    groups, money = by_grid(ours, more), lambda x: f"{float(x):,.0f}"
    of = lambda v: [gain[i] for i in v if i in gain]
    sizes = sorted({int(r["buses"]) for r in more.values()})
    def cell(v):
        if not v:
            return "no scenarios", ""
        g = [x for x in of(v) if x < math.inf]
        return signed(median(g)), f"{sum(x > 0 for x in of(v))} of {len(of(v))}"
    head = '<tr><th rowspan="2">Buses</th>' + "".join(f'<th colspan="2" class="g">{t} ahead</th>' for t in AHEAD_GO.values()) + "</tr>"
    lines = "".join(f"<tr><th>{b:,}</th>" + "".join(f'<td class="g">{x}</td><td>{y}</td>' for x, y in (cell(groups.get(f"{b}-{d}")) for d in AHEAD_GO)) + "</tr>" for b in sizes)
    grids = f'<div class="scroll"><table class="narrow"><thead>{head}<tr>{"<th class=g>Gain</th><th>Better in</th>" * 3}</tr></thead><tbody>{lines}</tbody></table></div>'
    cost, clocks = "", ""
    parts = [("Value to consumers", "value_to_consumers"), ("Energy and reserves", "energy_and_reserves"), ("Running", "running"), ("Starts and stops", "starts_and_stops"), ("Reserve shortfall", "reserve_shortfall"), ("Other penalties", "other_penalties")]
    for name, v in groups.items():
        buses, d = name.split("-")
        title = f'<h3>{int(buses):,} buses, {AHEAD_GO[d]} ahead ({d})</h3>'
        cost += title + plain(["Scenario", "Our value", "Best team", "Gain"] + [s for s, _ in parts],
                              [[i.rsplit("/", 1)[1], money(ours[i]["objective"]), money(best[i]) if i in best else "not in the final", signed(gain[i]) if i in gain else ""] + [money(more[i][k]) for _, k in parts] for i in v], size=14)
        clocks += title + (f'<p class="cap">{int(more[v[0]]["failures"]):,} possible failures. {more[v[0]]["cores"]} core{"s" * (more[v[0]]["cores"] != "1")} ({more[v[0]]["processor"]}), limit {int(ours[v[0]]["time_limit_s"]):,} s.</p>'
                           + plain(["Scenario", "Read", "First plan", "Nearly final", "Total", "Rounds"], [[i.rsplit("/", 1)[1], more[i]["read"], more[i]["first_plan"], more[i]["nearly_final"], ours[i]["time_s"], more[i]["rounds"]] for i in v]))
    label = "Value lost compared with our plans, median over {} scenarios"
    ahead = lambda t: label.format("the " + re.sub(r" (\w+?)s$", r"-\1", t))
    horizons = [("a", "All", teams("go3", "all", label.format("all")))] + [(v, t, teams("go3", d, ahead(t))) for v, (d, t) in zip("bcd", AHEAD_GO.items())]
    near = median(float(r["nearly_final"]) for r in more.values())
    close = [i for i, g in gain.items() if g <= 0]
    again = {r["instance"]: float(r["objective"]) for r in rows if r["solver"] == "first-run"}  # ran a second time with longer limits
    if again and {i for i in ours if i.startswith("go3/2000-")} != set(again):
        raise SystemExit("go3: the page says that all scenarios of the grid with 2,000 buses, and no others, ran twice")
    clock = lambda s: f"{s / 60:.1f} minutes" if s < 3600 else f"{s / 3600:.1f} hours"
    values |= dict(lead=lead("go3", "value lost", f"Value lost compared with our plans, median over {len(gain)} scenarios. {{}} came closest. All our runs stayed within the time limits of the competition."),
                   race=f'<div class="teams">{either("d", "Planning horizon", horizons)}</div>{hours()}',
                   grids=grids, results=either("r", "Table", [("a", "Values", cost), ("b", "Times", clocks)]), networks=len(sizes), largest=f"{sizes[-1]:,}", near=f"{near:.0f} seconds",
                   first=f'{median(float(r["first_plan"]) for r in more.values()):.0f} seconds', failures=f'{max(int(r["failures"]) for r in more.values()):,}', close=sum(i.startswith("go3/2000-") for i in close),
                   longest=clock(max(float(r["time_s"]) for r in ours.values())), again=len(again), again_worse=sum(z <= best[i] for i, z in again.items()),
                   invalid=sum(math.isinf(g) for g in gain.values()), penalty=f'{100 * median(float(r["penalty_share"]) for r in more.values()):.2f}%')
    return values


# ---------- pages ----------

def fill(template, values, where):
    def sub(m):
        if m[1] not in values:
            raise SystemExit(f"{where}: unknown placeholder {m[0]}")
        return str(values[m[1]])
    return re.sub(r"\{\{\s*([\w.\-]+)\s*\}\}", sub, template)


def template(name, **values):
    return fill((ROOT / "templates" / name).read_text(), values, name)


HOME_SECTIONS = [
    ("problems", "Solvers"), ("how", "How it works"), ("overfitting", "Overfitting"),
    ("compare", "How we compare"), ("lessons", "Lessons"),
    ("acknowledgments", "Acknowledgments"), ("cite", "How to cite"),
]


GITHUB = '<svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true"><path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>'


def github(label, folder=""):
    return f'<a class="github" href="{CODE}{folder}">{GITHUB}<span>{label}</span></a>'


def home_nav(prefix=""):
    return "".join(f'<a href="{prefix}#{anchor}">{label}</a>' for anchor, label in HOME_SECTIONS) + github("GitHub")


def references(p):
    """The sources of a page. The name at the start of a row is the one that the text uses."""
    known = json.loads((ROOT / "references.json").read_text())
    title = lambda r: f'<a href="{r["url"]}">{r["title"]}</a>' if "url" in r else r["title"]
    rows = "".join(f'<dt>{name}</dt>' + "".join(f'<dd>{r["authors"].removesuffix(".")}. {title(r)}. {r["where"]}.</dd>' for r in map(known.get, keys)) for name, keys in p["references"].items())
    return f'\n<section id="references">\n<h2>References</h2>\n<dl class="sources">{rows}</dl>\n<p>To cite this website, see <a href="index.html#cite">How to cite</a>.</p>\n</section>\n'


def article(p, comps, split, values, others):
    main = [c for c in comps if c.shown]
    values["split"] = SPLIT.get(split)
    if main:
        values |= dict(spread=spread(main), coverage=coverage(main))
    text = (ROOT / "articles" / f"{p['id']}.html").read_text()
    for c in comps:
        if f"{c.key}.pairs" in text:
            values[f"{c.key}.pairs"] = pairs(c, "Warm start", "From scratch")
    body = fill(text, values, p["id"]) + references(p)
    toc = "".join(f'<a href="#{i}">{t}</a>' for i, t in re.findall(r'<section id="([\w-]+)">\s*<h2>(.*?)</h2>', body))
    beside = " split" * any(f'class="{c}' in values["race"] for c in ("scene", "outage"))  # a drawing to the right of the text
    page = template("article.html", split=beside, home="index.html", nav=home_nav("index.html"), id=p["id"], color=p["color"], headline=p["headline"], deck=fill(p["deck"], values, "deck"), code=github("Code on GitHub", f"/tree/main/solvers/{p['code']}"), date=p["date"],
                    race=values["race"], caption=p["caption"], toc=toc, body=body, others=others)
    write(f"{p['id']}.html", p["headline"], fill(p["deck"], values, "deck"), page)


def has_page(p):
    return (ROOT / "articles" / f"{p['id']}.html").exists()


def link(p, text):
    return f'<a href="{p["id"]}.html">{text}</a>' if has_page(p) else text


def art(p):
    return (ROOT / "art" / f"{p['id']}.svg").read_text()


def main_of(p, comps):
    """The comparison whose speedup stands for the problem on the homepage: the one that `main` names, or the first."""
    return next(c for c in comps if c.key == p.get("main", c.key))


def rival_names(c):
    """The solver that the speedup is over. If it is over the fastest one on every instance: all solvers that were the fastest somewhere, most often first."""
    if c.rival != "the best other solver":
        return c.featured[0].get("short", c.rival)
    label, wins = {r["name"]: r["label"] for r in c.rivals}, Counter(x["solver"] for x in c.base.values())
    if len(wins) > 2:
        raise SystemExit(f"{c.key}: too many names for the tile: {wins}")
    return " and ".join(label[s] for s, _ in wins.most_common())


def tile(p, comps, values):
    c = main_of(p, comps) if comps else None
    note = fill(p["tile"], values, "tile") if "tile" in p else f"<em>{times(c.speedup)}</em> faster <i>than {rival_names(c)}</i>" if c else "In progress"
    label = f'<small>{p["label"]}</small>' if "label" in p else ""
    inner = f'{art(p)}<b>{p["title"]}{label}</b><span>{note}</span>'
    if has_page(p):
        return f'<a class="tile" href="{p["id"]}.html" style="--sign:{p["color"]}">{inner}</a>'
    return f'<div class="tile" style="--sign:{p["color"]}">{inner}</div>'


# ---------- homepage ----------

def average(c, split):
    """Our average time and that of the solver in the headline as two bars, then the speedups that are not in the headline."""
    also = c.also or [("faster than", r["label"], r["time"] / c.t_ours) for r in c.rivals if r not in c.featured[:1]]
    first = "" if c.rivals[:1] == c.featured[:1] else f"{c.rivals[0]['label']} was the fastest of the other solvers here. "
    return behind([("ours", "Our solver", c.t_ours / c.t_base, short(c.t_ours)), ("", "Best other" if c.rival == "the best other solver" else c.featured[0].get("short", c.rival), 1, short(c.t_base))],
                  [(times(x), words, name) for words, name, x in also], f"Geometric mean over {len(c.ours)} {SPLIT[split]}. {first}{c.note}")


def behind(two, also, note):
    """The third part of a row: two bars, more numbers, and how they were measured."""
    return (f'<div class="two">{"".join(f"""<div class="{kind}"><span>{escape(name)}</span><i style="--x:{x:.5f}"></i><output>{text}</output></div>""" for kind, name, x, text in two)}</div>'
            f'<ul class="also">{"".join(f"<li><b>{x}</b> <small>{words}</small> {escape(name)}</li>" for x, words, name in also)}</ul>'
            f'<p class="small">{note}</p>')


def band(p, comps, split, values):
    """One row of the homepage. They all have the same three parts: the problem, one number, and what is behind the number."""
    more = link(p, "How it works and all results")
    more = f'<p class="more">{more}</p>' if more.startswith("<a") else p.get("more", "") and f'<p class="more">{p["more"]}</p>'
    coming = lambda text: f'<span class="big wait">{text}</span>'  # the place of a number that does not exist yet
    if comps:
        c = main_of(p, comps)
        number = f'<span class="big">{times(c.speedup)}</span><p>{c.than}</p>'
        third = average(c, split)
    else:
        number = f'<span class="big">{p["highlight"]["big"]}</span><p>{p["highlight"]["text"]}</p>' if "highlight" in p else f'{coming("Results to come")}<p>{p["coming"]}</p>'
        third = f'{coming("Speedup to come")}<p>{p["pending"]}</p>' if "pending" in p else values.get("lead", "")
    text = " ".join(filter(None, [p["text"], p.get("why")]))
    return fill(f'<section class="band" id="{p["id"]}" style="--sign:{p["color"]}"><div class="in"><div><h2>{link(p, p["title"])}</h2><p>{text}</p></div>'
                f'<div>{number}</div><div>{third}</div>{more}</div></section>\n', values, p["id"])


def write(name, title, description, content, more=""):
    content = content.replace("ARPA-E", "ARPA-\u2060E")  # no line break after the hyphen
    page = name.removesuffix(".html")
    if not (SITE / "cards" / f"{page}.png").exists():
        raise SystemExit(f"{name}: static/cards/{page}.png is missing, run scripts/cards.py")
    (SITE / name).write_text(template("base.html", title=escape(title), description=escape(description), url=URL + name.replace("index.html", ""), card=f"{URL}cards/{page}.png", more=more, content=content))


def citation(title, authors, date):
    """What citation managers read; the same as the BibTeX entry on the homepage."""
    tags = [("title", title), *(("author", a) for a in authors), ("publication_date", date)]
    return "".join(f'<meta name="citation_{k}" content="{escape(v)}">\n' for k, v in tags)


def main():
    shutil.rmtree(SITE, ignore_errors=True)
    shutil.copytree(ROOT / "static", SITE)
    problems, bands, tiles = json.loads((ROOT / "problems.json").read_text()), "", {}
    for p in problems:
        comps, split, values = [], None, {}
        rows, split = load(p["id"])
        if rows:
            comps = [Comparison(rows, c, p["shift_s"]) for c in p.get("comparisons", [])]
            values = dict(acopf=lambda: acopf(comps, rows), portfolio=lambda: portfolio(comps), mpc=lambda: mpc(comps), cancer=lambda: cancer(comps), uc=lambda: uc(comps, rows), traffic=lambda: traffic(comps), go1=lambda: go1(rows), go2=lambda: go2(rows), go3=lambda: go3(rows))[p["id"]]()
            values |= {f"{c.key}.{k}": v for c in comps for k, v in c.values.items()}
        p["all"] = comps, split, values
    for p in problems:
        tiles[p["id"]] = tile(p, p["all"][0], p["all"][2])
        bands += band(p, *p["all"])
    pages = [p for p in problems if has_page(p)]
    for p in pages:
        others = "".join(tiles[q["id"]] for q in pages if q is not p)
        article(p, *p["all"], others)
    about = "Agentic Solver", "MIT Lu Lab explores how AI agents can help researchers use the structure of optimization problems to build faster solvers."
    metrics = {f"{p['id']}.{key}": value for p in pages for key, value in p["all"][2].items()}
    write("index.html", *about, template("index.html", nav=home_nav(), bands=bands, tiles="".join(tiles[p["id"]] for p in problems if "label" not in p),
                                          competition="".join(tiles[p["id"]] for p in problems if "label" in p).replace("<small>GO ", "<small>"), **metrics),
          citation("Agentic Solver: What If Every Problem Had Its Own Solver?", ["Lu, Haihao", "Peng, Zedong", "Yang, Jinwen"], "2026/12/28"))
    print("wrote", ", ".join(sorted(f.name for f in SITE.iterdir())))


main()
