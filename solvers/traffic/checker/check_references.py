#!/usr/bin/env python3
"""Evaluate the published best-known link flows with check.py. Used only to validate instance data and
reference objectives; the solver never sees these flows. Usage: check_references.py DATA_DIR [NAME...]"""
import csv, re, struct, sys, os, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check as C
root = Path(sys.argv[1]); here = Path(__file__).resolve().parent.parent
for r in csv.DictReader(open(here / "data/instances.tsv"), delimiter="\t"):
    if r["split"] != "dev" or (sys.argv[2:] and r["name"] not in sys.argv[2:]):
        continue
    net = C.read_net(root / r["net"]); dem = C.read_trips(root / r["trips"], net["zones"])
    key = {}
    for i, k in enumerate(zip(net["tail"] + 1, net["head"] + 1)):
        key.setdefault(k, []).append(i)
    v = np.zeros(net["links"]); cost = np.zeros(net["links"])
    for line in open(root / r["flow"], encoding="latin-1"):
        t = re.sub(r"[;:]", " ", line).split()
        if len(t) >= 4 and re.fullmatch(r"\d+", t[0]) and re.fullmatch(r"\d+", t[1]):
            i = key[int(t[0]), int(t[1])].pop(0); v[i], cost[i] = float(t[2]), float(t[3])
    left = sum(map(len, key.values()))
    fd, name = tempfile.mkstemp(dir=os.environ.get("TMPDIR")); os.close(fd)
    Path(name).write_bytes(C.MAGIC + struct.pack("<ii", 0, net["links"]) + v.astype("<f8").tobytes())
    ref = float(r["ref_obj"]) if r["ref_obj"] else None
    o = C.verify(net, dem, name, float(r["toll"]), float(r["dist"]), None, ref); os.unlink(name)
    c = C.link_cost(net, v, float(r["toll"]), float(r["dist"]))
    print(f"{r['name']:16} missing={left} trips={dem.sum():.2f} RG={o['rg']:.2e} AEC={o['aec']:.2e} obj={o['objective']:.10f} "
          f"ref={ref} rel={o.get('obj_rel_diff', float('nan')):.2e} max|cost-published|={np.abs(c - cost).max():.2e} "
          f"imbalance={o['primal_res']:.1e}")
