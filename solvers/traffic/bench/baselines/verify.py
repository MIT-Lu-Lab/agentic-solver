#!/usr/bin/env python3
"""verify.py [--rm]: reads the JSON lines of run.sh on stdin, runs the checker on every dump against
the ORIGINAL files and factors, and prints the lines with the verdict added. --rm deletes checked dumps."""
import csv
import json
import os
import subprocess
import sys

from run import DATA, ROOT


def main():
    with open(os.path.join(ROOT, "data", "instances.tsv")) as f:
        inst = {r["name"]: r for r in csv.DictReader(f, delimiter="\t")}
    ok, dumps = True, set()
    for line in sys.stdin:
        r = json.loads(line)
        if r.get("flows"):
            i = inst[r["instance"]]
            p = subprocess.run([sys.executable, os.path.join(ROOT, "checker", "check.py"),
                                os.path.join(DATA, i["net"]), os.path.join(DATA, i["trips"]), r["flows"],
                                "--toll", i["toll"], "--dist", i["dist"], "--rg", str(r["target"]),
                                "--ref-obj", i["ref_obj"], "--json"], capture_output=True, text=True)
            c = json.loads(p.stdout) if p.stdout else {"pass": False, "reasons": [p.stderr[-300:]]}
            r["check"] = {k: c.get(k) for k in ("pass", "rg", "objective", "obj_rel_diff", "primal_res",
                                                "negative_mass", "centroid_transit", "reasons")}
            ok &= bool(c["pass"])
            dumps.add(r["flows"])  # one dump can serve several targets
        print(json.dumps(r), flush=True)
    if "--rm" in sys.argv:
        for d in dumps:
            os.remove(d)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
