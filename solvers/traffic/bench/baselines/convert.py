#!/usr/bin/env python3
"""Write one TNTP instance in the form every baseline reads:

length := toll_factor*toll + distance_factor*length, toll := 0 (use distance factor 1), intrazonal
demand removed, zero OD entries dropped. Link order, capacities, fft, B and power are unchanged.

convert.py NET TRIPS TOLL_FACTOR DIST_FACTOR OUT_NET OUT_TRIPS
"""
import re
import sys


def main():
    net, trips, ft, fd, out_net, out_trips = sys.argv[1:7]
    ft, fd = float(ft), float(fd)
    head, body = open(net, encoding="latin-1").read().split("<END OF METADATA>", 1)
    meta = {k.strip().upper(): v for k, v in re.findall(r"<([^>]+)>\s*([^\s<~]*)", head)}
    zones = int(meta["NUMBER OF ZONES"])
    rows = [l.split("~", 1)[0].replace(";", " ").split() for l in body.splitlines()]
    rows = [r for r in rows if r]
    assert len(rows) == int(meta["NUMBER OF LINKS"])
    with open(out_net, "w") as f:
        f.write(f"<NUMBER OF ZONES> {zones}\n<NUMBER OF NODES> {meta['NUMBER OF NODES']}\n"
                f"<FIRST THRU NODE> {meta['FIRST THRU NODE']}\n<NUMBER OF LINKS> {len(rows)}\n"
                "<DISTANCE FACTOR> 1\n<TOLL FACTOR> 0\n<END OF METADATA>\n\n\n"
                "~\tinit\tterm\tcapacity\tlength\tfft\tb\tpower\tspeed\ttoll\ttype\t;\n")
        for r in rows:
            fixed = ft * float(r[8]) + fd * float(r[3])
            f.write("\t".join([""] + [r[0], r[1], repr(float(r[2])), repr(fixed), repr(float(r[4])),
                                      repr(float(r[5])), repr(float(r[6])), "0", "0", "1", ";"]) + "\n")
    text = open(trips, encoding="latin-1").read().split("<END OF METADATA>", 1)[1]
    text = re.sub(r"~[^\n]*", "", text)
    demand = {}
    for part in re.split(r"[Oo]rigin", text)[1:]:
        tok = part.replace(":", " ").replace(";", " ").split()
        o = int(tok[0])
        for d, v in zip(tok[1::2], tok[2::2]):
            if int(d) != o and float(v) != 0:
                demand.setdefault(o, []).append((int(d), v))
    total = sum(float(v) for l in demand.values() for _, v in l)
    with open(out_trips, "w") as f:
        f.write(f"<NUMBER OF ZONES> {zones}\n<TOTAL OD FLOW> {total!r}\n<END OF METADATA>\n\n\n")
        for o in range(1, zones + 1):
            f.write(f"Origin {o}\n")
            l = demand.get(o, [])
            for k in range(0, len(l), 5):
                f.write(" ".join(f"{d} : {v};" for d, v in l[k:k + 5]) + "\n")
            f.write("\n")


if __name__ == "__main__":
    main()
