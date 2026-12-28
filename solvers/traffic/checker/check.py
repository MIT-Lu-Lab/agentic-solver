#!/usr/bin/env python3
"""Independent checker for static user-equilibrium traffic assignment.

Reads the original TNTP files and a flow file. Shares no code with src/ (own parser, own cost
function, own shortest paths via SciPy). See README.md for the flow file format and the formulas.

Usage: check.py NET TRIPS FLOWS [--toll F] [--dist F] [--rg TOL] [--ref-obj V] [--obj-tol V] [--json]
FLOWS may be a FIFO. Exit code 0 = pass, 1 = rejected, 2 = unreadable input.
"""
import argparse
import json
import re
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

MAGIC = b"TAPFLOW1"
FEAS_TOL = 1e-9      # sum of absolute node imbalances / total demand
NEG_TOL = 1e-12      # total negative flow / total demand
CHUNK = 64


class Bad(Exception):
    """The flow file is malformed or describes an impossible assignment."""


# ---------------------------------------------------------------- input files

def read_net(path):
    text = open(path, encoding="latin-1").read()
    head, body = text.split("<END OF METADATA>", 1)
    meta = {k.strip().upper(): v for k, v in re.findall(r"<([^>]+)>\s*([^\s<~]*)", head)}
    rows = []
    for line in body.splitlines():
        line = line.split("~", 1)[0].replace(";", " ").strip()
        if line:
            rows.append([float(t) for t in line.split()[:9]])
    a = np.array(rows)
    net = {
        "zones": int(meta["NUMBER OF ZONES"]), "nodes": int(meta["NUMBER OF NODES"]),
        "ftn": int(meta["FIRST THRU NODE"]), "links": len(a),
        "tail": a[:, 0].astype(np.int64) - 1, "head": a[:, 1].astype(np.int64) - 1,
        "cap": a[:, 2], "length": a[:, 3], "fft": a[:, 4], "b": a[:, 5], "power": a[:, 6],
        "toll": a[:, 8],
    }
    if net["links"] != int(meta["NUMBER OF LINKS"]):
        raise Bad(f"net file has {net['links']} links, header says {meta['NUMBER OF LINKS']}")
    return net


def read_trips(path, zones):
    text = open(path, encoding="latin-1").read().split("<END OF METADATA>", 1)[1]
    text = re.sub(r"~[^\n]*", "", text)
    demand = np.zeros((zones, zones))
    parts = re.split(r"[Oo]rigin", text)[1:]
    for part in parts:
        tok = part.replace(":", " ").replace(";", " ").split()
        o = int(tok[0]) - 1
        v = np.array(tok[1:], dtype=float).reshape(-1, 2)
        np.add.at(demand[o], v[:, 0].astype(np.int64) - 1, v[:, 1])
    np.fill_diagonal(demand, 0.0)       # intrazonal demand never enters the network
    return demand


# ---------------------------------------------------------------- cost functions

def link_cost(net, v, toll, dist):
    fixed = toll * net["toll"] + dist * net["length"]
    flat = (net["b"] == 0) | (net["fft"] == 0)
    x = np.divide(v, net["cap"], out=np.zeros_like(v), where=~flat)
    return np.where(flat, net["fft"], net["fft"] * (1 + net["b"] * np.power(x, net["power"]))) + fixed


def beckmann(net, v, toll, dist):
    fixed = toll * net["toll"] + dist * net["length"]
    flat = (net["b"] == 0) | (net["fft"] == 0)
    x = np.divide(v, net["cap"], out=np.zeros_like(v), where=~flat)
    p = net["power"]
    var = np.where(flat, net["fft"] * v,
                   net["fft"] * v * (1 + net["b"] * np.power(x, p) / (p + 1)))
    return float(np.sum(var + fixed * v))


# ---------------------------------------------------------------- flow files

def take(f, dtype, n):
    dtype = np.dtype(dtype)
    want = dtype.itemsize * n
    buf = f.read(want)
    if len(buf) != want:
        raise Bad("flow file is truncated")
    return np.frombuffer(buf, dtype=dtype)


def path_record(net, demand, o, f):
    """One origin in path format. Returns dense link flow; checks path topology and OD totals."""
    npaths, total = (int(t) for t in take(f, "<i4", 2))
    if npaths < 0 or total < 0:
        raise Bad("negative count")
    dest, length = take(f, "<i4", npaths).astype(np.int64) - 1, take(f, "<i4", npaths)
    flow, links = take(f, "<f8", npaths), take(f, "<i4", total).astype(np.int64)
    if (length <= 0).any() or length.sum() != total:
        raise Bad("inconsistent path lengths")
    if links.size and (links.min() < 0 or links.max() >= net["links"]):
        raise Bad("link index out of range")
    if dest.size and (dest.min() < 0 or dest.max() >= net["zones"]):
        raise Bad("destination out of range")
    if not np.isfinite(flow).all():
        raise Bad("non-finite flow")
    end = np.cumsum(length)
    start = end - length
    if (net["tail"][links[start]] != o).any() or (net["head"][links[end - 1]] != dest).any():
        raise Bad("path does not connect its OD pair")
    inner = np.ones(total, bool)
    inner[end - 1] = False
    i = np.flatnonzero(inner)
    if (net["head"][links[i]] != net["tail"][links[i + 1]]).any():
        raise Bad("path is not contiguous")
    od = np.bincount(dest, weights=flow, minlength=net["zones"])
    neg = -flow[flow < 0].sum()
    return (np.bincount(links, weights=np.repeat(flow, length), minlength=net["links"]),
            float(np.abs(od - demand[o]).sum()), float(neg))


def read_flows(path, net, demand):
    """Returns (kind, link flows, {origin: (links, flows)}, OD-total error, negative path mass)."""
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise Bad("wrong magic")
        kind, nlinks = int(take(f, "<i4", 1)[0]), int(take(f, "<i4", 1)[0])
        if nlinks != net["links"]:
            raise Bad(f"flow file has {nlinks} links, network has {net['links']}")
        if kind == 0:
            v = take(f, "<f8", nlinks).copy()
            if f.read(1):
                raise Bad("trailing bytes")
            if not np.isfinite(v).all():
                raise Bad("non-finite flow")
            return "link", v, None, None, 0.0
        if kind not in (1, 2):
            raise Bad(f"unknown kind {kind}")
        origins, od_err, neg = {}, 0.0, 0.0
        while True:
            buf = f.read(4)
            if not buf:
                break
            if len(buf) != 4:
                raise Bad("flow file is truncated")
            o = int(np.frombuffer(buf, "<i4")[0]) - 1
            if not 0 <= o < net["zones"] or o in origins:
                raise Bad(f"bad or repeated origin {o + 1}")
            if kind == 1:
                n = int(take(f, "<i4", 1)[0])
                if n < 0:
                    raise Bad("negative count")
                links, flow = take(f, "<i4", n).astype(np.int64), take(f, "<f8", n)
                if n and (links.min() < 0 or links.max() >= net["links"]):
                    raise Bad("link index out of range")
                if np.unique(links).size != n:
                    raise Bad("repeated link in one origin")
                if not np.isfinite(flow).all():
                    raise Bad("non-finite flow")
            else:
                dense, e, m = path_record(net, demand, o, f)
                od_err += e
                neg += m
                links = np.flatnonzero(dense)
                flow = dense[links]
            origins[o] = (links, flow)
        v = np.zeros(net["links"])
        for links, flow in origins.values():
            v[links] += flow
        return ("origin" if kind == 1 else "path"), v, origins, od_err, neg


# ---------------------------------------------------------------- verification

def graph(net, cost):
    """Centroids below FIRST THRU NODE are split: node N+z keeps the outgoing links of zone z,
    node z keeps the incoming ones. Paths can then start or end at z but never pass through it."""
    n = net["nodes"]
    tail = np.where(net["tail"] < net["ftn"] - 1, net["tail"] + n, net["tail"])
    order = np.lexsort((cost, net["head"], tail))           # parallel links: keep the cheapest
    t, h = tail[order], net["head"][order]
    keep = np.ones(len(t), bool)
    keep[1:] = (t[1:] != t[:-1]) | (h[1:] != h[:-1])
    m = 2 * n
    row = np.zeros(m + 1, np.int64)
    np.add.at(row, t[keep] + 1, 1)
    return sp.csr_matrix((cost[order][keep], h[keep], np.cumsum(row)), shape=(m, m))


def verify(net, demand, flow_file, toll, dist, rg_tol, ref_obj=None, obj_tol=None):
    kind, v, origins, od_err, neg = read_flows(flow_file, net, demand)
    n, zones, total = net["nodes"], net["zones"], demand.sum()
    cost = link_cost(net, np.maximum(v, 0.0), toll, dist)
    if (cost < 0).any() or not np.isfinite(cost).all():
        raise Bad("negative or non-finite link cost")
    g = graph(net, cost)
    tstt = float(np.dot(cost, v))
    centroid_tail = net["tail"] < net["ftn"] - 1
    centroid_head = net["head"] < net["ftn"] - 1

    active = [o for o in range(zones) if demand[o].any() or (origins and o in origins)]
    sptt = rc = imbalance = imbalance_cost = max_imb = through = 0.0
    unreachable = 0
    for k in range(0, len(active), CHUNK):
        block = np.array(active[k:k + CHUNK])
        start = np.where(block < net["ftn"] - 1, block + n, block)
        d = dijkstra(g, indices=start)
        for o, row in zip(block, d):
            row = row[:n].copy()
            row[o] = 0.0
            dem = demand[o]
            used = np.flatnonzero(dem)
            if not np.isfinite(row[used]).all():
                unreachable += 1
                continue
            sptt += float(np.dot(dem[used], row[used]))
            if origins is None:
                continue
            links, x = origins.get(o, (np.zeros(0, np.int64), np.zeros(0)))
            neg += float(-x[x < 0].sum())
            t, h = net["tail"][links], net["head"][links]
            res = np.zeros(n)
            np.add.at(res, h, x)
            np.subtract.at(res, t, x)
            res[:zones] -= dem
            res[o] += dem.sum()
            finite = np.isfinite(row)
            if (np.abs(res[~finite]) > 0).any():
                raise Bad(f"flow at a node unreachable from origin {o + 1}")
            a = np.abs(res)
            imbalance += float(a.sum())
            max_imb = max(max_imb, float(a.max()))
            imbalance_cost += float(np.dot(a[finite], row[finite]))
            # transit through a centroid: leaving a foreign centroid, or re-entering the origin
            bad = (centroid_tail[links] & (t != o)) | (centroid_head[links] & (h == o))
            through += float(np.abs(x[bad]).sum())
            rc += float(np.dot(x, row[t] + cost[links] - row[h]))

    fail = []
    if kind == "link":          # only aggregate conservation can be verified
        res = np.bincount(net["head"], weights=v, minlength=n) - np.bincount(net["tail"], weights=v, minlength=n)
        res[:zones] -= demand.sum(axis=0) - demand.sum(axis=1)
        imbalance, max_imb = float(np.abs(res).sum()), float(np.abs(res).max())
        neg = float(-v[v < 0].sum())
    rg = (tstt - sptt) / tstt if tstt > 0 else 0.0
    out = {
        "kind": kind, "tstt": tstt, "sptt": sptt, "rg": rg,
        "rg_reduced_cost": None if kind == "link" else (rc / tstt if tstt > 0 else 0.0),
        "aec": (tstt - sptt) / total if total > 0 else 0.0,
        "objective": beckmann(net, np.maximum(v, 0.0), toll, dist),
        "primal_res": imbalance / total if total > 0 else 0.0, "max_imbalance": max_imb,
        "negative_mass": neg / total if total > 0 else 0.0, "od_conservation_verified": kind != "link",
    }
    if unreachable:
        fail.append(f"{unreachable} origins have demand to unreachable zones")
    if out["primal_res"] > FEAS_TOL:
        fail.append(f"conservation violated: {out['primal_res']:.3e} > {FEAS_TOL:.0e}")
    if out["negative_mass"] > NEG_TOL:
        fail.append(f"negative flow: {out['negative_mass']:.3e}")
    if kind != "link":
        out["imbalance_cost"] = imbalance_cost / tstt if tstt > 0 else 0.0
        out["centroid_transit"] = through / total if total > 0 else 0.0
        if out["centroid_transit"] > 0:
            fail.append(f"flow passes through centroids: {out['centroid_transit']:.3e}")
        if rg_tol is not None and out["imbalance_cost"] > 0.1 * rg_tol:
            fail.append(f"imbalance too large to certify RG: {out['imbalance_cost']:.3e}")
        if abs(rg - out["rg_reduced_cost"]) > 1e-12 + out["imbalance_cost"] + 1e-6 * abs(rg):
            fail.append("RG and its reduced-cost form disagree")
    if kind == "path":
        out["od_error"] = od_err / total if total > 0 else 0.0
        if out["od_error"] > FEAS_TOL:
            fail.append(f"path flows do not add up to demand: {out['od_error']:.3e}")
    if rg < -1e-12:
        fail.append(f"negative RG {rg:.3e}: flows cannot carry the demand")
    if rg_tol is not None and not rg <= rg_tol:
        fail.append(f"RG {rg:.3e} > {rg_tol:.0e}")
    if ref_obj is not None:
        out["obj_rel_diff"] = (out["objective"] - ref_obj) / abs(ref_obj)
        if obj_tol is not None and abs(out["obj_rel_diff"]) > obj_tol:
            fail.append(f"objective differs from reference by {out['obj_rel_diff']:.3e}")
    out["pass"], out["reasons"] = not fail, fail
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("net")
    p.add_argument("trips")
    p.add_argument("flows")
    p.add_argument("--toll", type=float, default=0.0)
    p.add_argument("--dist", type=float, default=0.0)
    p.add_argument("--rg", type=float)
    p.add_argument("--ref-obj", type=float)
    p.add_argument("--obj-tol", type=float)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    try:
        net = read_net(a.net)
        demand = read_trips(a.trips, net["zones"])
    except (OSError, ValueError, KeyError, IndexError, Bad) as e:
        print(f"ERROR cannot read instance: {e}", file=sys.stderr)
        return 2
    try:
        out = verify(net, demand, a.flows, a.toll, a.dist, a.rg, a.ref_obj, a.obj_tol)
    except Bad as e:
        out = {"pass": False, "reasons": [str(e)]}
    if a.json:
        print(json.dumps(out))
    else:
        for k, v in out.items():
            print(f"{k:24} {v}")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
