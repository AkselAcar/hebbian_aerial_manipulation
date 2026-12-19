#!/usr/bin/env python3
"""Are the "drones too close" crashes caused by attachment points that ended up close together?
Plain python3 + numpy, from replays that already exist (no new flights).

    python3 analysis/spacing_check.py --runs runs_dec10.txt

For each controller, all flights with moved attachments (15, 20 and 25 cm together) are sorted into three groups by
the smallest distance between two attachment points in that flight (nominal: 0.44 m). Per group: number of flights,
how many ended with "drones too close" (drone_collision), how many crashed for another reason, and the smallest
distance between two drones reached during the flight (median over the flights).
Reading: if "drones too close" happens mostly in the group with close attachments, for every controller, the
geometry is the cause; if one controller crashes much more than another in the same group (same flights), the
controller is the cause.
"""
import argparse
import glob
import os

import numpy as np

import crash_reasons
from matrix_table import short_name

NOMINAL = np.array([[0.27, 0.22], [0.27, -0.22], [-0.27, 0.0]])
BINS = [(0.0, 0.25, "attachments < 0.25 m"), (0.25, 0.35, "0.25 - 0.35 m"), (0.35, 9.0, "> 0.35 m")]
MOVED = ["rim 15 cm", "rim 20 cm", "rim 25 cm"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    a = p.parse_args()
    with open(a.runs) as f:
        runs = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]
    w = max(len(short_name(r)) for r in runs) + 2
    print("per group: flights | ended by drones too close | other crashes | closest two drones got (median) [m]\n")
    print(" " * w + "".join(f"{b[2]:>30s}" for b in BINS))
    for run in runs:
        best = crash_reasons.best_replays(run)
        sp, dc, other, sep = [], [], [], []
        for c in MOVED:
            for e in best.get(c, []):
                z = np.load(e, allow_pickle=True)
                pts = NOMINAL[None] + z["attach_offsets"]                                   # (flights, 3, 2)
                d = np.linalg.norm(pts[:, :, None] - pts[:, None], axis=-1)
                sp.append(np.min(d[:, [0, 0, 1], [1, 2, 2]], axis=1))
                rn = [str(x) for x in z["reason_names"]]
                is_dc = z["reasons"][:, rn.index("drone_collision")]
                dc.append(is_dc)
                other.append(z["reasons"].any(axis=1) & ~is_dc)
                dr = z["drones"]                                                            # (T, flights, drones, 3)
                dd = np.linalg.norm(dr[:, :, :, None] - dr[:, :, None], axis=-1)[:, :, [0, 0, 1], [1, 2, 2]].min(-1)
                fc = np.minimum(z["first_crash"], dd.shape[0])
                sep.append(np.array([dd[:max(int(fc[k]), 1), k].min() for k in range(dd.shape[1])]))
        if not sp:
            print(f"{short_name(run):<{w}s}  no replays with moved attachments")
            continue
        sp, dc, other, sep = (np.concatenate(x) for x in (sp, dc, other, sep))
        cells = []
        for lo, hi, _ in BINS:
            m = (sp >= lo) & (sp < hi)
            cells.append(f"{m.sum():4d} | {dc[m].sum():3d} | {other[m].sum():3d} | {np.median(sep[m]):.2f}" if m.any() else "-")
        print(f"{short_name(run):<{w}s}" + "".join(f"{c:>30s}" for c in cells))


if __name__ == "__main__":
    main()