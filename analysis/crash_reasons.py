#!/usr/bin/env python3
"""Why do the flights crash? Plain python3 + numpy + matplotlib, from replays that already exist (no new flights).

    python3 analysis/crash_reasons.py --runs runs_dec10.txt [--out crash_dec14]

A "crash" = the environment ends the flight before 20 s because one of its 8 termination conditions is true
(checked at every step, for the whole swarm; several can be true at the same step):
    falcon_fly_low     a drone is lower than 0.10 m
    payload_fly_low    the payload is lower than 0.10 m
    illegal_contact    a contact force above 0.1 N on any body (drone, cable, payload): something touches something
    angle_limit_drone  a cable tilted more than 90 deg relative to its drone
    angle_limit_load   a cable tilted more than 135 deg relative to the payload
    cable_collision    two cables closer than 0.20 m (10 points checked along each cable)
    drone_collision    two drones closer than 0.60 m (centre to centre)
    body_pos_outside   a drone more than 5 m from the centre of its area, on any axis
Not a crash: being far from the goal, or reaching the 20 s time limit.

For each controller and condition (nominal, attachments moved 15 / 20 / 25 cm; the replay with the most flights):
the number of crashed flights, the conditions that were true at the crash, and when the crashes happen.
-> <out>.png (crashes per reason, one panel per condition) and <out>.csv
"""
import argparse
import csv
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import matrix_table
from matrix_table import condition_of, short_name

CONDS = ["nominal", "rim 15 cm", "rim 20 cm", "rim 25 cm"]
COLORS = {"falcon_fly_low": "#1098ad", "payload_fly_low": "#2a6fdb", "illegal_contact": "#c92a2a",
          "angle_limit_drone": "#f08c00", "angle_limit_load": "#e8590c", "cable_collision": "#ae3ec9",
          "drone_collision": "#2f9e44", "body_pos_outside": "#5c5f66"}


def best_replays(run):
    best, key = {}, {}
    for d in sorted(glob.glob(os.path.join(run, "replay_*"))):
        c = condition_of(d)
        eps = [e for e in glob.glob(os.path.join(d, "ep*.npz")) if os.path.basename(e)[2:-4].isdigit()]
        if c not in CONDS or not eps:
            continue
        st = re.search(r"(\d{8}_\d{6})$", os.path.basename(d))
        k = (sum(np.load(e)["reasons"].shape[0] for e in eps), st.group(1) if st else "")
        if k >= key.get(c, (0, "")):
            best[c], key[c] = sorted(eps), k
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", default="crash_dec14")
    p.add_argument("--only", default=None, help="use only the replays whose folder name contains this, e.g. _dc0.3")
    a = p.parse_args()
    matrix_table.ONLY = a.only
    with open(a.runs) as f:
        runs = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]
    names = [short_name(r) for r in runs]
    reasons_all = list(COLORS)
    counts = np.full((len(runs), len(CONDS), len(reasons_all)), np.nan)
    rows = []
    w = max(len(n) for n in names) + 2
    for j, c in enumerate(CONDS):
        print(f"\n{c}: flights crashed, then how many of the crashes had each condition true (a crash can have several)")
        print(" " * w + f"{'crashed':>10s}{'in first 2 s':>14s}{'median time':>13s}  reasons")
        for i, run in enumerate(runs):
            eps = best_replays(run).get(c)
            if not eps:
                print(f"{names[i]:<{w}s}{'-':>10s}")
                continue
            R, t_crash, n = [], [], 0
            for e in eps:
                z = np.load(e, allow_pickle=True)
                rn = [str(x) for x in z["reason_names"]]
                crashed = z["reasons"].any(axis=1)
                R.append(z["reasons"][crashed][:, [rn.index(r) for r in reasons_all]])
                t_crash.append(z["first_crash"][crashed] * float(z["step_dt"]))
                n += len(crashed)
            R, t_crash = np.concatenate(R), np.concatenate(t_crash)
            counts[i, j] = R.sum(axis=0)
            txt = ", ".join(f"{r} {int(k)}" for r, k in sorted(zip(reasons_all, R.sum(0)), key=lambda x: -x[1]) if k)
            early = int((t_crash < 2.0).sum())
            med = f"{np.median(t_crash):.1f} s" if len(t_crash) else "-"
            print(f"{names[i]:<{w}s}{f'{len(R)} / {n}':>10s}{early:>14d}{med:>13s}  {txt or 'none'}")
            rows.append([names[i], c, n, len(R), early, med] + [int(k) for k in R.sum(0)])
    with open(a.out + ".csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["run", "condition", "flights", "crashed", "crashed in first 2 s", "median crash time"] + reasons_all)
        wr.writerows(rows)

    fig, axs = plt.subplots(1, len(CONDS), figsize=(5.2 * len(CONDS), 0.5 * len(runs) + 2.4), sharey=True)
    for j, (ax, c) in enumerate(zip(axs, CONDS)):
        left = np.zeros(len(runs))
        for k, r in enumerate(reasons_all):
            v = np.nan_to_num(counts[:, j, k])
            ax.barh(range(len(runs)), v, left=left, color=COLORS[r], label=r if j == 0 else None)
            left += v
        ax.set_yticks(range(len(runs)), names, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(c, loc="left", fontsize=11)
        ax.set_xlabel("conditions true at the crash (64 flights)")
        ax.grid(axis="x", alpha=0.3)
    fig.legend(loc="lower center", ncol=8, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, -0.12, "A crash can have several conditions true at once, so a bar can be longer than the number of "
             "crashed flights.", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=150, bbox_inches="tight")
    print(f"\nsaved {a.out}.png and {a.out}.csv")


if __name__ == "__main__":
    main()