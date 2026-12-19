#!/usr/bin/env python3
"""Drone-failure test (Jack's setup): one drone's thrust goes to 0 at t = fail_at, early terminations are off, so
every flight lasts 20 s. Plain python3 + numpy + matplotlib, reads the ep*.npz of the replays.

    python3 analysis/fail_summary.py --runs runs_fail.txt [--out fail_dec11]

For each run in the list it takes the newest replay per (failed drone, plasticity frozen or not) and reports:
  load dropped      % of flights where the payload goes below 0.15 m after the failure (it hits the ground)
  other drone down  % of flights where one of the two remaining drones goes below 0.1 m after the failure
  pos / att before  median payload error over 3-5 s (before the failure)                     [m] / [deg]
  pos / att after   median payload error over the last 5 s (15-20 s), flights where the load was not dropped
-> <out>.png: payload position and attitude error over time (median and 25-75 % band), one row per failed drone
   <out>.csv: the table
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

COLORS = ["#2a6fdb", "#e8590c", "#2f9e44", "#ae3ec9", "#c92a2a", "#1098ad", "#5c5f66", "#f08c00", "#862e9c"]


def short_name(run):
    b = os.path.basename(run.rstrip("/"))
    b = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", b)
    b = re.sub(r"^\d+_", "", b)
    return b.replace("_omninxt", "").replace("_resumed", "")


def load_replay(d):
    eps = sorted(glob.glob(os.path.join(d, "ep*.npz")))
    if not eps:
        return None
    zs = [np.load(e, allow_pickle=True) for e in eps]
    load = np.concatenate([z["load"] for z in zs], axis=1)            # (T, flights, 3)
    goal = np.concatenate([z["goal"] for z in zs], axis=1)
    att = np.degrees(np.concatenate([z["att_err"] for z in zs], axis=1))
    drones = np.concatenate([z["drones"] for z in zs], axis=1)        # (T, flights, n_drones, 3)
    dt = float(zs[0]["step_dt"])
    k = int(zs[0]["fail_drone"]) if "fail_drone" in zs[0] else -1
    t_f = float(zs[0]["fail_at"]) if "fail_at" in zs[0] else np.nan
    return dict(pos=np.linalg.norm(goal - load, axis=-1), att=att, z=load[..., 2], drones_z=drones[..., 2],
                dt=dt, k=k, t_f=t_f)


def metrics(r):
    T = r["pos"].shape[0]
    t = np.arange(T) * r["dt"]
    after = t >= r["t_f"]
    dropped = (r["z"][after] < 0.15).any(axis=0)                              # (flights,)
    others = [i for i in range(r["drones_z"].shape[2]) if i != r["k"]]
    other_down = (r["drones_z"][after][:, :, others] < 0.1).any(axis=(0, 2))
    pre = (t >= 3.0) & (t < r["t_f"])
    end = t >= t[-1] - 5.0
    keep = ~dropped
    med = lambda a, w, m: float(np.median(a[w][:, m].mean(axis=0))) if m.any() else np.nan
    return dict(n=r["pos"].shape[1], dropped=100 * dropped.mean(), other_down=100 * other_down.mean(),
                pos_pre=med(r["pos"], pre, np.ones_like(keep)), att_pre=med(r["att"], pre, np.ones_like(keep)),
                pos_end=med(r["pos"], end, keep), att_end=med(r["att"], end, keep))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", default="fail_dec11")
    a = p.parse_args()
    with open(a.runs) as f:
        runs = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]

    cases = {}                                      # (failed drone) -> list of (label, replay result)
    rows = []
    for run in runs:
        newest = {}
        for d in sorted(glob.glob(os.path.join(run, "replay_*_fail*"))):
            m = re.search(r"_fail(\d+)at([\d.]+)s", d)
            if not m or not glob.glob(os.path.join(d, "ep*.npz")) or "_freeze" in d:
                continue
            frozen = "_frozen" in d        # "_freeze" = old replays (weights decayed back): ignored
            newest[(int(m.group(1)), frozen)] = d
        for (k, frozen), d in sorted(newest.items()):
            r = load_replay(d)
            label = short_name(run) + (" (plasticity frozen before failure)" if frozen else "")
            cases.setdefault(k, []).append((label, r))
            m = metrics(r)
            rows.append([label, k, m["n"], f"{m['dropped']:.0f}", f"{m['other_down']:.0f}", f"{m['pos_pre']:.2f}",
                         f"{m['att_pre']:.0f}", f"{m['pos_end']:.2f}", f"{m['att_end']:.0f}", d])
    if not rows:
        raise SystemExit("no *_fail* replays found for these runs")

    hdr = ["controller", "failed drone", "flights", "load dropped %", "other drone down %",
           "pos before [m]", "att before [deg]", "pos last 5 s [m]", "att last 5 s [deg]"]
    w = max(len(r[0]) for r in rows) + 2
    print(f"{hdr[0]:<{w}s}" + "".join(f"{h:>20s}" for h in hdr[1:]))
    for r in rows:
        print(f"{r[0]:<{w}s}" + "".join(f"{str(v):>20s}" for v in r[1:9]))
    with open(a.out + ".csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(hdr + ["replay"])
        wr.writerows(rows)

    ks = sorted(cases)
    fig, axs = plt.subplots(len(ks), 2, figsize=(14, 4.2 * len(ks)), squeeze=False)
    for row, k in enumerate(ks):
        for col, (key, ylab) in enumerate((("pos", "payload position error [m]"), ("att", "payload attitude error [deg]"))):
            ax = axs[row, col]
            for c, (label, r) in enumerate(cases[k]):
                t = np.arange(r[key].shape[0]) * r["dt"]
                q25, q50, q75 = np.percentile(r[key], [25, 50, 75], axis=1)
                ax.plot(t, q50, color=COLORS[c % len(COLORS)], lw=1.8, label=label,
                        ls="--" if "frozen" in label else "-")
                ax.fill_between(t, q25, q75, color=COLORS[c % len(COLORS)], alpha=0.12, lw=0)
            ax.axvline(cases[k][0][1]["t_f"], color="#333", lw=1, ls=":")
            ax.set_xlabel("time [s]")
            ax.set_ylabel(ylab)
            ax.set_title(f"drone {k + 1} fails at t = {cases[k][0][1]['t_f']:g} s", loc="left", fontsize=11)
            ax.grid(alpha=0.3)
            if key == "pos":
                ax.set_ylim(0, 1.5)
            if row == 0 and col == 0:
                ax.legend(fontsize=8, frameon=False)
    fig.text(0.01, 0.003, "median over the flights, band = 25-75 %; same flights for every controller (seed 0); "
             "early terminations off, so crashed payloads stay in the statistics", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=150, bbox_inches="tight")
    print(f"\nsaved {a.out}.png and {a.out}.csv")


if __name__ == "__main__":
    main()