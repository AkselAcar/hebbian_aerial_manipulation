#!/usr/bin/env python3
"""Robustness matrix (plain python3 + matplotlib): one row per controller, one column per test condition.

    python3 analysis/matrix_table.py --runs runs_dec7.txt            # after jobs/eval/robustness_matrix.sh
-> matrix_dec7.png (eval score and success heat maps) + a table in the terminal + matrix_dec7.csv
-> matrix_dec7_robust.png: the questions behind the score, separately: survival, score without the first 5 s,
   holding precision in the last 5 s (position / attitude), % settled and time to settle.

For each run it takes the newest replay of each condition (replay folder names written by replay_hebbian.py:
_slide<r> = random rim attachments, _m<kg> = payload mass). Cells marked * are conditions the controller was
trained on (in distribution); the others are out of distribution.
Scores: diagnose_replay.eval_metrics (same 64 flights for everyone; score 0-100, success = never crashed and
ends within 0.3 m / 0.4 rad).
"""
import argparse
import csv
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnose_replay import eval_metrics, load

CONDS = [("nominal", 0.0, 1.4), ("light 1.0 kg", 0.0, 1.0), ("heavy 1.8 kg", 0.0, 1.8),
         ("rim 15 cm", 0.15, 1.4), ("rim 20 cm", 0.2, 1.4), ("rim 25 cm", 0.25, 1.4), ("rim 15 + 1.8 kg", 0.15, 1.8)]
JUMPS = [("jump to 2.2 kg", 2.2), ("jump to 0.7 kg", 0.7)]   # mid-flight change at 10 s (jobs/eval/mass_jump.sh)
SKIP = ("goalatstart", "_fail", "heblr", "freeze", "_frozen", "_noid", "signal_", "zero_action", "_gen", "best_")


def robust_metrics(fl, t_late=5.0, t_end=5.0):
    """Robustness split into separate questions (the score mixes them):
    survival:  % of flights that never crashed
    late:      score from t = t_late s to the end only (the approach phase is left out, so a slower controller
               is not penalised for it); crashes still count as 0 from the crash on
    end_pos / end_att: median over the surviving flights of the mean error over the last t_end s (how precisely
               it holds the goal once settled) [m] / [deg]
    settled:   % of surviving flights that are inside 0.3 m / 0.4 rad from some time on until the end, and
    t_settle:  median time at which they got there [s] (how fast)"""
    late, ep, ea, st = [], [], [], []
    for f in fl:
        k0 = int(round(t_late / f["dt"]))
        pe = np.linalg.norm(f["pos"], axis=1)
        ae = np.radians(f["att"])
        sc = 0.5 * (np.exp(-1.5 * pe) + np.exp(-1.5 * ae))
        late.append(np.sum(sc[k0:]) / max(f["T"] - k0, 1))
        if f["full"]:
            ke = max(f["n"] - int(round(t_end / f["dt"])), 0)
            ep.append(pe[ke:].mean())
            ea.append(np.degrees(ae[ke:].mean()))
            out = np.nonzero((pe > 0.3) | (ae > 0.4))[0]
            if len(out) == 0:
                st.append(0.0)
            elif out[-1] < f["n"] - 1:
                st.append((out[-1] + 1) * f["dt"])
            else:
                st.append(np.nan)                  # not inside the band at the end
    st = np.array(st)
    return dict(survival=100 * float(np.mean([f["full"] for f in fl])), late=100 * float(np.mean(late)),
                end_pos=float(np.median(ep)) if ep else np.nan, end_att=float(np.median(ea)) if ea else np.nan,
                settled=100 * float(np.mean(~np.isnan(st))) if len(st) else np.nan,
                t_settle=float(np.nanmedian(st)) if np.any(~np.isnan(st)) else np.nan)


def load_flights(folder):
    """diagnose_replay.load, with 'full' (flight without crash) decided against the real episode length: when every
    swarm of an episode crashes, its file stops at the last crash and that flight was counted as complete."""
    fl, names = load(folder)
    for f in fl:
        f["full"] = f["n"] >= f["T"]
    return fl, names


def short_name(run):
    b = os.path.basename(run.rstrip("/"))
    b = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", b)    # MAPPO folders start with a date
    b = re.sub(r"^\d+_", "", b)                                       # job id
    return b.replace("_omninxt", "").replace("_resumed", "")


def trained_on(run):
    """(attach_slide, (mass lo, hi)) the run was trained with."""
    for f in ("train_args.json", "run_args.json"):
        p = os.path.join(run, f)
        if os.path.isfile(p):
            with open(p) as fh:
                a = json.load(fh)
            mr = a.get("mass_range") or [1.4, 1.4]
            return float(a.get("attach_slide") or 0.0), (float(mr[0]), float(mr[1]))
    return 0.0, (1.4, 1.4)


ONLY = None     # --only: keep only the replay folders whose name contains this (e.g. _dc0.3); else such variants are skipped


def condition_of(folder):
    name = os.path.basename(folder)
    if any(s in name for s in SKIP):
        return None
    if (ONLY not in name) if ONLY else ("_dc" in name):
        return None
    j = re.search(r"_mjump([\d.]+?)at10s", name)
    if j:
        if "_slide" in name or "_m1" in name.replace("_mjump", ""):
            return None
        for c, m in JUMPS:
            if abs(float(j.group(1)) - m) < 1e-6:
                return c
        return None
    m = re.search(r"_m([\d.]+?)(?:_|$)", name)
    if not m:
        return None
    s = re.search(r"_slide([\d.]+?)(?:_|$)", name)
    slide, mass = (float(s.group(1)) if s else 0.0), float(m.group(1))
    for c in CONDS:
        if abs(c[1] - slide) < 1e-6 and abs(c[2] - mass) < 1e-6:
            return c[0]
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="the list given to jobs/eval/robustness_matrix.sh")
    p.add_argument("--out", default="matrix_dec7")
    p.add_argument("--only", default=None, help="use only the replays whose folder name contains this, e.g. _dc0.3 "
                   "(flights with the drone-distance limit at 0.3 m)")
    a = p.parse_args()
    global ONLY
    ONLY = a.only
    with open(a.runs) as f:
        runs = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]

    names = [short_name(r) for r in runs]
    any_jump = any(condition_of(d) in [c for c, _ in JUMPS] for r in runs for d in glob.glob(os.path.join(r, "replay_*")))
    if any_jump:                                   # 1.4 kg until 10 s, then the new mass (nobody trained on this)
        CONDS.extend((c, -1.0, -1.0) for c, _ in JUMPS)
    score = np.full((len(runs), len(CONDS)), np.nan)
    succ, full = score.copy(), score.copy()
    R = {k: score.copy() for k in ("survival", "late", "end_pos", "end_att", "settled", "t_settle")}
    indist = np.zeros_like(score, dtype=bool)
    rows = []
    for i, run in enumerate(runs):
        slide_tr, (mlo, mhi) = trained_on(run)
        # per condition: the replay with the most flights (a video replay of 1 swarm must not replace the
        # 64-flight exam), the newest among equals (names end with a timestamp)
        newest, n_fl = {}, {}
        for d in sorted(glob.glob(os.path.join(run, "replay_*"))):
            c = condition_of(d)
            if not (c and glob.glob(os.path.join(d, "ep*.npz"))):
                continue
            st = re.search(r"(\d{8}_\d{6})$", os.path.basename(d))
            key = (len(load(d)[0]), st.group(1) if st else "")      # most flights, then the newest by its time stamp
            if key >= n_fl.get(c, (0, "")):
                newest[c], n_fl[c] = d, key
        for j, (cname, slide, mass) in enumerate(CONDS):
            indist[i, j] = slide >= 0 and (slide <= slide_tr + 1e-6) and (mlo - 1e-6 <= mass <= mhi + 1e-6)
            if cname not in newest:
                continue
            fl, _ = load_flights(newest[cname])
            m = eval_metrics(fl)
            score[i, j], succ[i, j], full[i, j] = m["score"], m["success_pct"], m["survival_pct"]
            rm = robust_metrics(fl)
            for k in R:
                R[k][i, j] = rm[k]
            rows.append([names[i], cname, "yes" if indist[i, j] else "no", len(fl), f"{m['score']:.1f}",
                         f"{m['success_pct']:.0f}", f"{m['survival_pct']:.0f}", newest[cname]])
        missing = [c[0] for c in CONDS if c[0] not in newest]
        if missing:
            print(f"{names[i]}: no replay yet for {', '.join(missing)}")

    # terminal table: score / success per condition
    w = max(len(n) for n in names) + 2
    print("\neval score (success %)   * = trained on this condition")
    print(" " * w + "".join(f"{c[0]:>17s}" for c in CONDS))
    for i, n in enumerate(names):
        cells = []
        for j in range(len(CONDS)):
            if np.isnan(score[i, j]):
                cells.append(f"{'-':>17s}")
            else:
                cells.append(f"{score[i, j]:9.1f} ({succ[i, j]:3.0f}){'*' if indist[i, j] else ' '}")
        print(f"{n:<{w}s}" + "".join(cells))
    with open(a.out + ".csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["run", "condition", "trained_on_it", "flights", "eval_score", "success_%", "full_%", "replay"])
        wr.writerows(rows)

    # robustness view: the separate questions behind the score
    views = [("survival", "Survival: % flights without crash (higher = better)", "{:.0f}", 40, 100, False),
             ("late", "Score from t = 5 s only (no approach phase)", "{:.0f}", 40, 95, False),
             ("end_pos", "Position error, last 5 s [m] (lower = better)", "{:.2f}", 0.0, 0.4, True),
             ("end_att", "Attitude error, last 5 s [deg] (lower = better)", "{:.0f}", 0, 25, True),
             ("settled", "% flights settled (in 0.3 m / 0.4 rad until the end)", "{:.0f}", 30, 100, False),
             ("t_settle", "Median time to settle [s] (lower = better)", "{:.1f}", 0, 15, True)]
    for k, title, fmt, *_ in views:
        print(f"\n{title}")
        print(" " * w + "".join(f"{c[0]:>17s}" for c in CONDS))
        for i, n in enumerate(names):
            print(f"{n:<{w}s}" + "".join(f"{'-' if np.isnan(R[k][i, j]) else fmt.format(R[k][i, j]):>17s}"
                                         for j in range(len(CONDS))))
    fig2, axs2 = plt.subplots(3, 2, figsize=(15 + 2.5 * any_jump, 3 * (0.5 * len(runs) + 1.6)))
    for ax, (k, title, fmt, vmin, vmax, low_good) in zip(axs2.ravel(), views):
        M = R[k]
        cmap = plt.get_cmap("Blues_r" if low_good else "Blues").copy(); cmap.set_bad("#e6e5e1")
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(runs)):
            for j in range(len(CONDS)):
                v = M[i, j]
                dark = (not np.isnan(v)) and ((v < vmin + 0.4 * (vmax - vmin)) if low_good else (v > vmin + 0.6 * (vmax - vmin)))
                ax.text(j, i, "-" if np.isnan(v) else fmt.format(v) + ("*" if indist[i, j] else ""),
                        ha="center", va="center", fontsize=9, color="white" if dark else ("#555" if np.isnan(v) else "black"))
        ax.set_xticks(range(len(CONDS)), [c[0] for c in CONDS], rotation=20, fontsize=9)
        ax.set_yticks(range(len(runs)), names if ax in axs2[:, 0] else [""] * len(runs), fontsize=9)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(False)
    fig2.text(0.01, 0.003, "darker = better in every panel; errors and settling over the flights that did not crash; "
              "* = condition seen in training", fontsize=9, color="#555")
    fig2.tight_layout()
    fig2.savefig(a.out + "_robust.png", dpi=150, bbox_inches="tight")

    # heat maps
    fig, axs = plt.subplots(1, 2, figsize=(15 + 2.5 * any_jump, 0.55 * len(runs) + 2.2))
    for ax, M, title, vmin, vmax in ((axs[0], score, "Eval score (0-100, darker = better)", 40, 90),
                                     (axs[1], succ, "Success (%, darker = better)", 40, 100)):
        cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("#e6e5e1")       # grey = not replayed yet
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(runs)):
            for j in range(len(CONDS)):
                txt = "-" if np.isnan(M[i, j]) else f"{M[i, j]:.0f}" + ("*" if indist[i, j] else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                        color="#555" if np.isnan(M[i, j]) else ("white" if M[i, j] > vmin + 0.6 * (vmax - vmin) else "black"))
        ax.set_xticks(range(len(CONDS)), [c[0] for c in CONDS], rotation=20)
        ax.set_yticks(range(len(runs)), names if ax is axs[0] else [""] * len(runs))
        ax.set_title(title, loc="left")
        ax.grid(False)
    fig.text(0.01, 0.005, "same 64 flights per cell (seed 0); * = condition seen in training; rim N cm = attachments moved "
             "up to N cm along the rim; jump = payload mass changes from 1.4 kg at t = 10 s", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=160, bbox_inches="tight")
    print(f"\nsaved {a.out}.png, {a.out}_robust.png and {a.out}.csv")


if __name__ == "__main__":
    main()