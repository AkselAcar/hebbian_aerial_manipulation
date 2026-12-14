#!/usr/bin/env python3
"""Does the Hebbian controller really adapt, or did it collapse to a static one? (Fuda, Dec 12)
Plain python3 + numpy + matplotlib; run from the project root after jobs/collapse_dec13.sh:

    python3 collapse_check.py --runs runs_collapse.txt

Part 1, table: the same 64 flights, nominal attachments and attachments moved +-15 cm, flown three ways:
    plastic        the controller as trained
    rule off       Hebbian learning rate 0 from the start: the weights stay at their evolved start values
    frozen at 5 s  plasticity on for 5 s, then the weights are frozen
  Reading: "rule off" as good as "plastic"  -> the rule does nothing useful (collapse to a static controller);
           "rule off" much worse, "frozen at 5 s" as good -> the rule only brings the weights to a working point
           in the first seconds (a fixed warm-up), it does not keep adapting;
           "frozen at 5 s" worse -> the ongoing weight changes matter during the flight.

Part 2, figure collapse_<run>.png, from the weight changes recorded in the plastic flights
(dW = weights minus their evolved start values, flights that did not crash):
    left    size of the change, |dW| / |start weights|, over the flight
    middle  share of the change that is the same in every flight ("common share", per drone):
            |mean over flights of dW|^2 / mean over flights of |dW|^2.  1 = the weights change in exactly the
            same way whatever the flight; lower = the change depends on the flight (start, goal, attachments)
    right   similarity (cosine) of the average change at the end, between drones and between the two conditions:
            1 = same change, 0 = unrelated
"""
import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnose_replay import eval_metrics, load
from matrix_table import robust_metrics, short_name

CONDS = [("nominal", 0.0), ("moved 15 cm", 0.15)]
VARIANTS = [("plastic", ""), ("rule off", "_heblr0"), ("frozen at 5 s", "_freeze5s")]
SKIP = ("goalatstart", "mjump", "_fail", "signal_", "zero_action", "_gen", "best_", "_noid")
COL = {"nominal": "#2a6fdb", "moved 15 cm": "#e8590c"}


def find_replay(run, slide, tag, need_dw=False):
    """Replay folder of this run for the condition (payload 1.4 kg) and variant: the one with the most flights
    (a 3-flight video replay must not replace the 64-flight test), the newest among equals; None if missing."""
    best, best_key = None, None
    for d in sorted(glob.glob(os.path.join(run, "replay_*"))):
        name = os.path.basename(d)
        if any(s in name for s in SKIP) or not glob.glob(os.path.join(d, "ep*.npz")):
            continue
        s = re.search(r"_slide([\d.]+?)(?:_|$)", name)
        m = re.search(r"_m([\d.]+?)(?:_|$)", name)
        if abs((float(s.group(1)) if s else 0.0) - slide) > 1e-6 or (m and abs(float(m.group(1)) - 1.4) > 1e-6):
            continue
        variant = "_heblr0" if "_heblr0_" in name + "_" else ("_freeze5s" if "_freeze5s" in name else
                                                               ("other" if "heblr" in name or "freeze" in name else ""))
        if variant != tag:
            continue
        if need_dw and not glob.glob(os.path.join(d, "dw_ep*.npz")):
            continue
        n = sum(np.load(e)["alive"].shape[1] for e in glob.glob(os.path.join(d, "ep*.npz"))
                if os.path.basename(e)[2:-4].isdigit())
        stamp = re.search(r"(\d{8}_\d{6})$", name)
        key = (n, stamp.group(1) if stamp else "")
        if best_key is None or key >= best_key:
            best, best_key = d, key
    return best


def load_dw(folder):
    """-> t (S,), dw (S, flights, drones, synapses) of the flights that did not crash, w_start (drones, synapses)."""
    out, t, w0 = [], None, None
    for f in sorted(glob.glob(os.path.join(folder, "dw_ep*.npz"))):
        z = np.load(f)
        T = int(round(z["t"][-1] / float(z["step_dt"])))
        keep = z["first_crash"] >= T
        out.append(z["dw"][:, keep].astype(np.float64))
        t, w0 = z["t"], z["w_start"].astype(np.float64)
    return t, np.concatenate(out, axis=1), w0


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def weight_figure(run, out):
    data = {}
    for cname, slide in CONDS:
        d = find_replay(run, slide, "", need_dw=True)
        if d:
            data[cname] = load_dw(d)
    if not data:
        print(f"{short_name(run)}: no recorded weight changes (dw_ep*.npz), figure skipped")
        return
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    means, labels = [], []
    print(f"\n{short_name(run)}: weight changes in the plastic flights")
    for cname, (t, dw, w0) in data.items():
        n_dr = dw.shape[2]
        rel = np.linalg.norm(dw, axis=-1) / np.linalg.norm(w0, axis=-1)[None, None, :]      # (S, flights, drones)
        q25, q50, q75 = np.percentile(rel.reshape(len(t), -1), [25, 50, 75], axis=1)
        ax[0].plot(t, 100 * q50, color=COL[cname], lw=2, label=f"{cname} ({dw.shape[1]} flights)")
        ax[0].fill_between(t, 100 * q25, 100 * q75, color=COL[cname], alpha=0.15, lw=0)
        mean_f = dw.mean(axis=1)                                                             # (S, drones, synapses)
        share = (np.linalg.norm(mean_f, axis=-1) ** 2 / np.maximum((np.linalg.norm(dw, axis=-1) ** 2).mean(axis=1), 1e-20))
        ax[1].plot(t, share.mean(axis=1), color=COL[cname], lw=2, label=cname)
        for k in range(n_dr):
            means.append(mean_f[-1, k])
            labels.append(f"{cname[:3]}. d{k + 1}")
        print(f"  {cname:12s} |dW|/|W start| at the end: median {100 * q50[-1]:.0f} % | common share at the end: "
              f"{share[-1].mean():.2f} | change between drones (cosine): "
              f"{np.mean([cos(mean_f[-1, i], mean_f[-1, j]) for i in range(n_dr) for j in range(i + 1, n_dr)]):.2f}")
    if len(data) == 2:
        (_, a, _), (_, b, _) = data.values()
        print(f"  nominal vs moved, same drone (cosine of the average change at the end): "
              f"{np.mean([cos(a.mean(1)[-1, k], b.mean(1)[-1, k]) for k in range(a.shape[2])]):.2f}")
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("|dW| / |start weights|  [%]")
    ax[0].set_title("How much the weights change in flight", loc="left"); ax[0].legend(frameon=False, fontsize=9)
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("common share")
    ax[1].set_ylim(0, 1.02); ax[1].set_title("Is the change the same in every flight?", loc="left")
    ax[1].legend(frameon=False, fontsize=9)
    for a_ in ax[:2]:
        a_.grid(alpha=0.3)
    M = np.array([[cos(x, y) for y in means] for x in means])
    im = ax[2].imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax[2].grid(False)
    for i in range(len(means)):
        for j in range(len(means)):
            ax[2].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                       color="white" if abs(M[i, j]) > 0.6 else "black")
    ax[2].set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax[2].set_yticks(range(len(labels)), labels, fontsize=8)
    ax[2].set_title("Similarity of the average change at the end", loc="left")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    fig.suptitle(short_name(run), x=0.01, ha="left", fontsize=12)
    fig.text(0.01, -0.02, "dW = weights minus their evolved start values; flights that did not crash; band = 25-75 % "
             "over flights and drones; d1-d3 = drones", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  saved {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="the list given to jobs/collapse_dec13.sh")
    a = p.parse_args()
    with open(a.runs) as f:
        runs = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]

    hdr = ["controller", "attachments", "variant", "flights", "survival %", "success %", "pos last 5 s [m]",
           "att last 5 s [deg]", "score"]
    rows = []
    for run in runs:
        for cname, slide in CONDS:
            for vname, tag in VARIANTS:
                d = find_replay(run, slide, tag)
                if not d:
                    rows.append([short_name(run), cname, vname] + ["-"] * 6)
                    continue
                fl, _ = load(d)
                m, r = eval_metrics(fl), robust_metrics(fl)
                rows.append([short_name(run), cname, vname, len(fl), f"{m['survival_pct']:.0f}", f"{m['success_pct']:.0f}",
                             f"{r['end_pos']:.2f}", f"{r['end_att']:.0f}", f"{m['score']:.1f}"])
    w = [max(len(str(r[i])) for r in rows + [hdr]) + 2 for i in range(len(hdr))]
    print("".join(f"{h:<{w[i]}s}" if i < 3 else f"{h:>{w[i]}s}" for i, h in enumerate(hdr)))
    for k, r in enumerate(rows):
        if k and r[1] != rows[k - 1][1]:
            print()
        print("".join(f"{str(v):<{w[i]}s}" if i < 3 else f"{str(v):>{w[i]}s}" for i, v in enumerate(r)))
    for run in runs:
        weight_figure(run, f"collapse_{short_name(run)}.png")


if __name__ == "__main__":
    main()