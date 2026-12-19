#!/usr/bin/env python3
"""Does the Hebbian controller really adapt, or did it collapse to a static one?
Plain python3 + numpy + matplotlib; run from the project root after jobs/eval/plasticity_off_frozen.sh:

    python3 analysis/collapse_check.py --runs runs_collapse.txt

Part 1, table: the same 64 flights, nominal attachments and attachments moved +-15 cm, flown three ways:
    plastic        the controller as trained
    rule off       Hebbian learning rate 0 from the start: the weights stay at their evolved start values
    frozen at 5 s  plasticity on for 5 s, then the weights are held where they are (no rule, no decay)
  Reading: "rule off" as good as "plastic"  -> the rule does nothing useful (collapse to a static controller);
           "rule off" much worse, "frozen at 5 s" as good -> the rule only brings the weights to a working point
           in the first seconds (a fixed warm-up), it does not keep adapting;
           "frozen at 5 s" worse -> the ongoing weight changes matter during the flight.

Part 2, figure collapse_<run>.png, from the weight changes recorded in the plastic flights
(dW = weights minus their evolved start values, flights that did not crash):
    left    size of the change, |dW| / |start weights|, over the flight
    middle  share of the change that is common to all flights and drones (a fixed programme: with the decay, the
            weights settle at start + 0.5 x the average rule output, and the D term is the same for everyone)
    right   the rest, the flight-specific part at the end of the flight:
            - is it alike for the 3 drones of one flight, and for one drone across flights (cosine)?
            - with moved attachments: how much of it is explained by the drone's own attachment shift,
              next to what chance gives (shifts shuffled between flights). Clearly above chance = the weights
              respond to where the cable is attached.
"""
import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnose_replay import eval_metrics
from matrix_table import load_flights, robust_metrics, short_name

CONDS = [("nominal", 0.0), ("moved 15 cm", 0.15)]
VARIANTS = [("plastic", ""), ("rule off", "_heblr0"), ("frozen at 5 s", "_frozen5s")]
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
        variant = "_heblr0" if "_heblr0_" in name + "_" else ("_frozen5s" if "_frozen5s" in name else
                                                               ("other" if "heblr" in name or "freeze" in name or "frozen" in name else ""))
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
    """-> t (S,), dw (S, flights, drones, synapses) of the flights that did not crash, w_start (drones, synapses),
    attachment shifts (flights, drones, 2) or None."""
    out, offs, t, w0 = [], [], None, None
    for f in sorted(glob.glob(os.path.join(folder, "dw_ep*.npz"))):
        z = np.load(f, allow_pickle=True)
        T = int(round(z["t"][-1] / float(z["step_dt"])))
        keep = z["first_crash"] >= T
        out.append(z["dw"][:, keep].astype(np.float64))
        o = np.asarray(z["attach_offsets"])
        offs.append(o[keep].astype(np.float64) if o.ndim == 3 and o.shape[0] == len(keep) else None)
        t, w0 = z["t"], z["w_start"].astype(np.float64)
    off = np.concatenate(offs) if all(o is not None for o in offs) else None
    return t, np.concatenate(out, axis=1), w0, off


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def explained_by_attachment(dev, off, rng):
    """Share of the flight-specific weight change that a straight-line fit on the drone's own attachment shift (x, y)
    explains, and the same with the shifts shuffled between flights (what chance alone gives)."""
    def r2(o):
        num = den = 0.0
        for k in range(dev.shape[1]):
            X = np.c_[o[:, k], np.ones(len(o))]
            Y = dev[:, k] - dev[:, k].mean(0)
            res = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
            num += (res ** 2).sum(); den += (Y ** 2).sum()
        return 1 - num / den
    return r2(off), float(np.mean([r2(off[rng.permutation(len(off))]) for _ in range(20)]))


def weight_figure(run, out):
    data = {}
    for cname, slide in CONDS:
        d = find_replay(run, slide, "", need_dw=True)
        if d:
            data[cname] = load_dw(d)
    if not data:
        print(f"{short_name(run)}: no recorded weight changes (dw_ep*.npz), figure skipped")
        return
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    bars = []
    print(f"\n{short_name(run)}: weight changes in the plastic flights")
    for cname, (t, dw, w0, off) in data.items():
        nf, n_dr = dw.shape[1], dw.shape[2]
        rel = np.linalg.norm(dw, axis=-1) / np.linalg.norm(w0, axis=-1)[None, None, :]      # (S, flights, drones)
        q25, q50, q75 = np.percentile(rel.reshape(len(t), -1), [25, 50, 75], axis=1)
        ax[0].plot(t, 100 * q50, color=COL[cname], lw=2, label=f"{cname} ({nf} flights)")
        ax[0].fill_between(t, 100 * q25, 100 * q75, color=COL[cname], alpha=0.15, lw=0)
        common = dw.mean(axis=(1, 2), keepdims=True)              # the change shared by all flights and drones
        share = (np.linalg.norm(common[:, 0, 0], axis=-1) ** 2 / np.maximum((np.linalg.norm(dw, axis=-1) ** 2).mean(axis=(1, 2)), 1e-20))
        ax[1].plot(t, share, color=COL[cname], lw=2, label=cname)
        dev = (dw - common)[-1]                                    # flight-specific part at the end: (flights, drones, syn)
        same_flight = np.mean([cos(dev[f, i], dev[f, j]) for f in range(nf) for i in range(n_dr) for j in range(i + 1, n_dr)])
        pairs = [(rng.integers(nf), rng.integers(nf)) for _ in range(300)]
        other_flight = np.mean([cos(dev[f, k], dev[g, k]) for f, g in pairs if f != g for k in range(n_dr)])
        per_drone = dev.mean(0)                                    # what each drone does differently, on average
        drone_part = (np.linalg.norm(per_drone, axis=-1) ** 2).mean() / (np.linalg.norm(dev, axis=-1) ** 2).mean()
        line = (f"  {cname:12s} size at the end {100 * q50[-1]:.0f} % of |W start| | common share {share[-1]:.2f} | "
                f"flight-specific part: drones of the same flight {same_flight:+.2f}, same drone in other flights "
                f"{other_flight:+.2f} (cosine), fixed per-drone part {100 * drone_part:.0f} %")
        bars += [(f"{cname[:3]}.: drones,\nsame flight", same_flight, COL[cname]),
                 (f"{cname[:3]}.: same drone,\nother flights", other_flight, COL[cname])]
        if off is not None and np.abs(off).max() > 1e-4:
            ex, ex0 = explained_by_attachment(dev, off, rng)
            line += f" | explained by the drone's attachment shift {100 * ex:.0f} % (chance {100 * ex0:.0f} %)"
            bars += [(f"{cname[:3]}.: explained by\nattachment shift", ex, "#2f9e44"), (f"{cname[:3]}.: same,\nshuffled", ex0, "#adb5bd")]
        print(line)
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("|dW| / |start weights|  [%]")
    ax[0].set_title("How much the weights change in flight", loc="left"); ax[0].legend(frameon=False, fontsize=9)
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("common share")
    ax[1].set_ylim(0, 1.02); ax[1].set_title("Share of the change common to all flights and drones", loc="left")
    ax[1].legend(frameon=False, fontsize=9)
    ax[2].barh(range(len(bars)), [b[1] for b in bars], color=[b[2] for b in bars])
    for i, b in enumerate(bars):
        ax[2].text(max(b[1], 0) + 0.02, i, f"{b[1]:.2f}", va="center", fontsize=9)
    ax[2].set_yticks(range(len(bars)), [b[0].replace("\n", " ") for b in bars], fontsize=8)
    ax[2].invert_yaxis()
    ax[2].set_xlim(min(0, min(b[1] for b in bars)) - 0.05, 1.1); ax[2].axvline(0, color="#333", lw=0.8)
    ax[2].set_title("The flight-specific part of the change", loc="left")
    for a_ in ax:
        a_.grid(alpha=0.3)
    fig.suptitle(short_name(run), x=0.01, ha="left", fontsize=12)
    fig.text(0.01, -0.02, "dW = weights minus their evolved start values; flights that did not crash. Flight-specific part = "
             "dW at the end minus the change common to all flights and drones; cosine 1 = same, 0 = unrelated.", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  saved {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="the list given to jobs/eval/plasticity_off_frozen.sh")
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
                fl, _ = load_flights(d)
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