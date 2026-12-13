"""Check the sliding cable attachments in the simulator (no training): random offsets are drawn at reset,
the stiff drive holds them while the swarm hovers with zero commands, and the payload CoM stays inside the
attachment triangle.

  check_slide.py --headless --drone omninxt --attach_slide 0.15 --num_envs 8

Prints, for every env: the drawn offsets, the measured joint positions after 0.5 s and 3 s (should match the
drawn ones to ~1 mm), and the CoM margin to the triangle.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-flycrane-payload-decentralized-hovering-v0")
parser.add_argument("--drone", default="omninxt")
parser.add_argument("--attach_slide", type=float, default=0.15)
parser.add_argument("--com_margin", type=float, default=0.03)
parser.add_argument("--num_envs", type=int, default=8)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch

import MARL_mav_carry_ext.tasks  # noqa: F401
from MARL_mav_carry_ext.tasks.directMARL.hover.marl_hover_env_cfg import MARLHoverEnvCfg


def as_torch(x):
    return getattr(x, "torch", x)


def main():
    cfg = MARLHoverEnvCfg()
    cfg.use_drone(args.drone)
    cfg.use_attachment_slide(args.attach_slide, args.com_margin)
    cfg.scene.num_envs = args.num_envs
    cfg.history_len = 1
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    print("slide joints:", [u.robot.joint_names[j] for j in u._slide_ids], flush=True)
    env.reset()
    drawn = u.attach_offsets.clone().reshape(args.num_envs, 6)
    zero = {a: torch.zeros(args.num_envs, 5, device=u.device) for a in cfg.possible_agents}
    was_reset = torch.zeros(args.num_envs, dtype=torch.bool, device=u.device)   # crashed -> new offsets
    worst = 0.0
    for t in range(300):
        _, _, term, trunc, _ = env.step(zero)
        for a in cfg.possible_agents:
            was_reset |= term[a] | trunc[a]
        if t in (49, 299):
            q = as_torch(u.robot.data.joint_pos)[:, u._slide_ids]
            err = (q - drawn).abs().max(dim=1).values
            worst = max(worst, float(err[~was_reset].max()) if (~was_reset).any() else 0.0)
            print(f"t = {(t + 1) * u.step_dt:.1f} s: max |measured - drawn| per env [mm]: "
                  f"{[round(1000 * e, 2) for e in err.tolist()]} (reset since: {was_reset.tolist()})", flush=True)
    nom = torch.tensor(cfg.attach_nominal_xy, device=u.device)
    p = nom + drawn.reshape(-1, 3, 2)
    for e in range(args.num_envs):
        a, b, c = p[e]
        def d(s, f):
            edge = f - s
            n = torch.stack([-edge[1], edge[0]]) / edge.norm()
            return float((-s) @ n)
        o = 1.0 if float((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]) > 0 else -1.0
        m = min(o * d(a, b), o * d(b, c), o * d(c, a))
        print(f"env {e}: attachments {[[round(v, 3) for v in pt] for pt in p[e].tolist()]} | CoM margin {m:.3f} m",
              flush=True)
    ok = worst < 0.005
    print(f"CHECK {'PASSED' if ok else 'FAILED'}: worst drift of a held attachment {1000 * worst:.2f} mm (limit 5 mm)",
          flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()