"""
Replay a trained Hebbian controller and record what the swarms do.

Loads a genome from a training results folder (OpenAI-ES centre `theta.npy`,
or the best sample `x_best.npy`), runs a few episodes with it, and saves for
every episode:
  - the positions of the 3 drones, the payload and the goal at every step,
  - the commands of the 3 drones,
  - when the swarm first crashed and which termination condition(s) did it,
  - optionally an .mp4 of the episode (--video, needs --viz newton on GPUs
    without RT cores such as izar's V100, see Fuda's visualization guide).

Positions are read inside the env's own _get_dones() call, i.e. BEFORE Isaac
Lab auto-resets a crashed env, so the last saved step is the crash itself.

It only evaluates: nothing is trained here. By default the starts and goals come from a fixed seed,
so every controller replayed with the same seed flies exactly the same flights. The plasticity
settings (decay, gate) and the drone model are read from the run's train_args.json.

Typical use (inside the container, see the jobs in jobs/, e.g. review_replays.sh):
  # statistics + trajectories, no rendering, many envs in parallel
  replay_hebbian.py --headless --results_dir results/<run> --num_envs 32 --n_episodes 2
  # one env, several episodes, with video (no --headless)
  replay_hebbian.py --results_dir results/<run> --num_envs 1 --n_episodes 6 --video --viz newton
  # hover test: every drone gets action 0, the network is not used
  replay_hebbian.py --headless --results_dir results/<run> --zero_action --num_envs 32
  # hold test: the goal is the start pose, can the controller stay there?
  replay_hebbian.py --headless --results_dir results/<run> --goal_at_start --num_envs 32
  # low-level check without the network: scripted commands (see --test_signal), then check_tracking.py
  replay_hebbian.py --headless --results_dir results/<run> --test_signal step_z --num_envs 8
  # a controller from earlier in training (theta_hist/, saved every 25 gens since Nov 21)
  replay_hebbian.py --headless --results_dir results/<run> --gen 100 --num_envs 64

Output: <results_dir>/replay_<which>_<timestamp>/
  ep<k>.npz                        trajectories of episode k (all envs)
  ep<k>_env<e>_<reason>_<steps>.mp4  video of env 0 (with --video)
  summary.txt                      survival and crash reasons per env
  weights_ep<k>.npz                with --record_weights: weights + activations of one swarm
                                   over time, and the weight change rate of all swarms
Analysis scripts (project folder): diagnose_replay.py (errors table), plot_replay.py, plot_weights.py.

MAPPO with Jack's network (Dec 7): give --results_dir a train_mappo_full.py run folder
(logs/skrl/mappo_full/<run>, the one with run_args.json and checkpoints/). The skrl policy then flies instead
of the Hebbian network (mean action, no sampling), with the same flights, recordings and outputs:
  replay_hebbian.py --headless --results_dir logs/skrl/mappo_full/<run> --num_envs 32 --n_episodes 2
  (--ckpt <path> for another checkpoint than the last agent_<steps>.pt)
"""

import argparse
import glob
import json
import os
import re
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Replay a trained Hebbian controller")
parser.add_argument("--task", type=str, default="Isaac-flycrane-payload-decentralized-hovering-v0")
parser.add_argument("--results_dir", type=str, required=True,
                    help="training results folder, e.g. results/3217661_p512_eslr0.01")
parser.add_argument("--which", choices=["theta", "best"], default="theta",
                    help="theta = OpenAI-ES search centre (theta.npy); best = best sample ever (x_best.npy)")
parser.add_argument("--best_gen", type=int, default=-1,
                    help="with --which best: generation row of x_best.npy to replay (default: last). "
                         "x_best holds the best-so-far sample at every generation.")
parser.add_argument("--gen", type=int, default=-1,
                    help="with --which theta: replay results/<run>/theta_hist/theta_gen<gen>.npy (the search centre "
                         "at that generation); with --which best: same as --best_gen")
parser.add_argument("--mass_change_at", type=float, default=-1.0,
                    help="mid-flight change: at this time [s] the payload mass becomes --mass_after (all swarms)")
parser.add_argument("--mass_after", type=float, default=None, help="payload mass [kg] after --mass_change_at")
parser.add_argument("--attach_slide", type=float, default=None,
                    help="random cable attachment points (max offset, m); default: as in training (train_args.json)")
parser.add_argument("--com_margin", type=float, default=None, help="CoM margin for --attach_slide (default: as trained)")
parser.add_argument("--goal_at_start", action="store_true",
                    help="hold test: after the reset the goal is set to the payload's start pose (zero error)")
parser.add_argument("--test_signal", choices=["none", "step_z", "sine_x", "rate_p", "pd"], default="none",
                    help="replace the network's commands (same for the 3 drones): step_z = +1 then -1 m/s^2 up "
                         "(t 1-2 s, 2-3 s); sine_x = 1 m/s^2 sine at 0.5 Hz in x from t 1 s; rate_p = roll rate "
                         "+0.5 then -0.5 rad/s (t 1-1.5 s, 1.5-2 s); pd = acc = 2 * payload goal error - 2 * drone "
                         "velocity (a hand-made position controller using the same inputs as the network)")
parser.add_argument("--num_envs", type=int, default=16, help="swarms run in parallel per episode")
parser.add_argument("--n_episodes", type=int, default=1, help="episodes run one after the other")
parser.add_argument("--episode_steps", type=int, default=2000)
parser.add_argument("--lr", type=float, default=0.001, help="Hebbian learning rate (same as in training!)")
parser.add_argument("--payload_mass", type=float, default=None,
                    help="payload mass in kg for the whole replay (default: env default 1.4 kg)")
parser.add_argument("--hebb_decay", type=float, default=None,
                    help="plasticity brake [1/s] (default: the value in <results_dir>/train_args.json, else 0)")
parser.add_argument("--hebb_gate", type=float, default=None,
                    help="plasticity gate [m] (default: the value in <results_dir>/train_args.json, else 0)")
parser.add_argument("--hebb_gate_att", type=float, default=None,
                    help="attitude part of the gate [deg] (default: train_args.json, else 0)")
parser.add_argument("--hebb_gate_mode", choices=["max", "mean"], default=None,
                    help="how position and attitude gates combine (default: train_args.json, else max)")
parser.add_argument("--seed", type=int, default=0,
                    help="random seed of the starts and goals; episode k uses seed+k, so every controller replayed "
                         "with the same seed flies exactly the same start/goal pairs (-1 = new random ones)")
parser.add_argument("--drone", type=str, default=None,
                    help="drone model, controllers/drone_params.py: falcon (default) or omninxt")
parser.add_argument("--robot_usd", type=str, default=None,
                    help="flycrane USD to load instead of the drone's default one (pipeline checks)")
parser.add_argument("--zero_action", action="store_true",
                    help="hover test: every drone gets the action 0 (no acceleration, no body rate); the network "
                         "is not used. Shows where the payload settles on its own (prints its tilt over time)")
parser.add_argument("--freeze_after", type=float, default=-1,
                    help="switch plasticity off after this many seconds of each flight (default: never)")
parser.add_argument("--drone_collision_dist", type=float, default=None,
                    help="distance between two drones (centre to centre, m) under which the flight is ended as "
                         "'drone_collision'. Default: the environment's value (0.6 m, a safety distance). "
                         "E.g. 0.3 = about one drone width, 0 = never")
parser.add_argument("--record_dw", type=float, default=0.0,
                    help="Hebbian runs, any network size: every this many seconds (0 = off) save how far every "
                         "weight of every drone in every swarm is from its evolved start value "
                         "(dw_ep<k>.npz, read by collapse_check.py)")
parser.add_argument("--fail_drone", type=int, default=-1,
                    help="drone failure test: drone index (0-based) whose thrust goes to 0 at --fail_at; "
                         "all early terminations are switched off (the episode always lasts the full 20 s)")
parser.add_argument("--fail_at", type=float, default=5.0, help="time of the drone failure [s]")
parser.add_argument("--ckpt", type=str, default=None,
                    help="MAPPO run only: checkpoint to fly (default: the highest agent_<steps>.pt of the run)")
parser.add_argument("--zero_id", action="store_true", help="set the one-hot drone ID inputs (12:15) to 0")
parser.add_argument("--record_weights", action="store_true",
                    help="save the 3 networks of one swarm during each episode (weights_ep<k>.npz, for plot_network.py)")
parser.add_argument("--record_env", type=int, default=0, help="with --record_weights: which swarm to record")
parser.add_argument("--record_every", type=int, default=5, help="with --record_weights: keep every k-th step")
parser.add_argument("--video", action="store_true", help="record an .mp4 of env 0 per episode")
parser.add_argument("--frame_every", type=int, default=2, help="keep every k-th step in the video")
parser.add_argument("--cam_eye", type=float, nargs=3, default=[9.0, -9.0, 7.0])
parser.add_argument("--cam_lookat", type=float, nargs=3, default=[0.0, 0.0, 1.5])
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
if args_cli.mass_change_at >= 0 and args_cli.mass_after is None:
    parser.error("--mass_change_at needs --mass_after")
if args_cli.video:
    args_cli.enable_cameras = True  # needed for render_mode="rgb_array", before AppLauncher

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys

import gymnasium as gym
import numpy as np
import torch

# Load utils/batched_hebbian.py by its file path: with rendering on, Isaac Sim puts its own
# "utils" package on sys.path, so "from utils.batched_hebbian import ..." can fail.
import importlib.util

_bh_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils", "batched_hebbian.py")
_spec = importlib.util.spec_from_file_location("batched_hebbian", _bh_path)
_bh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bh)
BatchedHebbian = _bh.BatchedHebbian
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_error_magnitude, quat_inv

import MARL_mav_carry_ext.tasks  # noqa: F401
from MARL_mav_carry_ext.tasks.directMARL.hover.marl_hover_env_cfg import MARLHoverEnvCfg

CRASH_REASONS = ["falcon_fly_low", "payload_fly_low", "illegal_contact", "angle_limit_drone",
                 "angle_limit_load", "cable_collision", "drone_collision", "body_pos_outside"]


INPUT_GROUPS = [  # the 45 inputs of each drone's network (partial observation, history 1)
    ("payload pos", 3), ("payload rot", 9), ("drone id", 3), ("own pos", 3), ("own rot", 9),
    ("own vel", 3), ("own ang vel", 3), ("goal pos err", 3), ("goal rot err", 9)]
OUTPUT_NAMES = ["acc x", "acc y", "acc z", "roll rate", "pitch rate"]


class WeightRecorder:
    """Records the networks of one swarm during an episode (weights before each update,
    neuron activations) and, at every step, the weight change of all swarms."""

    def __init__(self, brains, env, every):
        self.b, self.env, self.every = brains, env, every
        self.frames = {k: [] for k in ["t", "W1", "W2", "Wo", "s", "x1", "x2", "out"]}
        self.rate_env, self.rate_all = [], []
        # all swarms: distance of each drone's weights from the start weights, and between drones
        self.W0 = torch.cat([W.reshape(W.shape[0], -1) for W in (brains.W1, brains.W2, brains.Wo)], 1).clone()
        self.dev_t, self.dev, self.pair = [], [], []

    def ids(self):
        return [a * self.b.n_envs + self.env for a in range(self.b.n_agents)]

    def before(self, t, obs_all, alive_env):
        """Call before brains.act: snapshot of the weights and the activations they produce."""
        self.prev = [W.clone() for W in (self.b.W1, self.b.W2, self.b.Wo)]
        if t % self.every:
            return
        Wf = torch.cat([W.reshape(W.shape[0], -1) for W in self.prev], 1)          # (n_brains, 1139)
        na, ne = self.b.n_agents, self.b.n_envs
        self.dev.append((Wf - self.W0).abs().mean(1).view(na, ne).cpu().numpy())   # (drones, envs)
        Wd = Wf.view(na, ne, -1)
        pairs = [(0, 1), (0, 2), (1, 2)] if na == 3 else [(i, j) for i in range(na) for j in range(i + 1, na)]
        self.pair.append(torch.stack([(Wd[i] - Wd[j]).abs().mean(-1) for i, j in pairs]).cpu().numpy())
        self.dev_t.append(t)
        if not alive_env:
            return
        ids = self.ids()
        W1, W2, Wo = (W[ids] for W in self.prev)
        s = self.b.scale(obs_all[ids])
        x1 = torch.tanh(torch.bmm(W1, s.unsqueeze(-1))).squeeze(-1)
        x2 = torch.tanh(torch.bmm(W2, x1.unsqueeze(-1))).squeeze(-1)
        out = torch.tanh(torch.bmm(Wo, x2.unsqueeze(-1))).squeeze(-1)
        for k, v in zip(["W1", "W2", "Wo", "s", "x1", "x2", "out"], [W1, W2, Wo, s, x1, x2, out]):
            self.frames[k].append(v.float().cpu().numpy())
        self.frames["t"].append(t)

    def after(self, mask):
        """Call after brains.act: mean |dW| of this step per layer."""
        d = [(W - P).abs().mean(dim=(1, 2)) for W, P in zip((self.b.W1, self.b.W2, self.b.Wo), self.prev)]
        d = torch.stack(d, 1)                                  # (n_brains, 3 layers)
        self.rate_env.append(d[self.ids()].T.cpu().numpy())    # (3 layers, 3 drones)
        m = mask.float().unsqueeze(1)
        self.rate_all.append(((d * m).sum(0) / m.sum().clamp(min=1)).cpu().numpy())

    def save(self, path, step_dt, first_crash_env):
        f = {k: np.stack(v) if v else np.zeros(0) for k, v in self.frames.items()}
        np.savez_compressed(path, **f, step_dt=step_dt, record_every=self.every, env=self.env,
                            first_crash=first_crash_env,
                            rate_env=np.stack(self.rate_env) / step_dt,   # (T, layer, drone), per second
                            rate_all=np.stack(self.rate_all) / step_dt,   # (T, layer), all swarms alive
                            input_groups=np.array([g for g, _ in INPUT_GROUPS]),
                            input_sizes=np.array([n for _, n in INPUT_GROUPS]),
                            output_names=np.array(OUTPUT_NAMES), lr=self.b.lr,
                            dev_t=np.array(self.dev_t), dev=np.stack(self.dev),        # (F, drones, envs)
                            pair=np.stack(self.pair),                                  # (F, 3 pairs, envs)
                            w0_abs=self.W0.abs().mean(1)[: self.b.n_envs].cpu().numpy())


def _o(obs):
    """Column shift of the inputs after the drone ID: 0 with the ID (45 inputs), -3 without it (42, --remove_id)."""
    return -3 if obs.shape[-1] == 42 else 0


def plasticity_gate(obs_all, gate_pos, gate_att, mode="max"):
    """Neuromodulation of the Hebbian update, per drone (None = no gate).

    Each drone sees the payload's goal errors in its own observation:
      position error  |obs[33:36]| [m]                -> e_p = error / gate_pos
      attitude error  angle of the matrix obs[36:45]  -> e_a = error / gate_att [deg]
    m = min(1, e)  with  e = max(e_p, e_a)  ("keep adapting while either error is large")
                    or   e = mean(e_p, e_a) (mode "mean"); a term with gate 0 is left out.
    """
    terms = []
    if gate_pos > 0:
        terms.append(obs_all[:, 33 + _o(obs_all):36 + _o(obs_all)].norm(dim=1) / gate_pos)
    if gate_att > 0:
        R = obs_all[:, 36 + _o(obs_all):45 + _o(obs_all)].reshape(-1, 3, 3)
        cos = ((R.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1)
        terms.append(torch.rad2deg(torch.arccos(cos)) / gate_att)
    if not terms:
        return None
    e = terms[0] if len(terms) == 1 else (torch.maximum(*terms) if mode == "max" else 0.5 * (terms[0] + terms[1]))
    return e.clamp(max=1.0)


def payload_masses(u, body="load_link"):
    """Payload mass of every env as the simulator currently sees it (None if not readable)."""
    try:
        idx = u.robot.find_bodies(body)[0][0]
    except Exception:
        return None
    getters = (lambda: u.robot.root_physx_view.get_masses(),
               lambda: u.robot.root_view.get_masses(),
               lambda: u.robot.data.body_mass)
    for get in getters:
        try:
            m = get()
            m = torch.as_tensor(getattr(m, "torch", m))
            return m.reshape(m.shape[0], -1)[:, idx].float().cpu()
        except Exception:
            continue
    return None


def test_signal_actions(kind, t, obs):
    """Scripted commands for all drones (obs: (n_brains, 45)), in the env's action units."""
    a = torch.zeros(obs.shape[0], 5, device=obs.device, dtype=torch.float32)
    if kind == "step_z":
        a[:, 2] = 1.0 if 1.0 <= t < 2.0 else (-1.0 if 2.0 <= t < 3.0 else 0.0)
    elif kind == "sine_x":
        a[:, 0] = float(np.sin(2 * np.pi * 0.5 * (t - 1.0))) if t >= 1.0 else 0.0
    elif kind == "rate_p":
        a[:, 3] = 0.5 if 1.0 <= t < 1.5 else (-0.5 if 1.5 <= t < 2.0 else 0.0)
    elif kind == "pd":
        # inputs 33:36 = payload goal position error (goal - payload), 27:30 = drone linear velocity
        a[:, :3] = (2.0 * obs[:, 33 + _o(obs):36 + _o(obs)] - 2.0 * obs[:, 27 + _o(obs):30 + _o(obs)]).clamp(-5.0, 5.0)
    return a


def set_payload_mass(u, mass):
    """Set the payload mass of every env now, with the env's own mass event (same body, absolute value)."""
    term = u.event_manager.get_term_cfg("randomize_mass")
    params = dict(term.params)
    params["mass_distribution_params"] = (float(mass), float(mass))
    term.func(u, None, **params)


def load_genome(results_dir, which, best_gen=-1, gen=-1):
    if which == "theta":
        path = os.path.join(results_dir, "theta.npy")
        if gen >= 0:
            path = os.path.join(results_dir, "theta_hist", f"theta_gen{gen:04d}.npy")
        g = np.load(path)
    else:
        path = os.path.join(results_dir, "x_best.npy")
        g = np.load(path)
        if g.ndim == 2:          # one row per generation (best so far at that generation)
            print(f"x_best.npy has {g.shape[0]} generations, using row {best_gen}")
            g = g[best_gen]
    print(f"loaded {which} from {path}: {g.size} parameters, mean |value| {np.abs(g).mean():.4f}", flush=True)
    return g.astype(np.float64)


def configure_camera(env_cfg, eye, lookat):
    """Point the Isaac Lab camera and the Newton viewer at env 0."""
    try:
        env_cfg.viewer.eye = tuple(eye)
        env_cfg.viewer.lookat = tuple(lookat)
        env_cfg.viewer.origin_type = "env"
        env_cfg.viewer.env_index = 0
    except Exception as e:  # older/newer configs may differ
        print(f"[camera] could not set env_cfg.viewer: {e}")
    try:
        from isaaclab_visualizers.newton import NewtonVisualizerCfg
        env_cfg.sim.visualizer_cfgs = [NewtonVisualizerCfg(eye=tuple(eye), lookat=tuple(lookat),
                                                           visible_env_indices=[0])]
    except Exception as e:
        print(f"[camera] could not configure the Newton viewer: {e}")


def open_writer(path, fps):
    try:
        import imageio.v2 as imageio
        return imageio.get_writer(path, fps=fps)
    except Exception as e:
        print(f"[video] imageio not available ({e}); frames will be saved as .npz instead")
        return None


def is_mappo_run(folder):
    """A train_mappo_full.py run folder (run_args.json + checkpoints/) rather than a Hebbian results folder."""
    return (os.path.isfile(os.path.join(folder, "run_args.json"))
            and not os.path.isfile(os.path.join(folder, "train_args.json")))


def last_checkpoint(run_dir):
    cks = glob.glob(os.path.join(run_dir, "checkpoints", "agent_*.pt"))
    cks = [(int(re.search(r"agent_(\d+)\.pt$", c).group(1)), c) for c in cks if re.search(r"agent_(\d+)\.pt$", c)]
    if not cks:
        raise SystemExit(f"no checkpoints/agent_<steps>.pt in {run_dir}")
    return max(cks)[1]


def build_mappo_policy(env, run_dir, ta, ckpt, agents):
    """Jack's skrl MAPPO policy, rebuilt exactly as in training (same agent cfg, same spaces), weights and input
    statistics loaded from the checkpoint. Returns act(obs_dict) -> (n_agents * n_envs, 5) mean actions, in the
    same layout as the Hebbian brains (agent-major)."""
    import tempfile

    import yaml
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.utils.runner.torch import Runner

    cfg = None
    for cfg_file in (os.path.join(run_dir, "params", "agent.yaml"), ta.get("cfg_path")):   # as trained, else Jack's cfg
        try:
            with open(cfg_file) as f:
                cfg = yaml.safe_load(f)
            break
        except Exception as e:
            print(f"[mappo] could not read {cfg_file} ({type(e).__name__}), trying the next config", flush=True)
    if cfg is None:
        raise SystemExit("no readable agent config for this MAPPO run")
    cfg["trainer"]["close_environment_at_exit"] = False
    cfg["agent"]["experiment"]["directory"] = tempfile.mkdtemp(prefix="mappo_replay_")
    cfg["agent"]["experiment"]["write_interval"] = 0
    cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    runner = Runner(SkrlVecEnvWrapper(env, ml_framework="torch"), cfg)
    agent = runner.agent
    agent.load(os.path.abspath(ckpt))
    agent.enable_training_mode(False, apply_to_models=True)
    print(f"[mappo] policy from {ckpt}", flush=True)

    @torch.no_grad()
    def act(obs):
        out = []
        for a in agents:
            x = agent._observation_preprocessor[a](obs[a])
            _, o = agent.policies[a].act({"observations": x, "states": None}, role="policy")
            out.append(o["mean_actions"].float())
        return torch.cat(out, 0)

    return act


def main():
    mappo = is_mappo_run(args_cli.results_dir)
    if args_cli.which == "best" and args_cli.gen >= 0:
        args_cli.best_gen = args_cli.gen
    genome = None if mappo else load_genome(args_cli.results_dir, args_cli.which, args_cli.best_gen, args_cli.gen)
    if mappo and (args_cli.zero_id or args_cli.record_weights or args_cli.freeze_after >= 0 or args_cli.lr != 0.001):
        raise SystemExit("--zero_id / --record_weights / --freeze_after / --lr are for Hebbian runs only")
    n_envs, T = args_cli.num_envs, args_cli.episode_steps

    env_cfg = MARLHoverEnvCfg()
    drone = args_cli.drone                                  # default: the drone the run was trained with
    _tp = os.path.join(args_cli.results_dir, "run_args.json" if mappo else "train_args.json")
    _ta = {}
    if os.path.isfile(_tp):
        with open(_tp) as f:
            _ta = json.load(f)
    if drone is None:
        drone = _ta.get("drone")
    env_cfg.use_drone(drone or "falcon", args_cli.robot_usd)
    remove_id = bool(_ta.get("remove_id", False))           # trained without the ID inputs: 42 inputs
    env_cfg.include_drone_id = not remove_id
    # random attachment points: as in training unless given (--attach_slide 0 = the nominal attachments)
    slide = args_cli.attach_slide if args_cli.attach_slide is not None else float(_ta.get("attach_slide", 0.0) or 0.0)
    if slide > 0:
        env_cfg.use_attachment_slide(slide, args_cli.com_margin if args_cli.com_margin is not None
                                     else float(_ta.get("com_margin", 0.03)))
    print(f"drone model: {env_cfg.drone} | USD {env_cfg.robot_cfg.spawn.usd_path}", flush=True)
    env_cfg.scene.num_envs = n_envs
    env_cfg.history_len = 1
    if mappo:                        # the policy reads a stack of observations, as in training
        hist = int(_ta.get("history_len", 3))
        env_cfg.history_len = hist
        env_cfg.observation_spaces = {a: (42 if remove_id else 45) * hist for a in env_cfg.possible_agents}
    if args_cli.seed >= 0:
        env_cfg.seed = args_cli.seed
    if args_cli.fail_drone >= 0:
        env_cfg.fail_drone = args_cli.fail_drone
        env_cfg.fail_at = args_cli.fail_at
        env_cfg.terminations_off = True
    if args_cli.payload_mass is not None:
        env_cfg.events.randomize_mass.params["mass_distribution_params"] = (args_cli.payload_mass,) * 2
    if args_cli.video:
        configure_camera(env_cfg, args_cli.cam_eye, args_cli.cam_lookat)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    u = env.unwrapped
    agents = u.cfg.possible_agents
    n_agents = len(agents)
    device = u.device
    fps = max(1, round(1.0 / (u.step_dt * args_cli.frame_every)))
    pm = payload_masses(u)
    mass = float(pm.mean()) if pm is not None else float(args_cli.payload_mass or 1.4)
    print(f"payload mass in the simulator: {mass:.3f} kg"
          + ("" if pm is not None else " (could not read it back, value as requested)"), flush=True)
    print(f"num_envs={n_envs}, step_dt={u.step_dt}, bounding box = ±{getattr(u.cfg, 'bounding_box_threshold', '?')} m",
          flush=True)

    # Snapshot of the state inside _get_dones, i.e. before Isaac Lab resets crashed envs.
    original_get_dones = u._get_dones
    snap = {}

    def get_dones_with_snapshot():
        result = original_get_dones()
        snap["drones"] = u.drone_positions.detach().clone()          # (n_envs, 3, 3), relative to env origin
        snap["load"] = u.load_position.detach().clone()               # (n_envs, 3)
        snap["goal"] = u.pose_command_w[:, :3].detach().clone()       # (n_envs, 3)
        snap["flags"] = torch.stack([getattr(u, n).reshape(-1).bool() for n in CRASH_REASONS], 1)
        q_load, q_goal = u.load_orientation, u.pose_command_w[:, 3:7]
        snap["att_err"] = quat_error_magnitude(q_goal, q_load).detach().clone()   # rad, same as the reward
        snap["load_R"] = matrix_from_quat(q_load).detach().clone()                 # (n_envs, 3, 3)
        snap["goal_R"] = matrix_from_quat(q_goal).detach().clone()
        try:   # payload velocity in the world frame, read directly from the simulator
            st = u.robot.data.body_com_state_w
            st = getattr(st, "torch", st)[:, u._payload_idx].reshape(u.num_envs, -1)
            snap["load_linvel"], snap["load_angvel"] = st[:, 7:10].clone(), st[:, 10:13].clone()
        except Exception:
            snap["load_linvel"], snap["load_angvel"] = u.load_vel.clone(), u.load_ang_vel.clone()
        return result

    u._get_dones = get_dones_with_snapshot

    # plasticity brakes: same as in training unless given on the command line
    targs = {}
    tpath = os.path.join(args_cli.results_dir, "train_args.json")
    if os.path.exists(tpath):
        with open(tpath) as f:
            targs = json.load(f)
    if args_cli.drone_collision_dist is not None:
        print(f"drone_collision distance: {u.cfg.drone_collision_threshold} m -> {args_cli.drone_collision_dist} m", flush=True)
        u.cfg.drone_collision_threshold = float(args_cli.drone_collision_dist)
    hebb_decay = args_cli.hebb_decay if args_cli.hebb_decay is not None else float(targs.get("hebb_decay", 0.0))
    hebb_gate = args_cli.hebb_gate if args_cli.hebb_gate is not None else float(targs.get("hebb_gate", 0.0))
    hebb_gate_att = (args_cli.hebb_gate_att if args_cli.hebb_gate_att is not None
                     else float(targs.get("hebb_gate_att", 0.0)))
    hebb_gate_mode = args_cli.hebb_gate_mode or targs.get("hebb_gate_mode", "max")
    if targs and abs(float(targs.get("lr", args_cli.lr)) - args_cli.lr) > 1e-12:
        print(f"WARNING: trained with Hebbian lr {targs.get('lr')}, replaying with {args_cli.lr}", flush=True)
    print(f"plasticity brakes: decay {hebb_decay}/s, gate {hebb_gate} m, {hebb_gate_att} deg ({hebb_gate_mode})",
          flush=True)
    # network shape and input scaling as in training (older runs: 17-17, fixed bounds)
    hidden = tuple(targs.get("hidden", [17, 17]))
    obs_mean = obs_std = None
    if not mappo and targs.get("obs_norm", "fixed") == "z":
        with open(os.path.join(args_cli.results_dir, "zstats.json")) as f:
            zs = json.load(f)
        obs_mean, obs_std = zs["mean"], zs["std"]
    if remove_id and args_cli.zero_id:
        raise ValueError("this run has no ID inputs (--remove_id); --zero_id does not apply")
    brains = None if mappo else BatchedHebbian(n_states=42 if remove_id else 45, lr=args_cli.lr, device=device, decay=hebb_decay * u.step_dt,
                            hidden=hidden, obs_mean=obs_mean, obs_std=obs_std)
    print(f"network hidden layers {hidden}, inputs {'z-normalised' if obs_mean is not None else 'fixed bounds'}",
          flush=True)
    # ID inputs at the value that is 0 after scaling (as train_hebbian.py --no_id); runs trained without the ID
    # are always replayed without it
    id_fill = torch.tensor(obs_mean[12:15] if obs_mean is not None else [0.0, 0.0, 0.0], device=device)
    if targs.get("no_id"):
        args_cli.zero_id = True
        print("run trained without the drone ID: ID inputs hidden", flush=True)
    fw = os.path.join(args_cli.results_dir, "fixed_weights.npy")
    if not mappo and genome.size == 4 * brains.n_syn and os.path.isfile(fw):       # --from_mappo run: only A, B, C, D evolved
        genome = np.concatenate([np.load(fw).astype(np.float64).reshape(-1), genome])
        print(f"start weights from {fw} (fixed during training)", flush=True)
    if args_cli.record_dw > 0 and mappo:
        raise SystemExit("--record_dw is for Hebbian runs only")
    if args_cli.record_weights and (mappo or brains.W2 is None):
        raise SystemExit("--record_weights only supports the network with 2 hidden layers")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    policy = None
    if mappo:
        ckpt = args_cli.ckpt or last_checkpoint(args_cli.results_dir)
        policy = build_mappo_policy(env, args_cli.results_dir, _ta, ckpt, agents)
    label = args_cli.which if args_cli.which == "theta" or args_cli.best_gen == -1 else f"best_gen{args_cli.best_gen}"
    if args_cli.which == "theta" and args_cli.gen >= 0:
        label = f"theta_gen{args_cli.gen:04d}"
    if mappo:
        m_ = re.search(r"agent_(\d+)\.pt$", ckpt)
        label = f"mappo_{m_.group(1)}" if m_ else "mappo_" + os.path.splitext(os.path.basename(ckpt))[0]
    if args_cli.goal_at_start:
        label += "_goalatstart"
    if slide > 0:
        label += f"_slide{slide:g}"
    if args_cli.mass_change_at >= 0:
        label += f"_mjump{args_cli.mass_after:g}at{args_cli.mass_change_at:g}s"
    if args_cli.test_signal != "none":
        label = f"signal_{args_cli.test_signal}"        # the genome is not used
    if args_cli.payload_mass is not None:
        label += f"_m{args_cli.payload_mass:g}"
    if args_cli.fail_drone >= 0:
        label += f"_fail{args_cli.fail_drone}at{args_cli.fail_at:g}s"
    if args_cli.lr != 0.001:
        label += f"_heblr{args_cli.lr:g}"          # e.g. _heblr0 = plasticity switched off
    if args_cli.freeze_after >= 0:
        label += f"_frozen{args_cli.freeze_after:g}s"       # "_freeze..." = old replays, where the weights decayed back
    if args_cli.drone_collision_dist is not None:
        label += f"_dc{args_cli.drone_collision_dist:g}"
    if args_cli.zero_id:
        label += "_noid"
    if args_cli.zero_action:
        label = "zero_action"                           # the genome is not used
    if env_cfg.drone != "falcon" or args_cli.robot_usd:
        label += f"_{env_cfg.drone}" + ("_usd" if args_cli.robot_usd else "")
    out_dir = os.path.join(args_cli.results_dir, f"replay_{label}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    summary = [(f"MAPPO policy {ckpt}" if mappo else f"genome: {args_cli.which} from {args_cli.results_dir}, Hebbian lr {args_cli.lr}") + f", payload {mass:.3f} kg, "
               f"seed {args_cli.seed}",
               f"bounding box: ±{getattr(u.cfg, 'bounding_box_threshold', '?')} m (drone positions, any axis)", ""]
    all_survived = []

    for ep in range(args_cli.n_episodes):
        if not mappo:
            brains.load(genome[None, :], n_envs, n_agents)
            brains.lr = args_cli.lr
            brains.decay = hebb_decay * u.step_dt        # restored: --freeze_after switches it off during a flight
        if args_cli.seed >= 0:                       # same start/goal pairs for every controller
            torch.manual_seed(args_cli.seed + ep)
            np.random.seed(args_cli.seed + ep)
        obs, _ = env.reset()
        if args_cli.mass_change_at >= 0 and ep > 0:          # back to the starting mass for the next episode
            set_payload_mass(u, mass)
        if args_cli.goal_at_start:              # goal = the payload's start pose, then fresh observations
            st = u.robot.data.body_com_state_w
            st = getattr(st, "torch", st)[:, u._payload_idx].reshape(u.num_envs, -1)
            u.pose_command_w[:, :3] = st[:, :3] - u.scene.env_origins
            u.pose_command_w[:, 3:7] = st[:, 3:7]
            obs = u._get_observations()
            print(f"goal at start: initial position error {u.goal_pos_error.norm(dim=-1).max():.4f} m (max over envs)",
                  flush=True)
        rew_names = list(u._episode_sums.keys())
        rew_rec = []
        alive = torch.ones(n_envs, dtype=torch.bool, device=device)
        rotor_sums, alive_steps = torch.zeros(3, device=device), torch.zeros((), device=device)
        first_crash = np.full(n_envs, T)
        reasons = np.zeros((n_envs, len(CRASH_REASONS)), dtype=bool)
        attach0 = u.attach_offsets.cpu().numpy().copy() if hasattr(u, "attach_offsets") else np.zeros((n_envs, 3, 2))
        rec = {k: [] for k in ["drones", "load", "goal", "actions", "alive",
                               "att_err", "load_R", "goal_R", "load_linvel", "load_angvel",
                               "acc_meas", "rate_meas", "drone_quat"]}
        wrec = WeightRecorder(brains, args_cli.record_env, args_cli.record_every) if args_cli.record_weights else None
        dw_every = int(round(args_cli.record_dw / u.step_dt)) if args_cli.record_dw > 0 else 0
        dw_t, dw_rec = [], []
        frames, writer = [], None
        if args_cli.video:
            clip_tmp = os.path.join(out_dir, f"ep{ep}_tmp.mp4")
            writer = open_writer(clip_tmp, fps)

        for t in range(T):
            if args_cli.mass_change_at >= 0 and t == int(round(args_cli.mass_change_at / u.step_dt)):
                set_payload_mass(u, args_cli.mass_after)
                pm_now = payload_masses(u)
                print(f"t = {t * u.step_dt:.2f} s: payload mass {mass:.2f} -> "
                      f"{float(pm_now.mean()) if pm_now is not None else float('nan'):.2f} kg (asked {args_cli.mass_after})",
                      flush=True)
            obs_all = torch.cat([obs[a] for a in agents], dim=0)
            if args_cli.zero_id:
                obs_all[:, 12:15] = id_fill.to(obs_all.dtype)
            if not mappo and args_cli.freeze_after >= 0 and t * u.step_dt >= args_cli.freeze_after:
                brains.lr = 0.0
                brains.decay = 0.0                       # without this the weights decay back to their start values
            mask = alive.repeat(n_agents)
            if wrec:
                wrec.before(t, obs_all, bool(alive[args_cli.record_env]))
            if mappo:
                acts = policy(obs) * mask.unsqueeze(1)
            else:
                gate = plasticity_gate(obs_all, hebb_gate, hebb_gate_att, hebb_gate_mode)
                acts = brains.act(obs_all, update_mask=mask, gate=gate) * mask.unsqueeze(1)
            if args_cli.zero_action:
                acts = torch.zeros_like(acts)
            if args_cli.test_signal != "none":
                acts = test_signal_actions(args_cli.test_signal, t * u.step_dt, obs_all) * mask.unsqueeze(1)
            if wrec:
                wrec.after(mask)
            if dw_every and (t % dw_every == 0 or t == T - 1):
                # weights minus their evolved start values, all layers in the genome order: (envs, drones, synapses)
                d = torch.cat([(W - W0).reshape(n_agents, n_envs, -1) for W, W0 in zip(brains.Ws, brains.W_start)], -1)
                dw_rec.append(d.permute(1, 0, 2).float().cpu().numpy())
                dw_t.append((t + 1) * u.step_dt)
            acts = acts.view(n_agents, n_envs, -1)
            prev_sums = torch.stack([u._episode_sums[k].clone() for k in rew_names], 1)
            obs, rewards, terminated, truncated, _ = env.step({a: acts[i] for i, a in enumerate(agents)})
            # reward of this step, per term (the env zeroes its sums for envs it resets -> NaN there)
            inc = torch.stack([u._episode_sums[k] for k in rew_names], 1) - prev_sums
            ended = (terminated[agents[0]].reshape(-1) | truncated[agents[0]].reshape(-1)).bool()
            inc[ended] = float("nan")
            rew_rec.append(inc.float().cpu().numpy())

            alive_before = alive.clone()
            rec["drones"].append(snap["drones"].cpu().numpy())
            rec["load"].append(snap["load"].cpu().numpy())
            rec["goal"].append(snap["goal"].cpu().numpy())
            rec["actions"].append(acts.permute(1, 0, 2).cpu().numpy())    # (n_envs, 3 drones, 5)
            rec["alive"].append(alive_before.cpu().numpy())
            for k in ["att_err", "load_R", "goal_R", "load_linvel", "load_angvel"]:
                rec[k].append(snap[k].float().cpu().numpy())
            # what the drones actually did, to compare with the commands (check_tracking.py):
            # linear acceleration in the world frame (no gravity, like the command) and body rates
            q = u.drone_orientations.reshape(-1, 4)
            rate_b = quat_apply(quat_inv(q), u.drone_angular_velocities.reshape(-1, 3)).view(n_envs, n_agents, 3)
            rec["acc_meas"].append(u.drone_linear_accelerations.float().cpu().numpy())
            rec["rate_meas"].append(rate_b.float().cpu().numpy())
            rec["drone_quat"].append(u.drone_orientations.float().cpu().numpy())

            crashed = terminated[agents[0]].reshape(-1).bool()
            timed_out = truncated[agents[0]].reshape(-1).bool()
            new_crash = (crashed & alive).cpu().numpy()
            if new_crash.any():
                first_crash[new_crash] = t + 1
                reasons[new_crash] = snap["flags"].cpu().numpy()[new_crash]

            if args_cli.video and bool(alive[0]) and t % args_cli.frame_every == 0:
                frame = env.render()
                if frame is not None:
                    frame = np.asarray(frame)
                    if writer is not None:
                        writer.append_data(frame)
                    else:
                        frames.append(frame)

            if hasattr(u, "rotor_sat_now"):
                af = alive.float()
                rotor_sums += torch.stack([(u.rotor_sat_now * af).sum(), (u.rotor_thrust_frac_now * af).sum(),
                                           (u.rotor_thrust_frac_max_drone * af).sum()])
                alive_steps += af.sum()
            alive &= ~(crashed | timed_out)
            if not bool(alive.any()):
                break

        # --- save this episode ---------------------------------------------------
        np.savez_compressed(os.path.join(out_dir, f"ep{ep}.npz"),
                            drones=np.stack(rec["drones"]), load=np.stack(rec["load"]),
                            goal=np.stack(rec["goal"]), actions=np.stack(rec["actions"]),
                            alive=np.stack(rec["alive"]), first_crash=first_crash, reasons=reasons,
                            att_err=np.stack(rec["att_err"]), load_R=np.stack(rec["load_R"]),
                            goal_R=np.stack(rec["goal_R"]), load_linvel=np.stack(rec["load_linvel"]),
                            load_angvel=np.stack(rec["load_angvel"]),
                            acc_meas=np.stack(rec["acc_meas"]), rate_meas=np.stack(rec["rate_meas"]),
                            drone_quat=np.stack(rec["drone_quat"]),          # (T, n_envs, 3 drones, 3 or 4)
                            goal_at_start=args_cli.goal_at_start, test_signal=args_cli.test_signal,
                            attach_offsets=attach0,   # (envs, 3 attachments, x/y) offsets from nominal [m]
                            mass_change_at=args_cli.mass_change_at, mass_after=args_cli.mass_after or np.nan,
                            reason_names=np.array(CRASH_REASONS), step_dt=u.step_dt, payload_mass=mass,
                            hebbian_lr=args_cli.lr, hebb_decay=hebb_decay, hebb_gate=hebb_gate,
                            hebb_gate_att=hebb_gate_att, seed=args_cli.seed, hebb_gate_mode=hebb_gate_mode, zero_action=args_cli.zero_action,
                            rew_terms=np.stack(rew_rec), rew_names=np.array(rew_names),   # (T, n_envs, terms)
                            freeze_after=args_cli.freeze_after, zero_id=args_cli.zero_id,
                            bbox=float(getattr(u.cfg, "bounding_box_threshold", 5.0)),
                            fail_drone=args_cli.fail_drone, fail_at=args_cli.fail_at)
        if dw_rec:
            w0 = torch.cat([W0[::n_envs].reshape(n_agents, -1) for W0 in brains.W_start], -1)   # (drones, synapses)
            np.savez_compressed(os.path.join(out_dir, f"dw_ep{ep}.npz"), dw=np.stack(dw_rec), t=np.array(dw_t),
                                w_start=w0.float().cpu().numpy(), layer_sizes=np.array(brains.n_layer),
                                first_crash=first_crash, attach_offsets=attach0, step_dt=u.step_dt,
                                hebbian_lr=args_cli.lr, hebb_decay=hebb_decay)
            print(f"[dw] episode {ep}: {len(dw_t)} snapshots of {dw_rec[0].shape[-1]} weights x {n_agents} drones "
                  f"x {n_envs} swarms", flush=True)
        if wrec:
            wpath = os.path.join(out_dir, f"weights_ep{ep}.npz")
            wrec.save(wpath, u.step_dt, int(first_crash[args_cli.record_env]))
            print(f"[weights] episode {ep}: {wpath}", flush=True)
        if args_cli.video:
            r0 = "+".join(n for n, f in zip(CRASH_REASONS, reasons[0]) if f) or "full_episode"
            clip = os.path.join(out_dir, f"ep{ep}_env0_{r0}_{first_crash[0]}steps.mp4")
            if writer is not None:
                writer.close()
                os.replace(clip_tmp, clip)
            elif frames:
                np.savez_compressed(clip.replace(".mp4", "_frames.npz"), frames=np.stack(frames))
            print(f"[video] episode {ep}: {clip}", flush=True)

        all_survived.append(first_crash)
        # payload tilt = angle between its own up axis and the world vertical (0 = level), alive swarms only
        Rz = np.stack(rec["load_R"])[:, :, 2, 2]                          # (T, n_envs)
        tilt = np.degrees(np.arccos(np.clip(Rz, -1, 1)))
        tilt[~np.stack(rec["alive"])] = np.nan
        line = "payload tilt (median over alive swarms) at " + ", ".join(
            f"{s_:g} s: {np.nanmedian(tilt[min(int(s_ / u.step_dt), len(tilt) - 1)]):.0f} deg"
            for s_ in (0, 1, 2, 5, 10, 20) if not np.all(np.isnan(tilt[min(int(s_ / u.step_dt), len(tilt) - 1)])))
        print(f"episode {ep}: {line}", flush=True)
        summary.append(f"ep {ep}: {line}")
        if float(alive_steps) > 0:
            rot = (rotor_sums / alive_steps).cpu().numpy()
            line = (f"rotors at the thrust limit {rot[0]:.1%} of the time, mean thrust {rot[1]:.0%} of max, "
                    f"most loaded drone {rot[2]:.0%}")
            print(f"episode {ep}: {line}", flush=True)
            summary.append(f"ep {ep}: {line}")
        for e in range(n_envs):
            r = ", ".join(n for n, f in zip(CRASH_REASONS, reasons[e]) if f) or "never crashed"
            summary.append(f"ep {ep} env {e:3d}: survived {first_crash[e]:5d} steps | {r}")
        print(f"episode {ep}: mean survival {first_crash.mean():.0f} steps, "
              f"full episodes {np.mean(first_crash >= T):.0%}, "
              f"body_pos_outside in {reasons[:, CRASH_REASONS.index('body_pos_outside')].sum()} of {n_envs} envs",
              flush=True)

    s = np.concatenate(all_survived)
    summary += ["", f"overall: {s.size} swarms, mean survival {s.mean():.0f} steps, "
                    f"full episodes {np.mean(s >= T):.0%}"]
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(summary) + "\n")
    print(f"saved replay to {out_dir}", flush=True)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()