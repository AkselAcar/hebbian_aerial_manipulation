"""MAPPO with Jack's own network (skrl_mappo_cfg.yaml: 1024-512-256-128 ELU, history of 3 observations, one
policy shared by the 3 drones), trained in the SAME environment as the Hebbian runs: drone model, reward
weights, payload-mass randomisation and (later) attachment randomisation are set exactly as in
train_hebbian.py. Fair comparison = same training conditions, each method with its own architecture.

  train_mappo_full.py --headless --num_envs 4096 --drone omninxt --mass_range 1.0 1.8 --tag omninxt_mass

Output: logs/skrl/mappo_full/<date>_<job>_<tag>/ (checkpoints/agent_<step>.pt, params/, run_args.json)
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="MAPPO (Jack's network) in the Hebbian training conditions")
parser.add_argument("--task", type=str, default="Isaac-flycrane-payload-decentralized-hovering-v0")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--drone", type=str, default="falcon", help="falcon or omninxt (controllers/drone_params.py)")
parser.add_argument("--robot_usd", type=str, default=None)
parser.add_argument("--history_len", type=int, default=3, help="observations stacked as input (Jack: 3)")
parser.add_argument("--mass_range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="payload mass drawn uniformly in [LO, HI] kg at every reset (as train_hebbian.py)")
parser.add_argument("--attach_slide", type=float, default=0.0,
                    help="random cable attachment points: max offset [m] of each from its nominal place, new at every "
                         "reset (needs the flycrane_<drone>_slide USD; 0 = fixed attachments)")
parser.add_argument("--com_margin", type=float, default=0.03,
                    help="with --attach_slide: the payload CoM stays at least this far [m] inside the attachment triangle")
parser.add_argument("--remove_id", action="store_true",
                    help="remove the one-hot drone ID from the observation (45 -> 42 values per step)")
parser.add_argument("--pos_weight", type=float, default=1.5)
parser.add_argument("--ori_weight", type=float, default=6.0)
parser.add_argument("--calm_weight", type=float, default=0.0,
                    help="weight of each of the 4 calm-flight terms (env default 0.5, E1 runs 0)")
parser.add_argument("--policy_lr", type=float, default=None, help="policy learning rate (cfg: 5e-5)")
parser.add_argument("--value_lr", type=float, default=None, help="value learning rate (cfg: 1e-4)")
parser.add_argument("--timesteps", type=int, default=None, help="env steps per drone (cfg: 1.5M)")
parser.add_argument("--checkpoint_interval", type=int, default=None, help="steps between checkpoints (cfg: 25000)")
parser.add_argument("--checkpoint", type=str, default=None,
                    help="resume from this agent_<step>.pt (policy, critic, optimizers and input statistics); "
                         "the step count starts again from 0 in a new log folder")
parser.add_argument("--tag", type=str, default="", help="appended to the log folder name")
parser.add_argument("--cfg", type=str, default=None, help="agent yaml (default: agents/skrl_mappo_cfg.yaml, Jack's)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from datetime import datetime

import gymnasium as gym
import skrl
import yaml
from skrl.utils.runner.torch import Runner

from isaaclab.utils.io import dump_yaml
from isaaclab_rl.skrl import SkrlVecEnvWrapper

import MARL_mav_carry_ext.tasks  # noqa: F401
import MARL_mav_carry_ext.tasks.directMARL.hover.agents as hover_agents
from MARL_mav_carry_ext.tasks.directMARL.hover.marl_hover_env_cfg import MARLHoverEnvCfg

CALM_TERMS = ("action_smoothness_weight", "body_rate_penalty_weight", "force_penalty_weight", "downwash_rew_weight")
N_INPUT = 45                   # observation size per step


def main():
    # --- agent config -------------------------------------------------------
    cfg_path = args_cli.cfg or os.path.join(os.path.dirname(hover_agents.__file__), "skrl_mappo_cfg.yaml")
    with open(cfg_path) as f:
        agent_cfg = yaml.safe_load(f)
    if not agent_cfg["models"].get("shared_across_agents", False):
        print("WARNING: the policy is not shared across the drones; the export will use falcon1's", flush=True)
    if args_cli.policy_lr is not None:
        agent_cfg["agent"]["learning_rate"][0] = args_cli.policy_lr
    if args_cli.value_lr is not None:
        agent_cfg["agent"]["learning_rate"][1] = args_cli.value_lr
    if args_cli.timesteps is not None:
        agent_cfg["trainer"]["timesteps"] = args_cli.timesteps
    if args_cli.checkpoint_interval is not None:
        agent_cfg["agent"]["experiment"]["checkpoint_interval"] = args_cli.checkpoint_interval
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["seed"] = args_cli.seed

    # --- env config, as in train_hebbian.py ---------------------------------
    env_cfg = MARLHoverEnvCfg()
    env_cfg.use_drone(args_cli.drone, args_cli.robot_usd)
    if args_cli.attach_slide > 0:                # same as train_hebbian.py --attach_slide
        env_cfg.use_attachment_slide(args_cli.attach_slide, args_cli.com_margin)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.history_len = args_cli.history_len
    env_cfg.include_drone_id = not args_cli.remove_id
    n_obs = N_INPUT - (3 if args_cli.remove_id else 0)
    # the class computed the spaces with history_len 3; skrl sizes its memory from them
    env_cfg.observation_spaces = {a: n_obs * args_cli.history_len for a in env_cfg.possible_agents}
    if args_cli.mass_range is not None:          # same as train_hebbian.py --mass_range
        mass_ev = env_cfg.events.randomize_mass
        mass_ev.params["mass_distribution_params"] = tuple(args_cli.mass_range)
        mass_ev.mode = "reset"
    env_cfg.pos_track_weight = args_cli.pos_weight
    env_cfg.ori_track_weight = args_cli.ori_weight
    for k in CALM_TERMS:
        setattr(env_cfg, k, args_cli.calm_weight)
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    # --- log folder ----------------------------------------------------------
    root = os.path.abspath(os.path.join("logs", "skrl", "mappo_full"))
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        name += f"_{job}"
    if args_cli.tag:
        name += f"_{args_cli.tag}"
    agent_cfg["agent"]["experiment"]["directory"] = root
    agent_cfg["agent"]["experiment"]["experiment_name"] = name
    log_dir = os.path.join(root, name)
    os.makedirs(log_dir, exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    # what the export script needs to rebuild the same controller
    meta = {**vars(args_cli), "skrl_version": skrl.__version__, "cfg_path": cfg_path}
    with open(os.path.join(log_dir, "run_args.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)

    print(f"[mappo_full] drone {env_cfg.drone} | Jack's network, history {args_cli.history_len} "
          f"({n_obs * args_cli.history_len} inputs{', no drone ID' if args_cli.remove_id else ''}) | weights pos {env_cfg.pos_track_weight} "
          f"ori {env_cfg.ori_track_weight} calm {args_cli.calm_weight} | payload mass "
          f"{args_cli.mass_range or '1.4 fixed'} | attachments +-{args_cli.attach_slide} m | lr {agent_cfg['agent']['learning_rate']} | "
          f"timesteps {agent_cfg['trainer']['timesteps']} | log {log_dir}", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = SkrlVecEnvWrapper(env, ml_framework="torch")
    runner = Runner(env, agent_cfg)
    if args_cli.checkpoint:
        runner.agent.load(os.path.abspath(args_cli.checkpoint))
        print(f"[mappo_full] resumed from {args_cli.checkpoint}", flush=True)
    pol = runner.agent.policies[env.possible_agents[0]]
    print("[mappo_full] policy parameters:",
          {k: tuple(v.shape) for k, v in pol.state_dict().items()}, flush=True)
    runner.run()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()