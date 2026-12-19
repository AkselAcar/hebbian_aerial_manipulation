# Hebbian controllers for cooperative payload transport

Semester project at LIS (EPFL), autumn 2026. Aksel Acar, supervised by Fuda van Diggelen and Jack Zeng.

Three drones carry a cable-suspended payload to a goal pose (task `Isaac-flycrane-payload-decentralized-hovering-v0`).
Each drone runs its own small network whose weights change during the flight with a Hebbian rule; the start weights
and the rule parameters (A, B, C, D per synapse) are evolved with OpenAI-ES. The controllers are compared with MAPPO
(the lab's network) and with a static network evolved in the same way, on setups they were not trained on.

## What this branch adds to the lab repository

| Path | Content |
|---|---|
| `scripts/hebbian/train_hebbian.py` | Evolution of Hebbian (or static) controllers. Options are listed at the top of the file. |
| `scripts/hebbian/replay_hebbian.py` | Evaluation of a trained controller (Hebbian, static or MAPPO) on fixed-seed flights; records trajectories, crash reasons, weights, videos. |
| `scripts/hebbian/utils/` | `batched_hebbian.py` (the networks of all drones on the GPU), `EA.py` (OpenAI-ES, CMA-ES), `block_es.py` (rule and weights updated at different rates). `legacy/` holds the first, non-batched controller, no longer used. |
| `scripts/skrl/train_mappo_full.py` | MAPPO with the lab's network, in the same environment and with the same task options as the Hebbian runs. |
| `scripts/skrl/train_mappo_hebbnet.py`, `export_mappo_to_hebbian.py` | MAPPO on the small Hebbian-sized network, and its export to a Hebbian run folder. |
| `scripts/assets/` | `build_flycrane_asset.py` builds the three-drone asset for a drone model (`falcon`, `omninxt`), with or without sliding cable attachments; `check_slide.py` checks the sliding attachments in simulation. |
| `exts/.../tasks/directMARL/hover/` | Additions to the environment, see below. |
| `jobs/` | Slurm job files: `train/`, `eval/`, `checks/`, `archive/`. Index in `jobs/README.md`. |
| `analysis/` | Tables and figures from the evaluation outputs (plain Python, no simulator). Index in `analysis/README.md`. |
| `figures/` | Selected figures. |

Not in git: `logs/` (training logs, MAPPO runs) and `results/` (one folder per Hebbian run).

## Additions to the environment

In `marl_hover_env.py` and `marl_hover_env_cfg.py`. They are off by default.

- **Cable attachment randomisation.** At every reset each attachment point is shifted along the rim of the payload by a
  uniform draw within `attach_slide`; a draw is kept only if the payload centre of mass stays `attach_com_margin`
  inside the attachment triangle, the points are `attach_min_spacing` apart and the cable order is kept
  (`_randomize_attachments`, `_sample_attachments`, `_sample_rim`). Needs the asset built with `--slide`.
- **Drone ID removed from the observation** (`include_drone_id = False`): 42 values instead of 45.
- **Payload mass**: a range drawn at reset in training (`--mass_range`) and a change during a flight in evaluation
  (`--mass_change_at`, `--mass_after`).
- **Drone failure**: one drone loses thrust at a given time (`fail_drone`, `fail_at`), with the early terminations
  switched off (`terminations_off`).
- **Drone-distance threshold** as a parameter (`drone_collision_threshold`).
- **OmniNxt drone model** next to the Falcon (`--drone omninxt`).

## Workflow

All commands are run from the project root. The job files assume the cluster layout described at the end.

1. **Train.** `sbatch jobs/train/E2_hebbian_nominal.sh` writes `results/<job id>_<tag>/` (`theta.npy` = the controller,
   `train_args.json`) and `logs/generation_log_<run>.csv`.
   Curves: `python3 analysis/plot_hebbian_training.py --csv logs/generation_log_<run>.csv`.
2. **Evaluate.** Write the run folders to compare in a text file, one per line (`results/<run>` for Hebbian and static
   runs, `logs/skrl/mappo_full/<run>` for MAPPO), then
   `sbatch --array=0-<N-1> jobs/eval/attachments_beyond_range.sh runs.txt`.
   Every controller flies the same 64 flights per condition (seed 0, 32 swarms x 2 episodes, 20 s); the replays are
   stored inside each run folder.
3. **Analyse.** `python3 analysis/matrix_table.py --runs runs.txt --out matrix` prints the table and saves the figures.

## Controllers

| Name | Run tag | Job file (task) | Trained on |
|---|---|---|---|
| Hebbian | `E2_long` | `train/E2_hebbian_nominal.sh` (0) | nominal setup, 1200 generations |
| Static | `S1_static_g1200` | `train/S1_static_nominal.sh` (1) | same recipe, weights only |
| MAPPO | `G1_mappo_fixed` | `train/G1_variation_from_scratch.sh` (4), continued by `G1b_variation_relaunch.sh` | nominal setup |
| Hebbian / MAPPO, no ID | `NOID_hebb`, `NOID_mappo` | `train/NOID_no_drone_id.sh` | nominal setup, ID removed |
| Hebbian, fine-tuned | `FT_hebb_mass`, `FT_hebb_rim`, `FT_hebb_mass_rim` | `train/FT_finetune_hebbian.sh` | payload mass 1.0-1.8 kg, attachments moved up to 15 cm, or both |
| MAPPO, fine-tuned | `FT_mappo_mass`, `FT_mappo_rim`, `FT_mappo_mass_rim` | `train/FT_finetune_mappo.sh` | same |
| MAPPO, no ID, fine-tuned | `FT_noid_mappo_rim`, `FT_noid_mappo_mass_rim` | `train/FT_finetune_mappo_no_id.sh` | moved attachments (and mass) |
| Hebbian, no ID, fine-tuned | `FT_noid_hebb_rim`, `FT_noid_hebb_rim_b31` | `train/FT_finetune_hebbian_no_id.sh` | moved attachments; plain and block updates |
| Hebbian, block updates | `B41_hebb`, `B41_hebb_noid`, `B41_FT_hebb` | `train/B41_block_updates.sh` | nominal setup; rule updated every generation, start weights every 4th |
| Static + rule | `RULE_S1_rim`, `RULE_S1_nominal` | `train/RULE_rule_only.sh` | start weights fixed from Static, only A, B, C, D evolved |

## Evaluation and metrics

| Question | Job file | Analysis |
|---|---|---|
| Nominal task, payload mass, moved attachments | `eval/robustness_matrix.sh` | `matrix_table.py` |
| Attachments moved beyond the training range (20, 25 cm) | `eval/attachments_beyond_range.sh` | `matrix_table.py` |
| Payload mass changing during the flight | `eval/mass_jump.sh` | `matrix_table.py` |
| Is the rule used? Rule off, weights frozen at 5 s, weights recorded | `eval/plasticity_off_frozen.sh` | `collapse_check.py` |
| Why flights end | (uses the replays above) | `crash_reasons.py`, `spacing_check.py` |
| Drone-distance limit at 0.3 m instead of 0.6 m | `eval/drone_distance_limit.sh` | `matrix_table.py --only _dc0.3`, `crash_reasons.py --only _dc0.3` |
| One drone fails at 5 s | `eval/drone_failure.sh` | `fail_summary.py` |

Metrics (`analysis/matrix_table.py`, `robust_metrics`):

- **flights without crash**: no termination condition of the environment before 20 s;
- **success**: no crash, and within 0.3 m and 0.4 rad of the goal at the end;
- **position and attitude error**: median over the flights without crash of the mean error in the last 5 s;
- **settled**, **time to settle**: the payload stays within 0.3 m and 0.4 rad until the end, and from when;
- **score**: mean over the flight of (exp(-1.5 position error) + exp(-1.5 attitude error)) / 2, zero after a crash.

## Cluster layout assumed by the job files

- project folder `$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext`, skrl fork in
  `$HOME/lis_semester_project/skrl`;
- Isaac Lab 3.0 container `$HOME/containers/isaaclab_3.0.0-beta2.sif`, simulator cache on `/scratch/izar/$USER`;
- submit from the project folder (`sbatch jobs/...`); Slurm logs go to `logs/<job name>_<job id>_<task>.out`.
  The job names (`#SBATCH -J`) are those the runs were launched with, so they match the existing log files; they are
  listed in `jobs/README.md`.
