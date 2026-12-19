# Job files

Submit from the project root, for example `sbatch jobs/train/RULE_rule_only.sh`. The header of each file describes
its tasks and gives the exact command. "Job name" is the Slurm name (`#SBATCH -J`), which is also the prefix of the
log file in `logs/`.

## train/

The file name starts with the tag of the runs it produces (`results/<job id>_<tag>...` or
`logs/skrl/mappo_full/..._<tag>...`).

| File | Job name | Runs |
|---|---|---|
| `E2_hebbian_nominal.sh` | `oes_stepE2` | Hebbian on the nominal task: `E2_long` (the reference Hebbian controller), `E2_slowcurr`, `E2_continue` |
| `S1_static_nominal.sh` | `oes_stepS1` | Static network, same recipe: `S1_static_g700`, `S1_static_g1200` |
| `G1_variation_from_scratch.sh` | `train_G1` | Hebbian and MAPPO from scratch with payload mass and / or attachment variation, and MAPPO on the nominal task (`G1_mappo_fixed`) |
| `G1b_variation_relaunch.sh` | `train_G1b` | Relaunch of the same seven runs after an interruption: Hebbian restarted, MAPPO continued from its checkpoints |
| `NOID_no_drone_id.sh` | `train_NOID` | Drone ID removed, nominal task: `NOID_hebb`, `NOID_mappo` |
| `FT_finetune_hebbian.sh` | `train_FT` | `E2_long` fine-tuned with mass and / or attachment variation |
| `FT_finetune_mappo.sh` | `train_FT_mappo` | `G1_mappo_fixed` fine-tuned with the same variation |
| `FT_finetune_mappo_no_id.sh` | `train_FT_noid` | `NOID_mappo` fine-tuned with attachment variation |
| `FT_finetune_hebbian_no_id.sh` | `train_FTN` | `NOID_hebb` fine-tuned with attachment variation, plain and block updates |
| `B41_block_updates.sh` | `train_B41` | Rule updated every generation, start weights every fourth: from scratch (with and without ID) and from `E2_long` |
| `RULE_rule_only.sh` | `train_RULE` | Start weights fixed from `S1_static_g1200`, only the rule evolved: with attachment variation, and nominal control |

## eval/

All take a list file (one run folder per line) unless noted: `sbatch --array=0-<N-1> jobs/eval/<file> <list>`.

| File | Job name | What it flies |
|---|---|---|
| `robustness_matrix.sh` | `matrix_dec7` | Nominal, 1.0 kg, 1.8 kg, attachments moved 15 cm, moved + 1.8 kg |
| `attachments_beyond_range.sh` | `ood_dec10` | The same conditions plus attachments moved 20 and 25 cm; skips what is already done |
| `mass_jump.sh` | `jump_dec7` | Payload mass changes to 2.2 or 0.7 kg at 10 s |
| `plasticity_off_frozen.sh` | `collapse_dec13` | Hebbian runs: as trained with the weights recorded, rule off, weights frozen at 5 s |
| `drone_distance_limit.sh` | `dc_dec15` | Nominal and moved attachments with the drone-distance limit at 0.3 m |
| `drone_failure.sh` | `fail_dec11` | One drone loses thrust at 5 s, terminations off |
| `nominal_exam.sh` | `exam_replays` | Nominal task only |
| `replay_video.sh` | `replay_hebbian` | One run: 64 flights, then 6 filmed flights (takes a run folder, not a list) |
| `videos_hebbian_vs_mappo.sh` | `video_dec8` | Three controllers, three conditions, same scenarios, filmed (no arguments) |
| `list_controllers.sh` | (not a Slurm job) | `bash jobs/eval/list_controllers.sh`: state of the training jobs and the list of controllers for the matrix |

## checks/ and setup

| File | What it does |
|---|---|
| `build_flycrane_asset.sh` | Builds the three-drone asset (URDF and USD) for a drone model. Run once per model. |
| `checks/drone_checks.sh` | Checks after building an asset: known controller on the rebuilt asset, hover test, tiny training |
| `checks/hover_test.sh` | Zero commands for 20 s: how the payload hangs by itself |
| `checks/diag_replays.sh` | Three diagnostic replays of one run (reward per term, plasticity off after 5 s, ID inputs zeroed) |
| `checks/smoke_test.sh` | Short end-to-end test of asset, training (Hebbian, MAPPO, no ID) and replay before launching long runs |

## archive/

Earlier steps, kept for reference; none is needed to reproduce the controllers above.

- `cmaes_*.sh`, `oes_sweep*.sh`: first CMA-ES runs and the OpenAI-ES hyperparameter sweeps.
- `oes_stepA1.sh` to `oes_stepE1.sh`, `oes_mass_rand.sh`: successive changes of plasticity settings, curricula, reward
  weights and drone model that led to the `E2` recipe.
- `marl/`: first runs of the lab's MAPPO pipeline, and MAPPO on the small Hebbian-sized network.
- `oes_stepF1.sh`: a Hebbian rule evolved on top of that small MAPPO policy.
- `smoke_v*.sh`, `smoke_slide.sh`: short tests of earlier versions of the training script.
- `*_replays.sh`, `mass_test.sh`: earlier evaluation jobs, replaced by the files in `eval/`.
