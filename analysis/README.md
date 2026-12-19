# Analysis scripts

Plain Python (numpy, matplotlib), no simulator. Run from the project root: `python3 analysis/<script> ...`.
They read the outputs of training (`logs/generation_log_<run>.csv`) and of the evaluation jobs (the
`replay_*` folders inside each run folder), and write tables and figures to the project root. Each script documents
its options at the top of the file and with `--help`.

## Evaluation

| Script | Input | Output |
|---|---|---|
| `matrix_table.py` | list of runs | Table and heat maps, one row per controller and one column per test condition: score, success, flights without crash, steady-state errors, time to settle |
| `collapse_check.py` | list of Hebbian runs | As trained against rule off and weights frozen; size and composition of the weight change during the flight |
| `crash_reasons.py` | list of runs | Which termination condition ended each flight, and when |
| `spacing_check.py` | list of runs | "Drones too close" endings against the spacing of the attachment points |
| `fail_summary.py` | list of runs | Drone-failure test: payload error over time, share of flights where the payload reaches the ground |
| `plot_exam.py` | replay folders | Payload error over time for several controllers on the same flights |
| `diagnose_replay.py` | replay folders | Error table of a replay; also provides the loading and metric functions used by the scripts above |
| `plot_replay.py` | one replay folder | One flight in detail |
| `plot_goal_tracking.py` | one replay folder | How well the payload reaches its goal: overview, 3D views, animation |

## Training

| Script | Input | Output |
|---|---|---|
| `plot_hebbian_training.py` | generation logs | Fitness and flight length over the generations, one run or several overlaid |
| `review_runs.py` | generation logs | Learning curves and end-of-run numbers of several runs side by side |
| `mappo_curves.py` | MAPPO run folders | MAPPO learning curves from the TensorBoard event files |

## archive/

Scripts for earlier questions (low-level tracking, hover tilt, mass sweeps, weights of a single flight, figures of the
midterm slide). They still run: `python3 analysis/archive/<script> --help`.
