#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J jump_replays
#SBATCH -o logs/%x_%A_%a.out

# Out-of-distribution test 2: the payload mass changes DURING the flight (Fuda: "dynamic changes").
# Every controller was trained with 1.4 kg only. Each flies the exam flights (seed 0, 64 flights); at t = 10 s
# the payload becomes 2.2 kg (+57 %) or 0.7 kg (-50 %). This is where online plasticity should help.
#   sbatch --array=0-<2*N-1> jobs/archive/jump_replays.sh mass_runs.txt     (same list file as jobs/archive/mass_replays.sh)
# Task i -> line i / 2, new mass i % 2.  The .out log prints "payload mass 1.40 -> 2.20 kg" when the change happened.
# Then, per new mass: python3 analysis/plot_exam.py --replays results/*/replay_*_mjump2.2at10s_* --event_at 10 --out jump_2.2

LIST=$1
mapfile -t LINES < <(grep -v '^\s*#' "$LIST" | grep -v '^\s*$')
AFTER=(2.2 0.7)
i=$SLURM_ARRAY_TASK_ID
read -r RUN HLR <<< "${LINES[$((i / 2))]}"
HLR=${HLR:-0.001}
M=${AFTER[$((i % 2))]}
[ -f "$RUN/theta.npy" ] || { echo "task $i: no theta.npy in '$RUN'"; exit 1; }
echo "task $i: $RUN, Hebbian lr $HLR, payload 1.4 -> $M kg at t = 10 s"

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_jump$i
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1

apptainer exec --nv \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONUNBUFFERED=1 \
  -B "$REPO":/workspace/project \
  -B $KIT/cache:/isaac-sim/kit/cache -B $KIT/data:/isaac-sim/kit/data -B $KIT/logs:/isaac-sim/kit/logs \
  "$SIF" \
  /bin/bash -c "
    export PYTHONPATH=/workspace/project/exts/MARL_mav_carry_ext:\$PYTHONPATH
    cd /workspace/project
    /workspace/isaaclab/_isaac_sim/python.sh scripts/hebbian/replay_hebbian.py --headless \
      --results_dir $RUN --which theta --num_envs 32 --n_episodes 2 --lr $HLR --mass_change_at 10 --mass_after $M
  "