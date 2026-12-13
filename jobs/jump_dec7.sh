#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J jump_dec7
#SBATCH -o logs/%x_%A_%a.out

# Out-of-distribution test 2: the payload mass changes DURING the flight (Fuda: "dynamic changes").
# (Dec 7: also MAPPO runs, logs/skrl/mappo_full/<run>, same list as matrix_dec7.sh.) Each flies the exam flights (seed 0, 64 flights); at t = 10 s
# the payload becomes 2.2 kg (+57 %) or 0.7 kg (-50 %). This is where online plasticity should help.
#   sbatch --array=0-<2*N-1> jobs/jump_dec7.sh runs_dec7.txt     (same list file as matrix_dec7.sh)
# Task i -> line i / 2, new mass i % 2.  The .out log prints "payload mass 1.40 -> 2.20 kg" when the change happened.
# Then: python3 matrix_table.py --runs runs_dec7.txt  (adds the two 'jump' columns)

LIST=$1
mapfile -t LINES < <(grep -v '^\s*#' "$LIST" | grep -v '^\s*$')
AFTER=(2.2 0.7)
i=$SLURM_ARRAY_TASK_ID
read -r RUN HLR <<< "${LINES[$((i / 2))]}"
HLR=${HLR:-0.001}
M=${AFTER[$((i % 2))]}
[ -f "$RUN/theta.npy" ] || [ -d "$RUN/checkpoints" ] || { echo "task $i: no controller in '$RUN'"; exit 1; }
echo "task $i: $RUN, Hebbian lr $HLR, payload 1.4 -> $M kg at t = 10 s"

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_jump$i
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1

apptainer exec --nv \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONUNBUFFERED=1 \
  -B "$REPO":/workspace/project -B "$SKRL":/workspace/algos/skrl \
  -B $KIT/cache:/isaac-sim/kit/cache -B $KIT/data:/isaac-sim/kit/data -B $KIT/logs:/isaac-sim/kit/logs \
  "$SIF" \
  /bin/bash -c "
    export PYTHONPATH=/workspace/project/exts/MARL_mav_carry_ext:/workspace/algos/skrl:\$PYTHONPATH
    cd /workspace/project
    /workspace/isaaclab/_isaac_sim/python.sh scripts/hebbian/replay_hebbian.py --headless \
      --results_dir $RUN --which theta --num_envs 32 --n_episodes 2 --lr $HLR --mass_change_at 10 --mass_after $M
  "