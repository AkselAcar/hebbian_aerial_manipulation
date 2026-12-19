#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J mass_replays
#SBATCH -o logs/%x_%A_%a.out

# Out-of-distribution test: payload mass. Every controller was trained with 1.4 kg only.
# Each controller flies the exam flights (seed 0, 64 flights) at 0.7 / 1.0 / 1.4 / 1.8 / 2.2 kg.
#   sbatch --array=0-<5*N-1> jobs/archive/mass_replays.sh mass_runs.txt
# mass_runs.txt: one controller per line: "<results folder> <Hebbian lr>"
#   lr 0.001 = as trained; lr 0 = plasticity switched off (an ablation, not a fair baseline).
# Task i -> line i / 5, mass i % 5.  Then: python3 analysis/archive/plot_mass_sweep.py --replays results/*/replay_*_m* --out mass_sweep

LIST=$1
mapfile -t LINES < <(grep -v '^\s*#' "$LIST" | grep -v '^\s*$')
MASSES=(0.7 1.0 1.4 1.8 2.2)
i=$SLURM_ARRAY_TASK_ID
read -r RUN HLR <<< "${LINES[$((i / 5))]}"
HLR=${HLR:-0.001}
M=${MASSES[$((i % 5))]}
[ -f "$RUN/theta.npy" ] || { echo "task $i: no theta.npy in '$RUN'"; exit 1; }
echo "task $i: $RUN, Hebbian lr $HLR, payload $M kg"

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_mass$i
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
      --results_dir $RUN --which theta --num_envs 32 --n_episodes 2 --lr $HLR --payload_mass $M
  "