#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J exam_replays
#SBATCH -o logs/%x_%A_%a.out

# The exam for a list of controllers: same 64 flights (seed 0, 32 swarms x 2 episodes), normal task, 1.4 kg.
#   sbatch --array=0-<N-1> jobs/eval/nominal_exam.sh runs.txt
# runs.txt: one results folder per line (e.g. results/3263598_E2_long_omninxt); blank lines and # ignored.
# Then: python3 analysis/plot_exam.py / diagnose_replay.py on each run's newest replay_theta_* folder.

LIST=$1
mapfile -t RUNS < <(grep -v '^\s*#' "$LIST" | grep -v '^\s*$')
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
[ -f "$RUN/theta.npy" ] || { echo "task $SLURM_ARRAY_TASK_ID: no theta.npy in '$RUN'"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: exam of $RUN"

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_exam$SLURM_ARRAY_TASK_ID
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
      --results_dir $RUN --which theta --num_envs 32 --n_episodes 2 --lr 0.001
  "