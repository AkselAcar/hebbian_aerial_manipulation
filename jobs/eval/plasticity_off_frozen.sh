#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -J collapse_dec13
#SBATCH -o logs/%x_%A_%a.out

# Collapse check: does the Hebbian controller adapt, or does it behave like a static one?
# Same 64 flights (seed 0) as the matrix, 1.4 kg, nominal attachments and attachments moved +-15 cm, flown 3 ways:
#   plastic (as trained; the weight changes of every drone are recorded once per second)
#   rule off (Hebbian learning rate 0 from the start)   |   frozen at 5 s (plasticity on for 5 s, then off)
#   sbatch --array=0-<N-1> jobs/eval/plasticity_off_frozen.sh runs_collapse.txt        (Hebbian runs only)
# Then: python3 analysis/collapse_check.py --runs runs_collapse.txt

LIST=$1
mapfile -t RUNS < <(grep -v '^\s*#' "$LIST" | grep -v '^\s*$')
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
[ -f "$RUN/theta.npy" ] || [ -d "$RUN/checkpoints" ] || { echo "task $SLURM_ARRAY_TASK_ID: '$RUN' is neither a Hebbian nor a MAPPO run"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: collapse check, $RUN"
[ -f "$RUN/theta.npy" ] || { echo "not a Hebbian run"; exit 1; }

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_collapse$SLURM_ARRAY_TASK_ID
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1

apptainer exec --nv \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONUNBUFFERED=1 \
  -B "$REPO":/workspace/project -B "$SKRL":/workspace/algos/skrl \
  -B $KIT/cache:/isaac-sim/kit/cache -B $KIT/data:/isaac-sim/kit/data -B $KIT/logs:/isaac-sim/kit/logs \
  "$SIF" \
  /bin/bash -c "
    export PYTHONPATH=/workspace/project/exts/MARL_mav_carry_ext:/workspace/algos/skrl:\$PYTHONPATH
    cd /workspace/project
    for SLIDE in 0 0.15; do
      for VAR in '--record_dw 1' '--lr 0' '--freeze_after 5'; do
        echo \"=== attachments +-\$SLIDE m, \$VAR\"
        /workspace/isaaclab/_isaac_sim/python.sh scripts/hebbian/replay_hebbian.py --headless \
          --results_dir $RUN --which theta --num_envs 32 --n_episodes 2 --attach_slide \$SLIDE --com_margin 0.03 \
          --payload_mass 1.4 \$VAR || echo \"FAILED: \$SLIDE \$VAR\"
      done
    done
  "