#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -J fail_dec11
#SBATCH -o logs/%x_%A_%a.out

# Drone failure (Jack's setup): at t = 5 s one drone's thrust and rotor torque go to 0; early terminations
# are off, so every flight lasts the full 20 s (the failed drone ends up hanging under the load or on the ground).
# Same 64 flights (seed 0) for every controller, nominal attachments, 1.4 kg. Per controller:
#   drone 1 fails (one of the two front drones, as in Jack's paper) | drone 3 fails (the lone back drone)
#   Hebbian runs also: plasticity frozen at 4.9 s, then the failure at 5 s (does the response to the failure come
#   from the weights changing?). Not for static networks.
#   sbatch --array=0-<N-1> jobs/eval/drone_failure.sh runs_fail.txt
# Then: python3 analysis/fail_summary.py --runs runs_fail.txt --out fail_dec11

LIST=$1
mapfile -t RUNS < <(grep -v '^\s*#' "$LIST" | grep -v '^\s*$')
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
[ -f "$RUN/theta.npy" ] || [ -d "$RUN/checkpoints" ] || { echo "task $SLURM_ARRAY_TASK_ID: '$RUN' is neither a Hebbian nor a MAPPO run"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: drone failure, $RUN"
PLASTIC=0
[ -f "$RUN/theta.npy" ] && ! grep -q -E '"genome": *"w"' "$RUN/train_args.json" 2>/dev/null && PLASTIC=1
CASES="'0 -1' '2 -1'"
[ $PLASTIC = 1 ] && CASES="$CASES '0 4.9' '2 4.9'"

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_fail$SLURM_ARRAY_TASK_ID
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1

apptainer exec --nv \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONUNBUFFERED=1 \
  -B "$REPO":/workspace/project -B "$SKRL":/workspace/algos/skrl \
  -B $KIT/cache:/isaac-sim/kit/cache -B $KIT/data:/isaac-sim/kit/data -B $KIT/logs:/isaac-sim/kit/logs \
  "$SIF" \
  /bin/bash -c "
    export PYTHONPATH=/workspace/project/exts/MARL_mav_carry_ext:/workspace/algos/skrl:\$PYTHONPATH
    cd /workspace/project
    for C in $CASES; do
      set -- \$C
      echo \"=== drone \$1 fails at 5 s, plasticity frozen at: \$2\"
      /workspace/isaaclab/_isaac_sim/python.sh scripts/hebbian/replay_hebbian.py --headless \
        --results_dir $RUN --which theta --num_envs 32 --n_episodes 2 --lr 0.001 --attach_slide 0 \
        --fail_drone \$1 --fail_at 5 --freeze_after \$2 || echo \"FAILED: \$C\"
    done
  "