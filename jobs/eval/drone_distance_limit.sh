#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -J dc_dec15
#SBATCH -o logs/%x_%A_%a.out

# Drone-distance limit: the same 64 flights, with the "drones too close" limit lowered from 0.6 m (a safety distance) to 0.3 m
# (about one drone width, so close to a real collision). Most crashes of the evolved controllers with moved
# attachments are this limit; here we see what happens when only near-contact ends a flight.
# Conditions: nominal and attachments moved 15 / 20 / 25 cm, payload 1.4 kg.
#   sbatch --array=0-<N-1> jobs/eval/drone_distance_limit.sh runs_dc.txt
# Then: python3 analysis/matrix_table.py --runs runs_dc.txt --only _dc0.3 --out matrix_dc03
#       python3 analysis/crash_reasons.py --runs runs_dc.txt --only _dc0.3 --out crash_dc03

LIST=$1
mapfile -t RUNS < <(grep -v '^\s*#' "$LIST" | grep -v '^\s*$')
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
[ -f "$RUN/theta.npy" ] || [ -d "$RUN/checkpoints" ] || { echo "task $SLURM_ARRAY_TASK_ID: '$RUN' is neither a Hebbian nor a MAPPO run"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: drone distance 0.3 m, $RUN"

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_dc$SLURM_ARRAY_TASK_ID
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1

apptainer exec --nv \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONUNBUFFERED=1 \
  -B "$REPO":/workspace/project -B "$SKRL":/workspace/algos/skrl \
  -B $KIT/cache:/isaac-sim/kit/cache -B $KIT/data:/isaac-sim/kit/data -B $KIT/logs:/isaac-sim/kit/logs \
  "$SIF" \
  /bin/bash -c "
    export PYTHONPATH=/workspace/project/exts/MARL_mav_carry_ext:/workspace/algos/skrl:\$PYTHONPATH
    cd /workspace/project
    for SLIDE in 0 0.15 0.2 0.25; do
      echo \"=== attachments +-\$SLIDE m, drone distance limit 0.3 m\"
      /workspace/isaaclab/_isaac_sim/python.sh scripts/hebbian/replay_hebbian.py --headless \
        --results_dir $RUN --which theta --num_envs 32 --n_episodes 2 --lr 0.001 \
        --attach_slide \$SLIDE --com_margin 0.03 --payload_mass 1.4 --drone_collision_dist 0.3 || echo \"FAILED: \$SLIDE\"
    done
  "