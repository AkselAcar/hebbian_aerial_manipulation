#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -J ood_dec10
#SBATCH -o logs/%x_%A_%a.out

# Attachments moved beyond the training range (trained at +-15 cm, tested at +-20 and +-25 cm), and the static
# baseline S1 (same recipe as E2_long, weights only, no plasticity). Same 64 flights (seed 0) as the robustness matrix.
# Conditions (attachment slide along the rim [m], payload [kg]); a condition already replayed for a run is skipped:
#   0 1.4 | 0 1.0 | 0 1.8 | 0.15 1.4 | 0.15 1.8 | 0.2 1.4 | 0.25 1.4
#   sbatch --array=0-<N-1> jobs/eval/attachments_beyond_range.sh runs_dec10.txt
# Then: python3 analysis/matrix_table.py --runs runs_dec10.txt --out matrix_dec10

LIST=$1
mapfile -t RUNS < <(grep -v '^\s*#' "$LIST" | grep -v '^\s*$')
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
[ -f "$RUN/theta.npy" ] || [ -d "$RUN/checkpoints" ] || { echo "task $SLURM_ARRAY_TASK_ID: '$RUN' is neither a Hebbian nor a MAPPO run"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: matrix of $RUN"

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_matrix$SLURM_ARRAY_TASK_ID
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1

apptainer exec --nv \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONUNBUFFERED=1 \
  -B "$REPO":/workspace/project -B "$SKRL":/workspace/algos/skrl \
  -B $KIT/cache:/isaac-sim/kit/cache -B $KIT/data:/isaac-sim/kit/data -B $KIT/logs:/isaac-sim/kit/logs \
  "$SIF" \
  /bin/bash -c "
    export PYTHONPATH=/workspace/project/exts/MARL_mav_carry_ext:/workspace/algos/skrl:\$PYTHONPATH
    cd /workspace/project
    for COND in '0 1.4' '0 1.0' '0 1.8' '0.15 1.4' '0.15 1.8' '0.2 1.4' '0.25 1.4'; do
      set -- \$COND
      if [ \$1 = 0 ]; then PAT=\"_m\$2_\"; else PAT=\"_slide\$1_m\$2_\"; fi
      DONE=\$(ls -d $RUN/replay_* 2>/dev/null | grep -F \"\$PAT\" | grep -v -E 'mjump|heblr|goalatstart|freeze|signal|zero_action' | { [ \$1 = 0 ] && grep -v _slide || cat; } | head -1)
      if [ -n \"\$DONE\" ] && ls \$DONE/ep*.npz >/dev/null 2>&1; then echo \"=== skip \$COND (have \$DONE)\"; continue; fi
      echo \"=== condition: attachments +-\$1 m, payload \$2 kg\"
      /workspace/isaaclab/_isaac_sim/python.sh scripts/hebbian/replay_hebbian.py --headless \
        --results_dir $RUN --which theta --num_envs 32 --n_episodes 2 --lr 0.001 \
        --attach_slide \$1 --com_margin 0.03 --payload_mass \$2 || echo \"FAILED: \$COND\"
    done
  "