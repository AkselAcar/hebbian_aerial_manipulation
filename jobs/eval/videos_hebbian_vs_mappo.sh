#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-8
#SBATCH -J video_dec8
#SBATCH -o logs/%x_%A_%a.out

# Videos, Hebbian vs MAPPO, same scenarios (seed 0, one swarm, 3 episodes: the same starts, goals, attachment
# draws and masses for every controller, so the videos can be compared side by side):
#   controllers: E2_long (Hebbian, fixed task) | G1_mappo_fixed (MAPPO, fixed task) | NOID_mappo (MAPPO, no ID)
#   conditions:  nominal | rim attachments (+-15 cm) | payload 1.4 -> 2.2 kg at t = 10 s
#   task = 3 * controller + condition
#   sbatch jobs/eval/videos_hebbian_vs_mappo.sh
# Output: <run>/replay_<label>_<stamp>/ep<k>_env0_*.mp4 ; list them with
#   ls -d results/*/replay_*_20261208_* logs/skrl/mappo_full/*/replay_*_20261208_*  (or today's date)

cd $HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
pick() { grep -E "$1" runs_dec7.txt | head -1; }
RUNS=("$(pick 'E2_long_omninxt$')" "$(pick 'G1_mappo_fixed_omninxt_resumed$')" "$(pick 'NOID_mappo_omninxt$')")
CONDS=("--attach_slide 0" "--attach_slide 0.15 --com_margin 0.03" "--attach_slide 0 --mass_change_at 10 --mass_after 2.2")
i=$SLURM_ARRAY_TASK_ID
RUN=${RUNS[$((i / 3))]}
COND=${CONDS[$((i % 3))]}
[ -n "$RUN" ] || { echo "task $i: controller not found in runs_dec7.txt"; exit 1; }
echo "task $i: $RUN | $COND"

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_video$i
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1

apptainer exec --nv \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONUNBUFFERED=1 \
  -B "$REPO":/workspace/project -B "$SKRL":/workspace/algos/skrl \
  -B $KIT/cache:/isaac-sim/kit/cache -B $KIT/data:/isaac-sim/kit/data -B $KIT/logs:/isaac-sim/kit/logs \
  "$SIF" \
  /bin/bash -c "
    export PYTHONPATH=/workspace/project/exts/MARL_mav_carry_ext:/workspace/algos/skrl:\$PYTHONPATH
    cd /workspace/project
    /workspace/isaaclab/_isaac_sim/python.sh scripts/hebbian/replay_hebbian.py \
      --results_dir $RUN --which theta --lr 0.001 --num_envs 1 --n_episodes 3 --video --viz newton $COND
  "