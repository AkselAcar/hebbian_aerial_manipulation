#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --array=0-1
#SBATCH -J train_NOID
#SBATCH -o logs/%x_%A_%a.out

# Drone ID removed (Dec 4 meeting), separate experiment with the task FIXED (1.4 kg, nominal attachments):
# the observation has 42 values instead of 45 (the one-hot ID is not there at all), so the networks are
# rebuilt and trained FROM SCRATCH. Compare with E2_long (Hebbian) and G1b task 4 (MAPPO), same task with ID.
#   task 0 hebb_noid    E2_long recipe, 1100 generations (~65 h), 42 -> 15 -> 5
#   task 1 mappo_noid   Jack's network, 1.0M steps
E2=results/3263647_E2_long_omninxt     # best fixed-task Hebbian (1200 gens, no curriculum)
MASS="--mass_range 1.0 1.8"
RIM="--attach_slide 0.15 --com_margin 0.03"    # +-15 cm along the rim, CoM >= 3 cm inside the triangle
HEBB="scripts/hebbian/train_hebbian.py --headless --drone=omninxt --episode_steps=2000 --genome=w_abcd \
  --n_reps=8 --pop_size=256 --ori_weight_start=6 --obs_norm=z --hidden 15 --calm_weight=0 --hebb_decay=0.2 \
  --optimizer=openai_es --es_optimizer=adam --sigma0=0.05 --es_lr=0.01 --weight_decay=0.005 --lr=0.001 \
  --lr_schedule=cosine --lr_min_frac=0.1"
MAPPO="scripts/skrl/train_mappo_full.py --headless --num_envs=4096 --drone=omninxt --ori_weight=6 \
  --pos_weight=1.5 --calm_weight=0 --checkpoint_interval=100000"
latest() {   # latest <run folder pattern>: highest agent_<steps>.pt of the newest matching MAPPO run
  local run=$(ls -td logs/skrl/mappo_full/$1 2>/dev/null | head -1)
  local ck=$(ls $run/checkpoints/agent_*.pt 2>/dev/null | sed "s/.*agent_\([0-9]*\)\.pt$/\1 &/" | sort -n | tail -1 | cut -d" " -f2)
  [ -n "$ck" ] && echo "$ck" || echo "no checkpoint for $1"
}
cd $HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
case $SLURM_ARRAY_TASK_ID in
  0) CMD="$HEBB --remove_id --collision_off_gens=300 --collision_ramp_gens=200 --n_generations=1100 --lr_total_gens=1100 --tag=NOID_hebb_omninxt" ;;
  1) CMD="$MAPPO --remove_id --timesteps=1000000 --tag=NOID_mappo_omninxt" ;;
esac

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_${SLURM_JOB_NAME}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1
cd $REPO
echo "task ${SLURM_ARRAY_TASK_ID:-0}: $CMD"
[[ "$CMD" == *"no checkpoint"* ]] && exit 1

apptainer exec --nv \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONUNBUFFERED=1 \
  -B "$REPO":/workspace/project -B "$SKRL":/workspace/algos/skrl \
  -B $KIT/cache:/isaac-sim/kit/cache -B $KIT/data:/isaac-sim/kit/data -B $KIT/logs:/isaac-sim/kit/logs \
  "$SIF" \
  /bin/bash -c "
    export PYTHONPATH=/workspace/project/exts/MARL_mav_carry_ext:/workspace/algos/skrl:\$PYTHONPATH
    cd /workspace/project
    /workspace/isaaclab/_isaac_sim/python.sh $CMD
  "