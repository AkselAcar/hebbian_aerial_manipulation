#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --array=0-2
#SBATCH -J train_B41
#SBATCH -o logs/%x_%A_%a.out

# Block updates 4:1 (suggested by Fuda): the plain runs may have collapsed to a static controller (evolution improves
# the start weights and leaves the rule unused). Here the generations alternate: 3 where only A, B, C, D are
# perturbed and updated, then 1 where the whole genome is (--block_updates 3 1): the rule is updated in every
# generation, the start weights in every 4th = 4 rule updates for 1 W update. Fixed task (1.4 kg,
# nominal attachments), same recipe as E2_long / NOID_hebb otherwise.
#   task 0 B41_hebb          from scratch, with ID, 1100 generations (~65 h)   compare with E2_long
#   task 1 B41_hebb_noid     from scratch, no ID,   1100 generations (~65 h)   compare with NOID_hebb
#   task 2 B41_FT_hebb       from E2_long, with ID, 400 generations (~25 h)    can the rule improve a trained controller?
#   sbatch --array=0-2 jobs/train/B41_block_updates.sh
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
B41="$HEBB --block_updates 3 1"
SCRATCH="--collision_off_gens=300 --collision_ramp_gens=200 --n_generations=1100 --lr_total_gens=1100"
case $SLURM_ARRAY_TASK_ID in
  0) CMD="$B41 $SCRATCH --tag=B41_hebb_omninxt" ;;
  1) CMD="$B41 $SCRATCH --remove_id --tag=B41_hebb_noid_omninxt" ;;
  2) CMD="$B41 --init_from=$E2/theta.npy --n_generations=400 --lr_total_gens=400 --tag=B41_FT_hebb_omninxt" ;;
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