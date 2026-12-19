#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=40:00:00
#SBATCH --array=0-1
#SBATCH -J train_FTN
#SBATCH -o logs/%x_%A_%a.out

# No-ID Hebbian fine-tuned on moved attachments. NOID_hebb was trained on one fixed geometry and loses
# survival when the attachments move (100 -> 78 %). Is that because it never saw other geometries, or because the
# rule is not optimised enough (Fuda)? Start from NOID_hebb, 400 generations with attachments moved +-15 cm:
#   task 0 FT_noid_hebb_rim       plain updates (whole genome every generation)
#   task 1 FT_noid_hebb_rim_b31   block updates 3:1 (rule every generation, start weights every 4th)
#   sbatch jobs/train/FT_finetune_hebbian_no_id.sh
# Compare with NOID_hebb (fixed task), B41_hebb_noid (fixed task, block updates) and FT_noid_mappo_rim.

cd $HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
NOID=$(ls -d results/*_NOID_hebb_omninxt | while read r; do [ -f $r/theta.npy ] && echo $r; done | tail -1)   # no-ID Hebbian, fixed task
[ -n "$NOID" ] || { echo 'NOID_hebb run with theta.npy not found'; exit 1; }
echo "fine-tuning from $NOID"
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
FT="$HEBB --remove_id --init_from=$NOID/theta.npy --n_generations=400 --lr_total_gens=400 $RIM"
case $SLURM_ARRAY_TASK_ID in
  0) CMD="$FT --tag=FT_noid_hebb_rim_omninxt" ;;
  1) CMD="$FT --block_updates 3 1 --tag=FT_noid_hebb_rim_b31_omninxt" ;;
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