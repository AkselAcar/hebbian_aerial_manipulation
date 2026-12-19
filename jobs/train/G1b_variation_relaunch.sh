#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --array=0-6
#SBATCH -J train_G1b
#SBATCH -o logs/%x_%A_%a.out

# Step G1b: relaunch of G1 (3271720 stopped after ~15 h: home disk quota full).
# Same 7 runs as jobs/train/G1_variation_from_scratch.sh, all on the OmniNxt, reward pos 1.5 / ori 6 / calm 0:
#   Hebbian (tasks 0, 1, 5): restarted from scratch (an ES run cannot be resumed exactly, and they must match
#     E2_long's recipe): 0 mass | 1 mass + attachments | 5 attachments only
#   MAPPO, Jack's network (tasks 2, 3, 4, 6): continued from their last G1 checkpoint (network, optimizer and
#     input statistics restored) up to 1.0M steps in total, checkpoints every 100k:
#     2 mass | 3 mass + attachments | 4 fixed | 6 attachments only
#   sbatch jobs/train/G1b_variation_relaunch.sh

i=$SLURM_ARRAY_TASK_ID
MASS="--mass_range 1.0 1.8"
SLIDE="--attach_slide 0.15 --com_margin 0.03"
HEBB="scripts/hebbian/train_hebbian.py --headless --drone=omninxt --episode_steps=2000 --genome=w_abcd \
  --n_reps=8 --pop_size=256 --ori_weight_start=6 --obs_norm=z --hidden 15 --calm_weight=0 --hebb_decay=0.2 \
  --collision_off_gens=300 --collision_ramp_gens=200 --optimizer=openai_es --es_optimizer=adam --sigma0=0.05 \
  --es_lr=0.01 --weight_decay=0.005 --lr=0.001 --lr_schedule=cosine --lr_min_frac=0.1 \
  --n_generations=1100 --lr_total_gens=1100"
MAPPO="scripts/skrl/train_mappo_full.py --headless --num_envs=4096 --drone=omninxt --ori_weight=6 \
  --pos_weight=1.5 --calm_weight=0 --checkpoint_interval=100000"
TOTAL=1000000
resume() {   # resume <tag>: newest G1 run folder of that tag, its highest checkpoint, the steps left
  local run=$(ls -td logs/skrl/mappo_full/*_$1 2>/dev/null | head -1)
  local ck=$(ls $run/checkpoints/agent_*.pt 2>/dev/null | sed 's/.*agent_\([0-9]*\)\.pt$/\1 &/' | sort -n | tail -1)
  [ -n "$ck" ] || { echo "no checkpoint for $1"; exit 1; }
  local done=${ck%% *}
  echo "--checkpoint ${ck#* } --timesteps=$((TOTAL - done))"
}
cd $HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
case $i in
  0) CMD="$HEBB $MASS --tag=G1_hebb_mass_omninxt" ;;
  1) CMD="$HEBB $MASS $SLIDE --tag=G1_hebb_mass_slide_omninxt" ;;
  2) CMD="$MAPPO $MASS $(resume G1_mappo_mass_omninxt) --tag=G1_mappo_mass_omninxt_resumed" ;;
  3) CMD="$MAPPO $MASS $SLIDE $(resume G1_mappo_mass_slide_omninxt) --tag=G1_mappo_mass_slide_omninxt_resumed" ;;
  4) CMD="$MAPPO $(resume G1_mappo_fixed_omninxt) --tag=G1_mappo_fixed_omninxt_resumed" ;;
  5) CMD="$HEBB $SLIDE --tag=G1_hebb_slide_omninxt" ;;
  6) CMD="$MAPPO $SLIDE $(resume G1_mappo_slide_omninxt) --tag=G1_mappo_slide_omninxt_resumed" ;;
esac
echo "task $i: $CMD"
[[ "$CMD" == *"no checkpoint"* ]] && exit 1

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_G1b_$i
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1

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