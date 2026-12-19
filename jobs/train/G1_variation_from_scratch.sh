#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --array=0-6
#SBATCH -J train_G1
#SBATCH -o logs/%x_%A_%a.out

# Step G1 (meeting of Nov 27): Hebbian and MAPPO trained under the SAME conditions, each with its own
# architecture (Hebbian: E2_long recipe, 45 -> 15 -> 5 plastic; MAPPO: Jack's network, history 3).
# All on the OmniNxt, reward pos 1.5 / ori 6 / calm 0.
#   task 0 hebb_mass         payload mass 1.0-1.8 kg, new at every reset
#   task 1 hebb_mass_slide   + random cable attachment points (+-0.15 m, CoM >= 3 cm inside the triangle)
#   task 2 mappo_mass        as task 0, MAPPO
#   task 3 mappo_mass_slide  as task 1, MAPPO
#   task 4 mappo_fixed       fixed 1.4 kg, fixed attachments: MAPPO's partner of E2_long (same conditions)
#   task 5 hebb_slide        random attachment points only (fixed 1.4 kg): the attachment effect alone
#   task 6 mappo_slide       as task 5, MAPPO
# Submit after the smoke test:  sbatch --dependency=afterok:<smoke job id> jobs/train/G1_variation_from_scratch.sh
# Hebbian: 1100 generations (~65-70 h). MAPPO: 1.2M steps (~70 h at the speed of the earlier runs).

i=$SLURM_ARRAY_TASK_ID
MASS="--mass_range 1.0 1.8"
SLIDE="--attach_slide 0.15 --com_margin 0.03"
HEBB="scripts/hebbian/train_hebbian.py --headless --drone=omninxt --episode_steps=2000 --genome=w_abcd \
  --n_reps=8 --pop_size=256 --ori_weight_start=6 --obs_norm=z --hidden 15 --calm_weight=0 --hebb_decay=0.2 \
  --collision_off_gens=300 --collision_ramp_gens=200 --optimizer=openai_es --es_optimizer=adam --sigma0=0.05 \
  --es_lr=0.01 --weight_decay=0.005 --lr=0.001 --lr_schedule=cosine --lr_min_frac=0.1 \
  --n_generations=1100 --lr_total_gens=1100"
MAPPO="scripts/skrl/train_mappo_full.py --headless --num_envs=4096 --drone=omninxt --ori_weight=6 \
  --pos_weight=1.5 --calm_weight=0 --timesteps=1200000 --checkpoint_interval=25000"
case $i in
  0) CMD="$HEBB $MASS --tag=G1_hebb_mass_omninxt" ;;
  1) CMD="$HEBB $MASS $SLIDE --tag=G1_hebb_mass_slide_omninxt" ;;
  2) CMD="$MAPPO $MASS --tag=G1_mappo_mass_omninxt" ;;
  3) CMD="$MAPPO $MASS $SLIDE --tag=G1_mappo_mass_slide_omninxt" ;;
  4) CMD="$MAPPO --tag=G1_mappo_fixed_omninxt" ;;
  5) CMD="$HEBB $SLIDE --tag=G1_hebb_slide_omninxt" ;;
  6) CMD="$MAPPO $SLIDE --tag=G1_mappo_slide_omninxt" ;;
esac
echo "task $i: $CMD"

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_G1_$i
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
