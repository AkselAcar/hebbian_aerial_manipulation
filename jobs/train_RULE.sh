#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=40:00:00
#SBATCH --array=0-1
#SBATCH -J train_RULE
#SBATCH -o logs/%x_%A_%a.out

# Rule-only evolution on top of a good static controller (Aksel's idea, Dec 16). The start weights are those of
# S1 (static network evolved on the nominal task: 0.11 m / 4 deg, 100 % success) and are NOT evolved; only
# A, B, C, D are, starting at 0 (generation 0 flies exactly S1). So any gain has to come from the plasticity.
#   task 0 RULE_S1_rim      trained with attachments moved +-15 cm: is a rule that adapts to the setup found?
#   task 1 RULE_S1_nominal  control: same, trained on the nominal setup only
#   sbatch jobs/train_RULE.sh        (500 generations, ~31 h each)
# Compare with S1 (= the same controller with the rule off) on nominal and moved attachments.

cd $HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
S1=$(ls -d results/*_S1_static_g1200_omninxt | tail -1)   # static network, nominal task
[ -f "$S1/theta.npy" ] || { echo 'S1_static_g1200 not found'; exit 1; }
echo "start weights from $S1"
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
RULE="$HEBB --fixed_w_from=$S1 --n_generations=500 --lr_total_gens=500"
case $SLURM_ARRAY_TASK_ID in
  0) CMD="$RULE $RIM --tag=RULE_S1_rim_omninxt" ;;
  1) CMD="$RULE --tag=RULE_S1_nominal_omninxt" ;;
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