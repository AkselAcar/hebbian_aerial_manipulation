#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH -J smoke_dec4
#SBATCH -o logs/%x_%j.out

# Smoke test for the Dec 4 runs (all steps must pass; the training jobs are submitted with
# --dependency=afterok:<this job>):
#   1-2. rebuild the OmniNxt flycrane with sliding attachments (limits reach the whole rim) and check that the
#        drive holds attachments drawn along the rim (< 5 mm)
#   3. Hebbian without the drone ID (42 inputs), 2 tiny generations from scratch
#   4. Hebbian fine-tuned from E2_long with mass + rim attachments, 2 tiny generations
#   5. MAPPO (Jack's network) without the drone ID, 256 steps
#   6. replay of the step-3 run (42-input network)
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
AMR=exts/MARL_mav_carry_ext/MARL_mav_carry_ext/assets/data/AMR
rm -rf "$AMR/flycrane_omninxt_slide"
TINY="--pop_size=8 --n_reps=1 --n_generations=2 --episode_steps=300"
CMD="dummy"
REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_smoke_dec4
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1
apptainer exec --nv \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONUNBUFFERED=1 \
  -B "$REPO":/workspace/project -B "$SKRL":/workspace/algos/skrl \
  -B $KIT/cache:/isaac-sim/kit/cache -B $KIT/data:/isaac-sim/kit/data -B $KIT/logs:/isaac-sim/kit/logs \
  "$SIF" \
  /bin/bash -c "
    set -e
    export PYTHONPATH=/workspace/project/exts/MARL_mav_carry_ext:/workspace/algos/skrl:\$PYTHONPATH
    PY=/workspace/isaaclab/_isaac_sim/python.sh
    cd /workspace/project
    \$PY scripts/assets/build_flycrane_asset.py --drone omninxt --slide
    \$PY /workspace/isaaclab/scripts/tools/convert_urdf.py --headless $AMR/flycrane_rod_data/flycrane_omninxt_slide.urdf \
      $AMR/flycrane_omninxt_slide --joint-stiffness 0.0 --joint-damping 0.0 --joint-target-type position
    test -f $AMR/flycrane_omninxt_slide/flycrane_omninxt_slide/flycrane_omninxt_slide.usda
    echo '=== step 1 done (USD built)'
    \$PY scripts/assets/check_slide.py --headless --drone omninxt --attach_slide 0.15 --num_envs 8 | tee /tmp/check_slide_dec4.txt
    grep -q 'CHECK PASSED' /tmp/check_slide_dec4.txt
    echo '=== step 2 done (rim attachments held)'
    \$PY $HEBB --remove_id $TINY --tag=smoke_noid
    echo '=== step 3 done (Hebbian, no ID)'
    \$PY $HEBB --init_from=$E2/theta.npy $MASS $RIM $TINY --tag=smoke_ft
    echo '=== step 4 done (Hebbian fine-tune, mass + rim)'
    \$PY $MAPPO --remove_id --num_envs=64 --timesteps=256 --checkpoint_interval=256 --tag=smoke_noid
    echo '=== step 5 done (MAPPO, no ID)'
    \$PY scripts/hebbian/replay_hebbian.py --headless --results_dir results/${SLURM_JOB_ID}_smoke_noid \
      --num_envs 8 --n_episodes 1 --episode_steps 300 --lr 0.001
    echo '=== step 6 done (replay, 42 inputs)'
    echo 'SMOKE PASSED'
  "