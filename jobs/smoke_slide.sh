#!/bin/bash -l
#SBATCH -A master
#SBATCH --qos=normal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH -J smoke_slide
#SBATCH -o logs/%x_%j.out

# Smoke test for the meeting of Nov 27: random cable attachment points (sliding joints) + payload-mass
# randomisation, for both Hebbian and MAPPO (Jack's network). Exits with an error if any step fails, so
# jobs submitted with --dependency=afterok:<this job> only start if everything works.
#   1. build the OmniNxt flycrane with sliding attachments (flycrane_omninxt_slide)
#   2. check_slide.py: drawn offsets are held by the drive (< 5 mm), CoM inside the attachment triangle
#   3. train_hebbian.py, 2 tiny generations with --attach_slide 0.15 --mass_range 1.0 1.8
#   4. train_mappo_full.py (Jack's network, history 3), 256 steps with the same options
#   5. replay_hebbian.py of E2_long with random attachments (new USD, controller trained without them)

REPO=$HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext
SKRL=$HOME/lis_semester_project/skrl
SIF=$HOME/containers/isaaclab_3.0.0-beta2.sif
KIT=/scratch/izar/$USER/kit_smoke_slide
mkdir -p $KIT/cache $KIT/data $KIT/logs || exit 1
AMR=exts/MARL_mav_carry_ext/MARL_mav_carry_ext/assets/data/AMR
rm -rf "$REPO/$AMR/flycrane_omninxt_slide"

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
    \$PY scripts/assets/check_slide.py --headless --drone omninxt --attach_slide 0.15 --num_envs 8 | tee /tmp/check_slide.txt
    grep -q 'CHECK PASSED' /tmp/check_slide.txt
    echo '=== step 2 done (attachments held)'
    \$PY scripts/hebbian/train_hebbian.py --headless --drone=omninxt --attach_slide 0.15 --mass_range 1.0 1.8 \
      --pop_size=8 --n_reps=1 --n_generations=2 --episode_steps=300 --obs_norm=z --hidden 15 --ori_weight_start=6 \
      --calm_weight=0 --hebb_decay=0.2 --genome=w_abcd --optimizer=openai_es --es_optimizer=adam --sigma0=0.05 \
      --es_lr=0.01 --weight_decay=0.005 --lr=0.001 --tag=smoke_slide
    echo '=== step 3 done (Hebbian training)'
    \$PY scripts/skrl/train_mappo_full.py --headless --num_envs=64 --drone=omninxt --attach_slide 0.15 \
      --mass_range 1.0 1.8 --timesteps=256 --checkpoint_interval=256 --tag=smoke_slide
    echo '=== step 4 done (MAPPO, Jack network)'
    \$PY scripts/hebbian/replay_hebbian.py --headless --results_dir results/3263647_E2_long_omninxt \
      --attach_slide 0.15 --num_envs 8 --n_episodes 1 --episode_steps 300 --lr 0.001
    echo '=== step 5 done (replay with random attachments)'
    echo 'SMOKE PASSED'
  "