#!/bin/bash
# Status of the Dec 4 batch + the list of controllers for the robustness matrix (runs on the login/vscode node,
# no GPU needed). Run from the project folder:   bash jobs/eval/list_controllers.sh
cd $HOME/lis_semester_project/MARL_cooperative_aerial_manipulation_ext

echo "=== jobs since Dec 1 (state, time, exit code)"
sacct -u $USER -S 2026-12-01 -X --format=JobID%14,JobName%16,State%12,Elapsed,ExitCode | grep -v -E "vscode|interact"

echo; echo "=== last line of each training log (errors / time limit)"
for f in $(ls -t logs/train_FT_*.out logs/train_NOID_*.out logs/train_G1b_*.out logs/smoke_dec4_*.out 2>/dev/null); do
  printf "%-40s %s\n" "$(basename $f)" "$(grep -E 'Error|error:|CANCELLED|TIME LIMIT|SMOKE PASSED|Traceback' $f | tail -1 | cut -c1-110)"
done

newest() { ls -td $1 2>/dev/null | head -1; }
echo; echo "=== controllers found (-> runs_dec7.txt)"
: > runs_dec7.txt
for pat in results/3263647_E2_long_omninxt \
           "results/*_FT_hebb_mass_omninxt" "results/*_FT_hebb_rim_omninxt" "results/*_FT_hebb_mass_rim_omninxt" \
           "results/*_G1_hebb_mass_omninxt" "results/*_NOID_hebb_omninxt" \
           "logs/skrl/mappo_full/*_G1_mappo_fixed_omninxt_resumed" \
           "logs/skrl/mappo_full/*_FT_mappo_mass_omninxt" "logs/skrl/mappo_full/*_FT_mappo_rim_omninxt" \
           "logs/skrl/mappo_full/*_FT_mappo_mass_rim_omninxt" \
           "logs/skrl/mappo_full/*_G1_mappo_mass_omninxt_resumed" "logs/skrl/mappo_full/*_NOID_mappo_omninxt"; do
  r=$(newest "$pat")
  if [ -z "$r" ]; then echo "  missing: $pat"; continue; fi
  if [ -f "$r/theta.npy" ]; then
    g=$(ls $r/theta_hist 2>/dev/null | tail -1)
    echo "  $r   (Hebbian, last saved centre: ${g:-?})"; echo "$r" >> runs_dec7.txt
  elif ls $r/checkpoints/agent_*.pt >/dev/null 2>&1; then
    ck=$(ls $r/checkpoints/agent_*.pt | sed "s/.*agent_\([0-9]*\)\.pt$/\1/" | sort -n | tail -1)
    echo "  $r   (MAPPO, last checkpoint: $ck steps)"; echo "$r" >> runs_dec7.txt
  else
    echo "  $r   (no theta.npy / checkpoint: skipped)"
  fi
done
echo "$(wc -l < runs_dec7.txt) controllers in runs_dec7.txt"