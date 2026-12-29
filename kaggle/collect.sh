#!/usr/bin/env bash
# Wait for the pilot runs on Kaggle, download the replies and score the prompts.
# Kaggle keeps the results, so this can be stopped and started again at any time.
export PYTHONUTF8=1
K=.venv/kaggle/Scripts/kaggle
USER_NAME=${KAGGLE_USER:?set KAGGLE_USER to your Kaggle user name}
folders=()
for run in "$@"; do
  while true; do
    status=$($K kernels status "$USER_NAME/$run" 2>&1 | tail -1)
    if echo "$status" | grep -qiE 'complete|error"|cancel'; then break; fi  # anything else, a lost connection too: wait
    sleep 60
  done
  echo "$status"
  until $K kernels output "$USER_NAME/$run" -p "output/kaggle/replies_$run" -o -q; do sleep 60; done
  folders+=("output/kaggle/replies_$run")
done
CUDA_VISIBLE_DEVICES=-1 python kaggle/score_prompts.py output/kaggle/pilot_prompts_index.json "${folders[@]}"
