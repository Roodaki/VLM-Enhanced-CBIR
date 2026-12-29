#!/usr/bin/env bash
# Every v2 run, in order of priority. Safe to stop and start at any time: finished runs are
# skipped and an interrupted run continues from its last checkpoint (see vlm_cbir/train.py).
# On Windows, start it with start_training.cmd.
export HF_HUB_OFFLINE=1  # CLIP is already on disk; a lost connection must not matter
BOTH="Corel-10K GHIM-10K"
MAIN="unicl infonce proxy classid shuffled"

# A failing command is tried three times, then the queue goes on with the next one.
T() {
  for attempt in 1 2 3; do
    python -u -m vlm_cbir.train "$@" && return
    code=$?
    if [ $code = 75 ]; then exit 75; fi  # another training holds the GPU
    echo "ATTEMPT $attempt FAILED (exit $code): $*"
    sleep 20
  done
  echo "GAVE UP: $*"
}
S() { T --dataset Corel-10K --objective unicl "$@"; }

echo "QUEUE_START $(date '+%F %T')"

# A. No training: is there anything to gain from captions, and from which field?
T --dataset $BOTH --objective zeroshot --caption both primary extended

# B. Do captions, labels or both drive the training gain? (seed 0)
T --dataset Corel-10K --objective $MAIN

# C. Is LoRA the right choice? Screening on Corel-10K, seed 0, judged on validation.
S --tag full_lr1e-5 --set tune=full lr=1e-5
S --tag full_lr3e-6 --set tune=full lr=3e-6
S --tag full_lr3e-5 --set tune=full lr=3e-5
S --tag lora_lr3e-4 --set lr=3e-4
S --tag lora_lr1e-3 --set lr=1e-3
S --tag proj_lr1e-3 --set tune=projection lr=1e-3
S --tag visionlora --set tune=lora_vision

# D. Which caption field matters for training?
T --dataset Corel-10K --objective unicl infonce --caption primary extended

# E. Remaining settings, one change at a time.
S --tag augment --set augment=true
S --tag accum1 --set grad_accum=1
S --tag scale100 --set init_scale=4.605
S --tag rank4 --set lora_rank=4
S --tag rank32 --set lora_rank=32
S --tag mlp --set lora_mlp=true
S --tag nodropout --set lora_dropout=0

# F, G. Second dataset, then more seeds for B and D.
for s in 0 1 2; do
  T --dataset $BOTH --objective $MAIN --seed $s
  T --dataset $BOTH --objective unicl infonce --caption primary extended --seed $s
done
echo QUEUE_DONE
