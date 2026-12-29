#!/usr/bin/env bash
# Every v2 run, in order of priority. Finished runs are skipped, so this can be restarted.
set -e
T="python -u -m vlm_cbir.train"
BOTH="Corel-10K GHIM-10K"
MAIN="unicl infonce proxy classid shuffled"

# A. No training: is there anything to gain from captions, and from which field?
$T --dataset $BOTH --objective zeroshot --caption both primary extended

# B. Do captions, labels or both drive the training gain? (seed 0)
$T --dataset Corel-10K --objective $MAIN

# C. Is LoRA the right choice? Screening on Corel-10K, seed 0, judged on validation.
S="$T --dataset Corel-10K --objective unicl"
$S --tag full_lr1e-5 --set tune=full lr=1e-5
$S --tag full_lr3e-6 --set tune=full lr=3e-6
$S --tag full_lr3e-5 --set tune=full lr=3e-5
$S --tag lora_lr3e-4 --set lr=3e-4
$S --tag lora_lr1e-3 --set lr=1e-3
$S --tag proj_lr1e-3 --set tune=projection lr=1e-3
$S --tag visionlora --set tune=lora_vision

# D. Which caption field matters for training?
$T --dataset Corel-10K --objective unicl infonce --caption primary extended

# E. Remaining settings, one change at a time.
$S --tag augment --set augment=true
$S --tag accum1 --set grad_accum=1
$S --tag scale100 --set init_scale=4.605
$S --tag rank4 --set lora_rank=4
$S --tag rank32 --set lora_rank=32
$S --tag mlp --set lora_mlp=true
$S --tag nodropout --set lora_dropout=0

# F, G. Second dataset, then more seeds for B and D.
for s in 0 1 2; do
  $T --dataset $BOTH --objective $MAIN --seed $s
  $T --dataset $BOTH --objective unicl infonce --caption primary extended --seed $s
done
echo QUEUE_DONE
