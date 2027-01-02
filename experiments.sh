#!/usr/bin/env bash
# Every v2 run, in order of priority. Safe to stop and start at any time: finished runs are
# skipped and an interrupted run continues from its last checkpoint (see vlm_cbir/train.py).
# On Windows, start it with start_training.cmd.
export HF_HUB_OFFLINE=1  # CLIP is already on disk; a lost connection must not matter
BOTH="Corel-10K GHIM-10K"
MAIN="unicl infonce proxy classid shuffled"

# A failing command is tried six times, then the queue goes on with the next one. The wait gives
# Windows time to enlarge its paging file, the likely cause of "CUDA error: out of memory".
T() {
  for attempt in 1 2 3 4 5 6; do
    python -u -m "vlm_cbir.$@" && return
    code=$?
    if [ $code = 75 ]; then exit 75; fi  # another training holds the GPU
    echo "ATTEMPT $attempt FAILED (exit $code): $*"
    sleep 60
  done
  echo "GAVE UP: $*"
}

echo "QUEUE_START $(date '+%F %T')"

# A. No training: does a caption help an untrained CLIP?
T train --dataset $BOTH --objective zeroshot --caption both primary extended

# B. Starting settings, seed 0: do captions, labels or both drive the training gain?
T train --dataset Corel-10K --objective $MAIN

# C. Two-part method: labels teach the image encoder, captions the text encoder. "joint" is
# the control in which captions also reach the image encoder. "twostage" trains the text
# encoder after the class-id image encoder is finished and fixed. Seed 0, known and unseen classes.
T train --dataset Corel-10K --objective twopart twostage
T train --dataset Corel-10K-unseen --objective zeroshot classid twostage twopart unicl

# C2. ConvNeXt, the photo-only rival (vlm_cbir/convnext.py).
CONVNEXT="--tag convnext --set image_model=convnext new_lr=0.001"
T train --dataset Corel-10K --objective classid twostage $CONVNEXT

# C3. SigLIP 2, the main multimodal model (vlm_cbir/siglip.py).
SIGLIP2="--tag siglip2 --set base_model=google/siglip2-base-patch16-224"
T train --dataset Corel-10K GHIM-10K Corel-10K-unseen --objective zeroshot $SIGLIP2
T train --dataset Corel-10K --objective classid twostage joint $SIGLIP2  # main setting
# Do the new captions (other VLM, other prompt) do better than the first ones after training?
T train --dataset Corel-10K --objective twostage --captions qwen $SIGLIP2
# The main idea of the project: captions and labels train both sides together. "unicl" compares
# photos with texts; "fourway" adds photos with photos and texts with texts.
# From here on with the new captions, kept after the check above.
T train --dataset Corel-10K --objective unicl fourway --captions qwen $SIGLIP2
# "fourway" gave better photo features. Do captions cause that, or its photo-photo term, which needs
# labels only? "fourwayid" is the same loss without captions, "photoonly" uses no text at all.
T train --dataset Corel-10K --objective fourwayid photoonly --captions qwen $SIGLIP2
T train --dataset Corel-10K --objective twostage --captions qwen $CONVNEXT
T train --dataset Corel-10K --objective twostage --captions qwen
# Caltech-256, the large dataset: labels only, then captions, for the main model and its photo-only
# rival. It has only the new captions. Then the joint loss that won on Corel-10K, and its control.
T train --dataset Caltech-256 --objective zeroshot classid twostage fourway fourwayid $SIGLIP2
# Few labels: only 8, 4, 16 or 0 training photos per class keep their label, but every photo has a
# caption. "fourway" trains with all captions, its control "fourwayid" with the labelled photos only.
T train --dataset Corel-10K --objective zeroshot --captions qwen $SIGLIP2
T train --dataset Corel-10K --objective fourway fourwayid --shots 8 4 16 --captions qwen $SIGLIP2
T train --dataset Corel-10K --objective fourway --shots 0 --captions qwen $SIGLIP2
# ResNet-50, the classic photo-only rival (vlm_cbir/resnet.py), with the labels and losses of the
# others. Its learning rate is the best of three on Corel-10K validation, photos only.
RESNET() { echo "--tag resnet50-$1 --set image_model=resnet50 new_lr=0.001 lr=$1"; }
for lr in 1e-4 3e-4 1e-3; do T train --dataset Corel-10K --objective classid $(RESNET $lr); done
LR=$(python -m vlm_cbir.best_lr Corel-10K classid resnet50 1e-4)
echo "RESNET learning rate $LR"
T train --dataset Corel-10K --objective photoonly $(RESNET $LR)
T train --dataset Caltech-256 --objective classid photoonly $(RESNET $LR)
# The few-labels rule was met. What helps, the captions or the extra photos? "fourwaylabelled" uses
# captions of the labelled photos only; "pseudo" uses all photos with guessed labels and no caption.
T train --dataset Corel-10K --objective fourwaylabelled pseudo --shots 4 8 --captions qwen $SIGLIP2
# ResNet-50 did better than SigLIP 2 on Corel-10K. Its whole network is trained, SigLIP 2 had LoRA only.
# "siglip2full" trains the whole image side. The learning rate of both is searched on Corel-10K
# validation, photos only, labels only, until both neighbours of the best rate are tested.
SIGLIP2FULL() { echo "--tag siglip2full-$1 --set base_model=google/siglip2-base-patch16-224 tune=full_image image_lr=$1"; }
search() {  # model name in best_lr, function with its settings, first rate
  last=none
  for i in 1 2 3 4 5 6; do
    rate=$(python -m vlm_cbir.best_lr Corel-10K classid $1 $3 --next)
    if [ -z "$rate" ] || [ "$rate" = "$last" ]; then break; fi
    T train --dataset Corel-10K --objective classid $($2 $rate)
    last=$rate
  done
}
search siglip2full SIGLIP2FULL 3e-5
FULL=$(python -m vlm_cbir.best_lr Corel-10K classid siglip2full 3e-5)
echo "SIGLIP2FULL learning rate $FULL"
T train --dataset Corel-10K --objective fourwayid fourway twostage --captions qwen $(SIGLIP2FULL $FULL)
# Rule 6 was not met: guessed labels did as well as captions. Do captions add to guessed labels?
# "fourwayguessed" is "pseudo" with captions instead of "class N" as text.
T train --dataset Corel-10K --objective fourwayguessed --shots 4 8 --captions qwen $SIGLIP2
search resnet50 RESNET 1e-4
LR=$(python -m vlm_cbir.best_lr Corel-10K classid resnet50 1e-4)
echo "RESNET final learning rate $LR"  # the runs below are skipped if the rate did not change
T train --dataset Corel-10K --objective photoonly $(RESNET $LR)
# The whole image side beat LoRA on Corel-10K, and captions then added nothing that could be shown.
# Do the caption gains on Caltech-256 survive the same change? Same rate, no new search.
T train --dataset Caltech-256 --objective classid twostage fourwayid fourway $(SIGLIP2FULL $FULL)
T train --dataset Caltech-256 --objective classid photoonly $(RESNET $LR)
T train --dataset Caltech-256 --objective classid twostage $CONVNEXT
T train --dataset Caltech-256 --objective photoonly $SIGLIP2  # the second control of "fourway"
# Few labels again, now with the whole image side trained: does the gain of captions on top of guessed
# labels survive? "fourwayid" first, it guesses the labels. Rules 10 to 13 in few_labels_full.py.
T train --dataset Corel-10K --objective fourwayid pseudo fourwayguessed fourwaylabelled fourway --shots 4 8 --captions qwen $(SIGLIP2FULL $FULL)
# Two more seeds of the main comparison on Caltech-256. Rules 14 to 16 in seeds_caltech.py.
for s in 1 2; do
  T train --dataset Caltech-256 --objective fourway fourwayid --seed $s $(SIGLIP2FULL $FULL)
  T train --dataset Caltech-256 --objective fourwayid photoonly --seed $s $SIGLIP2  # the two strongest photo-only trainings at seed 0
done
# Rules 11 to 13 were met: captions add to guessed labels. Repeat with two more seeds, which also draw other
# labelled photos, and on Caltech-256. Rules 17 to 21 in few_labels_repeat.py.
T train --dataset Corel-10K --objective fourwayid pseudo fourwayguessed --shots 4 8 --seed 1 2 --captions qwen $(SIGLIP2FULL $FULL)
T train --dataset Caltech-256 --objective fourwayid pseudo fourwayguessed --shots 4 8 $(SIGLIP2FULL $FULL)
T train --dataset Caltech-256 --objective fourwayid pseudo --shots 4 8 $SIGLIP2  # LoRA was the stronger photo-only rival there with all labels
T train --dataset Corel-10K --objective joint --captions qwen $SIGLIP2  # repeated with the new captions
T train --dataset Corel-10K-unseen --objective classid $SIGLIP2  # secondary: new classes
T train --dataset Corel-10K-unseen --objective twostage joint --captions qwen $SIGLIP2

# C4. The remaining ConvNeXt runs and CLIP controls.
T train --dataset Corel-10K-unseen --objective classid $CONVNEXT
T train --dataset Corel-10K-unseen --objective twostage --captions qwen $CONVNEXT
T train --dataset Corel-10K Corel-10K-unseen --objective joint --captions qwen $CONVNEXT
T train --dataset Corel-10K-unseen --objective infonce
T train --dataset Corel-10K Corel-10K-unseen --objective joint --captions qwen

# C5. GHIM-10K, last: labels alone already reach 99.8 mAP there, which leaves captions no room.
T train --dataset GHIM-10K --objective classid $SIGLIP2
T train --dataset GHIM-10K --objective zeroshot twostage joint --captions qwen $SIGLIP2
T train --dataset GHIM-10K --objective classid $CONVNEXT
T train --dataset GHIM-10K --objective twostage --captions qwen $CONVNEXT

# D. On hold since 2026-12-30: "T tune" (vlm_cbir/tune.py). It tunes CLIP; the main model is now
# SigLIP 2, so its method has to be chosen before hours go into tuning.
echo QUEUE_DONE
