#!/usr/bin/env bash
# Upload a folder made by prepare.py as a private dataset, wait until Kaggle has it, start the run.
#   KAGGLE_USER=... bash kaggle/submit.sh UPLOAD_FOLDER DATASET KERNEL_FOLDER
# Safe to repeat: an upload that already exists is not sent again.
export PYTHONUTF8=1
K=.venv/kaggle/Scripts/kaggle
data="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle user name}/$2"
for try in 1 2 3 4 5; do
  $K datasets status "$data" 2>&1 | grep -qi 'ready\|pending\|running' && break
  $K datasets create -p "$1" --dir-mode zip -q 2>&1 | tail -2
  sleep 30
done
for i in $(seq 120); do
  $K datasets status "$data" 2>&1 | grep -qi ready && ready=1 && break
  sleep 15
done
[ "$ready" ] || { echo "dataset $data is not ready"; exit 1; }
$K kernels push -p "$3" --accelerator NvidiaTeslaT4
