#!/usr/bin/env bash
# Wait for a captioning run, download its replies and write the caption files. Safe to repeat.
#   KAGGLE_USER=... bash kaggle/fetch.sh KERNEL INDEX.json PROMPT.md
export PYTHONUTF8=1
K=.venv/kaggle/Scripts/kaggle
run="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle user name}/$1"
until status=$($K kernels status "$run" 2>&1 | tail -1); echo "$status" | grep -qiE '\.complete|\.error|\.cancel'; do sleep 120; done
echo "$status"
until $K kernels output "$run" -p "output/kaggle/replies_$1" -o -q; do sleep 60; done
python kaggle/merge.py "$2" "$3" output/captions "output/kaggle/replies_$1"
