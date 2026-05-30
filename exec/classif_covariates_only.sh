#!/bin/bash

repeats=20
covariates="True"
times="12"
models=("lightgbm")
oversamplers=("-1.0")
augmentation="specific"
level='s'
top=-1
#=====================

for m in "${models[@]}"; do
  for o in "${oversamplers[@]}"; do
    echo ">>> Running: times=${times}, model=${m}, oversampler=${o}, repeats=${repeats}, covariates=${covariates}"
    python3 train.py -r "$repeats" -m "$m" -c "$covariates" -t "$times" -a "$augmentation" -o "$o" -l "$level" -covonly "True"
  done
done
