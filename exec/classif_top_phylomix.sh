#!/bin/bash

repeats=20
covariates="True"
times="12"
models=("lightgbm" "mlp" "logreg" "rf")
oversamplers=("-1.0" "-2.0" "0.5" "1.25" "1.5" "2.0" "5.0" "10.0")
augmentation="phylomix"
level='s'
top=30
#=====================

for m in "${models[@]}"; do
  for o in "${oversamplers[@]}"; do
    echo ">>> Running: times=${times}, model=${m}, oversampler=${o}, repeats=${repeats}, covariates=${covariates}"
    python3 train.py -r "$repeats" -m "$m" -c "$covariates" -t "$times" -a "$augmentation" -o "$o" -l "$level" -f $top
  done
done
