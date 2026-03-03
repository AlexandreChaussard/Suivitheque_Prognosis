#!/bin/bash

repeats=20
covariates="True"
times="12"
models=('mlp') #("lightgbm" "mlp" "logreg" "rf")
oversamplers=("-1.0")
top_values=(10 20 30 40 50)
augmentation="specific"
level='s'
#=====================

for m in "${models[@]}"; do
  for top in "${top_values[@]}"; do
    for o in "${oversamplers[@]}"; do
      echo ">>> Running: times=${times}, model=${m}, oversampler=${o}, top=${top}, repeats=${repeats}"
      python3 train.py -r "$repeats" -m "$m" -c "$covariates" -t "$times" -a "$augmentation" -o "$o" -l "$level" -f "$top" -sf "SHAP_vanilla"
    done
  done
done
