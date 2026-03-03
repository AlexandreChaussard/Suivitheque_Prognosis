#!/bin/bash

times="12"
covariates="True"
repeats=20
oversampler=-1.0
augmentation='specific'
levels=('g' 's' 't')
models=("lightgbm" "logreg" "mlp" "rf")

for model in "${models[@]}"
do
  for i in "${levels[@]}"
  do
    python3 train.py -r $repeats -m $model -c $covariates -t $times -a $augmentation -o $oversampler -l $i
  done
done
