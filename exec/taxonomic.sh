#!/bin/bash

times="12"
covariates="True"
repeats=20
model="rf"
oversampler=-1.0
augmentation='specific'
levels=('g' 's' 't')

for i in "${levels[@]}"
do
  python3 train.py -r $repeats -m $model -c $covariates -t $times -a $augmentation -o $oversampler -l $i
done
