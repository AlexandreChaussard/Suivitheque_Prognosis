#!/bin/bash

times="12"
covariates="True"
repeats=20
model="logreg"
oversampler=-1.0
augmentation='specific'
taxonomic='s'
preprocessing='clr'
top=30

python3 train.py -r $repeats -m $model -c $covariates -t $times -a $augmentation -o $oversampler -l $taxonomic -p $preprocessing -f $top
