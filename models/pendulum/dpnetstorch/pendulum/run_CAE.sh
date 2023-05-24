#!/bin/bash

# Set the path and filename of the Python file you want to execute
python_file="driver_CAE.py"

# Set the parameters you want to pass to the Python file
backwards=1
alpha=1
bottleneck=6
noise="0.0"
#noise="0.03"
datasets=("pendulum" "pendulum_lin")
seeds=(1 2 3 4 5 6 7 8 9 10)
exp_dir="../../exps/others/exp_paper/CAE"
epochs=600

# Iterate over the list of param1 values and execute the command
for seed in "${seeds[@]}"
do
for dataset in "${datasets[@]}"
do
for backward in "${backwards[@]}"
do
python "$python_file" --seed "$seed" --noise "$noise" --epochs "$epochs" --exp_dir "$exp_dir" --backward="$backward" --dataset "$dataset" --alpha "$alpha" --bottleneck "$bottleneck"
done
done
done