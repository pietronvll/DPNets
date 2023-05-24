#!/bin/bash

# Set the path and filename of the Python file you want to execute
python_file="driver_DPNets.py"

# Set the parameters you want to pass to the Python file
epochs=5000
alpha=2
bottleneck=21
noise="0.0"
#noise="0.003"
datasets=("pendulum" "pendulum_lin")
seeds=(1 2 3 4 5 6 7 8 9 10)
#seeds=(1 2 3)
vlms=("P" "P_reg")
lamb="1e-1"
exp_dir="../../exps/others/exps_paper/grid_search/"
lrs=("0.0001" "0.0005" "0.001" "0.005" "0.01" "0.05" "0.1" "0.5" "1.0" "5.0")

# Iterate over the list of param1 values and execute the command

for seed in "${seeds[@]}"
do
for dataset in "${datasets[@]}"
do
for vlm in "${vlms[@]}"
do
for lr in "${lrs[@]}"
do
python "$python_file" --seed "$seed" --lamb "$lamb" --noise "$noise" --epochs "$epochs" --lr "$lr" --exp_dir "$exp_dir" --vamp_loss_mode "$vlm" --dataset "$dataset" --alpha "$alpha" --bottleneck "$bottleneck"
done
done
done
done