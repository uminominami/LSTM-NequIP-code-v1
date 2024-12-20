#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -n 2

module purge
export http_proxy=http://172.16.54.201:8888
export https_proxy=http://172.16.54.201:8888
export ftp_proxy=http://172.16.54.201:8888
module load ananconda/3-anaconda3-2023.09
source activate py38
PATH="/public23/home/sc60217/packages/OpenMolcas_20240418/build:$PATH"
export PATH
export PYTHONPATH=/public23/home/sc60217/.conda/envs/py38/lib/python3.8/site-packages:$PYTHONPATH

nequip-deploy build --train-dir ./results/AzobenzeneS1-train/example-run-Azobenzene-train ./deployed_modelS1.pth

nequip-deploy build --train-dir ./results/AzobenzeneS0-train/example-run-Azobenzene-train ./deployed_modelS0.pth

conda deactivate
