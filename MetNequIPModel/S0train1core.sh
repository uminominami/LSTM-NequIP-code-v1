#!/bin/bash
#SBATCH -J 1core
#SBATCH -p vip_03
#SBATCH -n 1

module purge
export http_proxy=http://172.16.54.201:8888
export https_proxy=http://172.16.54.201:8888
export ftp_proxy=http://172.16.54.201:8888
module load ananconda/3-anaconda3-2023.09
source activate py38

export PYTHONPATH=/public23/home/sc60217/.conda/envs/py38/lib/python3.8/site-packages:$PYTHONPATH

nequip-train configs/S0train_more1core.yaml

conda deactivate
