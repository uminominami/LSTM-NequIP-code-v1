#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1
export LD_LIBRARY_PATH=/public23/home/sc60217/.conda/envs/deepmd/lib:$LD_LIBRARY_PATH
source /public23/soft/anaconda/Anaconda3-3.7.3-wjl/bin/activate py38
PATH="/public23/home/sc60217/packages/OpenMolcas_20240418/build:$PATH"
export PATH

chmod +x S0enhance.py
python -u S0enhance.py 

conda deactivate