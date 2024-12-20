#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1
export LD_LIBRARY_PATH=/public23/home/sc60217/.conda/envs/py38/lib:$LD_LIBRARY_PATH
source /public23/soft/anaconda/Anaconda3-3.7.3-wjl/bin/activate py38

chmod +x azo_cistrans_trace.py
python -u azo_cistrans_trace.py

conda deactivate