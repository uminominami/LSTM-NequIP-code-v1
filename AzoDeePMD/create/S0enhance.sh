#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1
module purge
module load ananconda/3-anaconda3-2023.09
source activate py38

chmod +x S0enhance.py
python -u S0enhance.py 

conda deactivate