#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=4G
#export LD_LIBRARY_PATH=/public23/home/sc60217/.conda/envs/py38/lib:$LD_LIBRARY_PATH
module purge
module load ananconda/3-anaconda3-2023.09
source activate py38

chmod +x plotpicForSI.py
python -u plotpicForSI.py

conda deactivate
# fb[0505,05]