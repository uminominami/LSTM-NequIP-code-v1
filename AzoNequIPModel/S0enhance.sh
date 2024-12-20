#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1
module purge
module load ananconda/3-anaconda3-2023.09
source activate py38

chmod +x S0enhancegetcoord.py
python -u S0enhancegetcoord.py
chmod +x S0enhancemakedata.py
python -u S0enhancemakedata.py

conda deactivate