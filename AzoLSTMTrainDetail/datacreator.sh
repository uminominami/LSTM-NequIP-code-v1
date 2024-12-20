#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -n 6
#SBATCH --mem=24G
module purge
module load ananconda/3-anaconda3-2023.09
source activate py38

chmod +x dataoftrain.py
python -u dataoftrain.py

chmod +x dataoftest.py
python -u dataoftest.py

conda deactivate
