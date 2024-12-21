#!/bin/bash
#SBATCH -J datacreator
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 2
module purge
module load ananconda/3-anaconda3-2023.09
source activate py38

chmod +x dataoftrain.py
python -u dataoftrain.py

chmod +x dataoftest.py
python -u dataoftest.py

conda deactivate
# fb[0505,05]