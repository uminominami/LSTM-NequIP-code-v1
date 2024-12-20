#!/bin/bash
#SBATCH -J Azo_deepmd_axis_trainS0
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 8
module purge
module load ananconda/3-anaconda3-2023.09
source activate py38

dp train input.json
dp freeze -o graphS0.pb
conda deactivate