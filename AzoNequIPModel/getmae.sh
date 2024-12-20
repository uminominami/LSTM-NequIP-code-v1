#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -n 1

module purge
module load ananconda/3-anaconda3-2023.09
source activate py38

export PYTHONPATH=/public23/home/sc60217/.conda/envs/py38/lib/python3.8/site-packages:$PYTHONPATH

rm -rf out.put
awk '{  
    if ($1 == "!" && $2 == "Train") {  
        split($0, a, " ");  
        print a[19] >> "out.put";  
    }  
}' slurm-4449038.out

conda deactivate
