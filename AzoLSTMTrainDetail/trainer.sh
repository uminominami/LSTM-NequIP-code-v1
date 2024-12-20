#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 6
#SBATCH --mem=32G

#export LD_LIBRARY_PATH=/public23/home/sc60217/.conda/envs/py38/lib:$LD_LIBRARY_PATH
module purge
module load ananconda/3-anaconda3-2023.09
source activate py38

for j in {0..5}; do
    chmod +x LSTM_trainer_scheduled.py
    python -u LSTM_trainer_scheduled.py
    wait
    chmod +x MFSH_LSTM.py
    rm round.txt
    for i in {0..14}; do
        echo $i >> round.txt
        python -u MFSH_LSTM.py
        rm round.txt
    done
    chmod +x plotpic.py
    python -u plotpic.py
    sleep 60
done

conda deactivate
# fb[0505,05]