#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1
module purge
module load ananconda/3-anaconda3-2023.09
source activate py38
PATH="/public23/home/sc60217/packages/OpenMolcas_20240418/build:$PATH"
export PATH
export DP_INFER_BATCH_SIZE=25

index="$(cat numtick.txt)"
CURRENT_DIR="$(pwd)"
outputfolder="$(cat outname.txt)"

if [ $index -lt 80 ]; then  
    cp "../../../Met_inidata/${index}.veloc" $CURRENT_DIR/data_initialize
    cp "../../../Met_inidata/${index}.geom" $CURRENT_DIR/data_initialize
else  
    cp "../../../Met_inidata/${index}.veloc" $CURRENT_DIR/data_initialize
    cp "../../../Met_inidata/${index}.geom" $CURRENT_DIR/data_initialize
fi

chmod +x main.py
python -u main.py > "$outputfolder/$index.txt"

conda deactivate