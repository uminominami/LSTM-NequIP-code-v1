#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1
export LD_LIBRARY_PATH=/public23/home/sc60217/.conda/envs/py38/lib:$LD_LIBRARY_PATH
source /public23/soft/anaconda/Anaconda3-3.7.3-wjl/bin/activate py38
PATH="/public23/home/sc60217/packages/OpenMolcas_20240418/build:$PATH"
export PATH
export DP_INFER_BATCH_SIZE=25

index="$(cat numtick.txt)"
CURRENT_DIR="$(pwd)"
outputfolder="$(cat outname.txt)"

cp "../../../Azo_inidata/${index}.veloc" "$CURRENT_DIR/data_initialize/veloc"  
cp "../../../Azo_inidata/${index}.geom" "$CURRENT_DIR/data_initialize/geom"

chmod +x main.py
python -u main.py > "$outputfolder/$index.txt"

conda deactivate