#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1

module purge
source /public23/soft/modules/module.sh 
module load gcc/13.2
module load ananconda/3-anaconda3-2023.09
source activate py38
PATH="/public23/home/sc60217/packages/OpenMolcas_20240418/build:$PATH"
export PATH

index="$(cat numtick.txt)"
CURRENT_DIR="$(pwd)"
outputfolder="$(cat outname.txt)"

cp "../../../Azo_inidata/${index}.veloc" "$CURRENT_DIR/data_initialize/veloc"  
cp "../../../Azo_inidata/${index}.geom" "$CURRENT_DIR/data_initialize/geom"


chmod +x main.py
python -u main.py > "$outputfolder/$index.txt"

conda deactivate