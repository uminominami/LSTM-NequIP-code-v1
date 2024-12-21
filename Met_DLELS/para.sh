#!/bin/bash
#SBATCH -J Met_PSSH
#SBATCH -p vip_03
# 提交作业1  

CURRENT_DIR="$(pwd)"
outputname="$CURRENT_DIR/out"
if [[ -d "${outputname}" ]]; then  
    rm -rf "${outputname}" || { echo "Failed to remove directory ${outputname}"; exit 1; }  
fi  
mkdir "${outputname}" || { echo "Failed to create directory ${outputname}"; exit 1; }  

chmod +x para0401.sh 

echo "Submitting job para01.sh..."  
sbatch para0401.sh  
echo "All jobs submitted."
