#!/bin/bash
#SBATCH -J Azo_LSTM
#SBATCH -p vip_03
# 提交作业1  

CURRENT_DIR="$(pwd)"
outputname="$CURRENT_DIR/out"
if [[ -d "${outputname}" ]]; then  
    rm -rf "${outputname}" || { echo "Failed to remove directory ${outputname}"; exit 1; }  
fi  
mkdir "${outputname}" || { echo "Failed to create directory ${outputname}"; exit 1; }  

chmod +x para0401.sh 
chmod +x para0704.sh 
chmod +x para1305.sh 
chmod +x para1306.sh 

echo "Submitting job para01.sh..."  
sbatch para0401.sh  
# 提交第二个子脚本作为作业  
echo "Submitting job para02.sh..."  
sbatch para0704.sh 
# 提交第三个子脚本作为作业  
echo "Submitting job para03.sh..."  
sbatch para1305.sh 
echo "Submitting job para04.sh..."  
sbatch para1306.sh 
echo "All jobs submitted."
