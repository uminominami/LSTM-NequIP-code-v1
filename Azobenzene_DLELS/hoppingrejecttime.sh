#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1
  
# 循环遍历 Run_0 到 Run_999 的文件夹  
for num in {0..999}; do  
  folder="out"  
  if [ -d "$folder" ]; then  
    # 处理 OUT.log 文件  
    awk '  
      /this is MFSH MD\. run step:/ {  
        step = $7  # 提取步骤编号  
      }  
        
      /too large energy gap/ {  
        print step  

      }  

    ' "$folder/${num}.txt"  
  else  
    echo "$folder does not exist"  
  fi  
done