#!/bin/bash
#SBATCH -J LSTM_MFSH
#SBATCH -p vip_03
#SBATCH -N 1
#SBATCH -n 1

for num in {0..999}; do  
  # 构造文件夹名  
  folder="out"  
  
  # 检查文件夹是否存在  
  if [ -d "$folder" ]; then  
    # 使用 awk 对 "${num}.txt" 文件进行操作，检测 "too large energy gap" 并打印其上一行  
    awk '  
    {  
      # 用一个变量来保存当前行的内容  
      current = $0;  
        
      # 如果当前行包含 "too large energy gap"  
      if (/too large energy gap/) {  
        # 打印上一行（保存在 prev 变量中）  
        print prev;  
      }  
        
      # 在每次循环的末尾，将当前行内容保存到 prev 变量中，以便下一次循环使用  
      prev = current;  
    }' "$folder/${num}.txt"  
  else  
    # 如果文件夹不存在，可以打印一条消息或者不做任何操作  
    echo "$folder does not exist"  
  fi  
done