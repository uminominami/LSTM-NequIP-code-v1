#!/bin/bash
#SBATCH -J Met_PSSH
#SBATCH --array=61-80
#SBATCH --cpus-per-task=1
#SBATCH -p vip_03

CURRENT_DIR="$(pwd)"
outputname="$CURRENT_DIR/out"

index=$((10 * SLURM_ARRAY_TASK_ID - 10 + 0  ))
rm -rf "$CURRENT_DIR/$index"
cp -rf "$CURRENT_DIR/ori" "$CURRENT_DIR/$index"
for i in {0..9}; do
    round=$((10 * SLURM_ARRAY_TASK_ID - 10 + i + 0 ))
    rm -rf "$CURRENT_DIR/$index"
    cp -rf "$CURRENT_DIR/ori" "$CURRENT_DIR/$index"
    sleep 5
    chmod 777 "$CURRENT_DIR/$index/dict/"
    cd "$CURRENT_DIR/$index/dict/"
    echo "${round}" > numtick.txt
    echo "${outputname}" > outname.txt
    chmod +x task.sh
    srun --wait=0 --chdir="$CURRENT_DIR/$index/dict/" task.sh
done
