#!/bin/bash
#SBATCH -J Met_PSSH
#SBATCH --array=1-10
#SBATCH --cpus-per-task=1
#SBATCH -p vip_03
#SBATCH --nodelist=fb0401

CURRENT_DIR="$(pwd)"
outputname="$CURRENT_DIR/out"

index=$((5 * SLURM_ARRAY_TASK_ID - 5 + 600  ))
rm -rf "$CURRENT_DIR/$index"
cp -rf "$CURRENT_DIR/ori" "$CURRENT_DIR/$index"
for i in {0..4}; do
    round=$((5 * SLURM_ARRAY_TASK_ID - 5 + i + 600 ))
    rm -rf "$CURRENT_DIR/$index"
    cp -rf "$CURRENT_DIR/ori" "$CURRENT_DIR/$index"
    chmod 777 "$CURRENT_DIR/$index/dict/"
    cd "$CURRENT_DIR/$index/dict/"
    echo "${round}" > numtick.txt
    echo "${outputname}" > outname.txt
    chmod +x task.sh
    srun --wait=0 --chdir="$CURRENT_DIR/$index/dict/" task.sh
done
