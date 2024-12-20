#!/bin/bash
#SBATCH -J Azo_DPLS
#SBATCH --array=1-10
#SBATCH --cpus-per-task=1
#SBATCH -p vip_03
#SBATCH --nodelist=fb0401

CURRENT_DIR="$(pwd)"
outputname="$CURRENT_DIR/out"
which conda
conda info --envs
gcc --version
index=$((25 * SLURM_ARRAY_TASK_ID - 25 + 0  ))
rm -rf "$CURRENT_DIR/$index"
cp -rf "$CURRENT_DIR/ori" "$CURRENT_DIR/$index"
for i in {0..24}; do
    round=$((25 * SLURM_ARRAY_TASK_ID - 25 + i + 0 ))
    rm -rf "$CURRENT_DIR/$index"
    cp -rf "$CURRENT_DIR/ori" "$CURRENT_DIR/$index"
    chmod 777 "$CURRENT_DIR/$index/dict/"
    cd "$CURRENT_DIR/$index/dict/"
    echo "${round}" > numtick.txt
    echo "${outputname}" > outname.txt
    chmod +x task.sh
    srun --wait=0 --chdir="$CURRENT_DIR/$index/dict/" task.sh
done
