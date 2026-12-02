#!/bin/sh
# 4.1 提取候选框: 只用 CPU，所以用普通的 hpc 队列，不占 GPU
#   cd ~/project4 && mkdir -p logs && bsub < jobscript_proposals.sh
#BSUB -q hpc
#BSUB -J p4_ss
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 08:00
#BSUB -o logs/%J.out
#BSUB -e logs/%J.err

module load python3/3.10.16
source ~/idlcv_hpc/.venv/bin/activate
cd ~/project4

# 被时间限制停掉也没关系: 重新提交会接着算
python proposals.py --mode fast --size 500 --workers 8
python proposals.py --mode quality --size 500 --workers 8
