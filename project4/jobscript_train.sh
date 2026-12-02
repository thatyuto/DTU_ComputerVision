#!/bin/sh
# 4.2 微调 CNN (GPU)。需要先有 runs/labels/{train,val}.npz
#   mkdir -p logs && bsub < jobscript_train.sh
#   换坑洞比例: bsub -env "all, POS_FRAC=0.5" < jobscript_train.sh
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J p4_train
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 02:00
#BSUB -o logs/%J.out
#BSUB -e logs/%J.err

module load python3/3.10.16
source ~/idlcv_hpc/.venv/bin/activate
cd ~/project4

python train.py --epochs 10 --pos-frac "${POS_FRAC:-0.25}" --workers 4
