#!/bin/sh
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J p3_seg
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 02:00
#BSUB -o logs/%J.out
#BSUB -e logs/%J.err

# 一个 jobscript 跑所有实验: 提交时用环境变量选数据集/模型/loss，例如
#   mkdir -p logs
#   DATASET=ph2 MODEL=unet LOSS=bce bsub < jobscript.sh
# 不写的变量用下面的默认值。先用 MAX_BATCHES=2 EPOCHS=1 试跑，确认没问题再正式跑。

module load python3/3.10.16
source ~/idlcv_hpc/.venv/bin/activate
cd ~/project3

DATASET=${DATASET:-ph2}
MODEL=${MODEL:-unet}
LOSS=${LOSS:-bce}

# DRIVE 训练集只有 14 张 (每个 epoch 只有几步)，所以 epoch 要多很多；512x512 的图 batch 调小省显存
if [ "$DATASET" = "drive" ]; then
  EPOCHS=${EPOCHS:-200}
  BATCH_SIZE=${BATCH_SIZE:-2}
else
  EPOCHS=${EPOCHS:-50}
  BATCH_SIZE=${BATCH_SIZE:-4}
fi

EXTRA=""
if [ -n "$MAX_BATCHES" ]; then
  EXTRA="--max-batches $MAX_BATCHES --out-dir runs/debug"
fi

echo "dataset=$DATASET model=$MODEL loss=$LOSS epochs=$EPOCHS batch_size=$BATCH_SIZE $EXTRA"
nvidia-smi --query-gpu=name,memory.total --format=csv

python train.py --dataset "$DATASET" --model "$MODEL" --loss "$LOSS" \
  --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" $EXTRA

# 正式训练结束后，自动在 train/val/test 上评估，结果写到同一个文件夹的 metrics.json
if [ -z "$MAX_BATCHES" ]; then
  python eval.py --ckpt "runs/${DATASET}_${MODEL}_${LOSS}/best.pt"
fi
