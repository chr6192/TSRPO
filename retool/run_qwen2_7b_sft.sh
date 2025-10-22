#!/bin/bash
set -x

nnodes=1
N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}
NNODES=${WORLD_SIZE:-2}
NODE_RANK=${ARNOLD_ID:-0}

project_name=retool
experiment_name=retool-sft-qwen3-8b

HDFS_ROOT=/mnt/workspace/congling
DATA_ROOT=/mnt/workspace/congling/TSRPO

TRAIN_DATA=$DATA_ROOT/dataset/swordfaith/ReTool-SFT-multi-turn/train_2000.parquet
EVAL_DATA=$DATA_ROOT/dataset/swordfaith/ReTool-SFT-multi-turn/train_2000.parquet
MODEL_PATH=$HDFS_ROOT/models/Qwen3-8B
SAVE_PATH=$DATA_ROOT/checkpoint/$experiment_name

torchrun --nnodes=$nnodes \
     --nproc_per_node=$N_GPUS_PER_NODE \
     --master-addr=$MASTER_ADDR \
     --master-port=$MASTER_PORT \
     --node-rank=$NODE_RANK \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$TRAIN_DATA \
    data.val_files=$EVAL_DATA \
    data.max_length=16384 \
    data.train_batch_size=32 \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.multiturn.tools_key=tools \
    data.micro_batch_size_per_gpu=4 \
    model.partial_pretrain=$MODEL_PATH \
    model.strategy=fsdp \
    trainer.default_local_dir=$SAVE_PATH \
    trainer.project_name=retool-sft \
    trainer.experiment_name=$experiment_name \
    trainer.logger='["console","swanlab"]' \
    trainer.total_epochs=6 \
    trainer.save_freq=62 \
    ulysses_sequence_parallel_size=4 \
    use_remove_padding=true