#!/bin/bash

#SBATCH --job-name=prepare_fineweb
#SBATCH --partition=your_partition   #! <-- change this to your cluster's partition
#SBATCH --cpus-per-task=64
#SBATCH --time=0-12:00
#SBATCH --mem=64G
#SBATCH --output=logs/prepare_fineweb_jobid%j
#SBATCH --error=logs/prepare_fineweb_jobid%j

export TMPDIR="/path/to/tmp"   #! <-- change this to your tmp dir
export DATA_OPTIMIZER_CACHE_FOLDER="/path/to/tmp" #! <-- change this to your tmp dir


# Make sure that the second path argument ends with "train"
python litgpt/scripts/prepare_fineweb.py \
    /path/to/fineweb/sample/350BT \
    /path/to/pretrain/train \
    /path/to/hf_ckpts/Llama-2-7b-hf \