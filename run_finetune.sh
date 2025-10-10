#!/bin/bash
#SBATCH -J mae_finetune          # Job name
#SBATCH -p gpu                   # GPU partition
#SBATCH --gres=gpu:2             # Request 2 GPUs
#SBATCH -N 1                     # Number of nodes
#SBATCH -n 2                     # Number of tasks (one per GPU)
#SBATCH --cpus-per-task=4        # Number of CPU cores per task
#SBATCH --mem=64G                # Memory per node
#SBATCH -t 12:00:00              # Time limit (12 hours - finetuning takes longer)
#SBATCH -o mae_finetune.out      # Standard output file
#SBATCH -e mae_finetune.err      # Standard error file
#SBATCH --mail-type=END,FAIL     # Email notifications
#SBATCH --mail-user=manav_chakravarthy@brown.edu

# Load modules
module load cuda cudnn

# Activate virtual environment
source /oscar/home/mchakra3/SSL/mae/sslenv/bin/activate

# Create output directories
mkdir -p output_finetune
mkdir -p logs_finetune

# Run MAE finetuning with distributed training (2 GPUs)
python -m torch.distributed.launch --nproc_per_node=2 main_finetune.py \
    --data_path ./galaxy_data \
    --output_dir ./output_finetune \
    --log_dir ./logs_finetune \
    --batch_size 32 \
    --epochs 100 \
    --nb_classes 10 \
    --model vit_base_patch16 \
    --device cuda \
    --num_workers 4 \
    --pin_mem \
    --world_size 2 \
    --dist_url env:// \
    --blr 5e-4 \
    --layer_decay 0.65 \
    --weight_decay 0.05 \
    --drop_path 0.1 \
    --reprob 0.25 \
    --mixup 0.8 \
    --cutmix 1.0 \
    --dist_eval

echo "MAE finetuning completed!"
