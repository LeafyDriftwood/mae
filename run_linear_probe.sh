#!/bin/bash
#SBATCH -J mae_linprobe         # Job name
#SBATCH -p gpu                  # GPU partition
#SBATCH --gres=gpu:2            # Request 2 GPUs
#SBATCH -N 1                    # Number of nodes
#SBATCH -n 2                    # Number of tasks (one per GPU)
#SBATCH --cpus-per-task=4       # Number of CPU cores per task
#SBATCH --mem=64G               # Memory per node (doubled for 2 GPUs)
#SBATCH -t 8:00:00              # Time limit (8 hours)
#SBATCH -o mae_linprobe.out     # Standard output file
#SBATCH -e mae_linprobe.err     # Standard error file
#SBATCH --mail-type=END,FAIL    # Email notifications
#SBATCH --mail-user=manav_chakravarthy@brown.edu

# Load modules
module load cuda cudnn

# Activate virtual environment
source /oscar/home/mchakra3/SSL/mae/sslenv/bin/activate

# Create output directories
mkdir -p output_linprobe
mkdir -p logs_linprobe

# Run MAE linear probing with distributed training (2 GPUs)
python -m torch.distributed.launch --nproc_per_node=2 main_linprobe.py \
    --finetune ./output_mae/checkpoint-320.pth \
    --data_path ./galaxy_data \
    --output_dir ./output_linprobe \
    --log_dir ./logs_linprobe \
    --batch_size 32 \
    --epochs 200 \
    --nb_classes 10 \
    --model vit_base_patch16 \
    --device cuda \
    --num_workers 4 \
    --pin_mem \
    --world_size 2 \
    --dist_url env:// \
    --lr 0.001

echo "MAE linear probing completed!"
