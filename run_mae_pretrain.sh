#!/bin/bash
#SBATCH -J mae_pretrain          # Job name
#SBATCH -p gpu                   # GPU partition
#SBATCH --gres=gpu:2             # Request 2 GPUs
#SBATCH -N 1                     # Number of nodes
#SBATCH -n 2                     # Number of tasks (one per GPU)
#SBATCH --cpus-per-task=4        # Number of CPU cores per task
#SBATCH --mem=64G                # Memory per node (doubled for 2 GPUs)
#SBATCH -t 24:00:00              # Time limit (24 hours)
#SBATCH -o mae_pretrain.out   # Standard output file
#SBATCH -e mae_pretrain.err   # Standard error file
#SBATCH --mail-type=END,FAIL     # Email notifications
#SBATCH --mail-user=manav_chakravarthy@brown.edu  # Replace with your email

# Load modules
module load cuda cudnn

# Activate virtual environment
source /oscar/home/mchakra3/SSL/mae/sslenv/bin/activate

# Create output directories
mkdir -p output_mae
mkdir -p logs_mae

# Run MAE pretraining with distributed training (2 GPUs)
python -m torch.distributed.launch --nproc_per_node=2 main_pretrain.py \
    --data_path ./galaxy_data \
    --output_dir ./output_mae \
    --log_dir ./logs_mae \
    --batch_size 32 \
    --epochs 400 \
    --model mae_vit_base_patch16 \
    --device cuda \
    --num_workers 4 \
    --pin_mem \
    --world_size 2 \
    --dist_url env://

echo "MAE pretraining completed!"
