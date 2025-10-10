# MAE for Galaxy Classification

Hello! This repository implements Masked Autoencoder (MAE) for self-supervised learning on galaxy images using the Galaxy10 dataset for Homework 1.

## Guide to Starting

### 1. Clone Repository
```bash
git clone https://github.com/LeafyDriftwood/mae.git
cd mae
```

### 2. Setup Environment
```bash
# Create virtual environment
python3 -m venv sslenv
source sslenv/bin/activate  # On Linux/Mac
# sslenv\Scripts\activate  # On Windows

# install packages
# Install PyTorch first
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install all other dependencies
pip install timm==0.3.2 pandas matplotlib pillow numpy h5py PyYAML tensorboard datasets dill filelock fsspec huggingface-hub multiprocess pyarrow tqdm
```
### NOTE: Only iff you run into errors when pretraining the model (something like _ARRAY_API not found), also run pip install numpy==1.26.4 to ensure numpy is appropriately updated. 
#### NOTE: Since I ran all experiments all SLURM, I used Python 3.9.16. I have also provided a requirements.txt file, but please note that running it might produce errors so I recommend the above instructions.

### 3. Download Dataset
```bash
python load_data.py
```
This should load all data from HuggingFace and produce train/val splits and sub-divide folders into classes. 

### 4. Run Experiments

#### MAE Pretraining
```bash
# Submit pretraining job (modify SLURM parameters as needed)
sbatch run_mae_pretrain.sh
```

#### Linear Probing Evaluation
```bash
# Test different optimizers after pretraining completes
sbatch run_linear_probe.sh
```

#### Full Model Finetuning
```bash
# Finetune the entire model
sbatch run_finetune.sh
```

### 5. Generate Visualizations
```bash
cd figure_scripts

# Plot accuracy comparisons (edit type_to_plot variable for different comparisons)
python plot_optimizer_accuracies.py

# Plot training loss curves
python plot_loss_pretrain.py
```
Generated plots will be saved in `figure_scripts/figures/`


## Experiments Run

### Optimizer Comparison
- **Adam**: lr=0.001
- **SGD**: lr=0.1, momentum=0.9
- **LARS**: lr=0.025 (layer-wise adaptive rate scaling)
- **AdamW**: lr=0.001, weight_decay=0.05

### Decoder Architecture Analysis
- **512-dim**: Standard MAE decoder (baseline)
- **128-dim**: Produces highest accuracy
- **64-dim**: Produces 2nd highest accuracy
  

## Results

Following my experiments, the results are summarized here:

- **Best Optimizer**: Adam optimizer achieves highest accuracy
- **Best Decoder Latent Dim Size**: 128-dim decoder works the best, although 64-dim decoder performs almost just as well with faster training time.
- **Finetuning**: Training from a checkpoint after pretrain provides better results. 

## Dependencies

Key packages (see `requirements.txt` for complete list):
- PyTorch 1.8.0
- torchvision 0.9.0
- timm 0.3.2
- pandas, matplotlib for visualization
- h5py for dataset handling
- Numpy should be less than 2.0 version. 

## NOTE: ALL JOBS WERE RUN ON SLURM!

---

*This work builds upon the original [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) paper by He et al.*
