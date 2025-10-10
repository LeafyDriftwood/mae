# import libraries
import pandas as pd
import matplotlib.pyplot as plt
import json
import os

# read data from each filepath
def get_loss_values(filepath):
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return pd.DataFrame(data)

# read log file
def plot_all_loss_values(folders, labels): 
    # create folder
    os.makedirs("figures", exist_ok=True)
    # start plot
    plt.figure(figsize=(12, 8))

    # get all data
    for i, folder in enumerate(folders):
        log_path = f"{folder}/log.txt"
        df = get_loss_values(log_path)
        plt.plot(df['epoch'], df['train_loss'], label=labels[i], linewidth=2)
    
    # customize plot
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss (log)')
    plt.yscale('log') 
    plt.title('MAE Pretraining Loss for Different Latent Dimensions')
    plt.legend()

    # save figure
    plt.savefig("./figures/mae_pretrain_combined_loss_comparison.jpg")



if __name__ == "__main__":
    folders = ["../output_mae_adam_64", "../output_mae_adam_128", "../output_mae_adam_512"]
    labels = ["64-dim", "128-dim", "512-dim"]
    plot_all_loss_values(folders, labels)
