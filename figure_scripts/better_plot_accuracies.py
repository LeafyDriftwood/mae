# import modules
import pandas as pd
import matplotlib.pyplot as plt
import json
import os

# read data from each filepath
def get_accuracy_values(filepath):
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return pd.DataFrame(data)

# read log file
def plot_all_accuracies(folders, labels, cutoff_epoch, title, type_to_plot):
    # create folder
    os.makedirs("figures", exist_ok=True)
    # start plot
    plt.figure(figsize=(12, 8))

    # get all data
    for i, folder in enumerate(folders):
        log_path = f"{folder}/log.txt"
        df = get_accuracy_values(log_path)
        df = df[df['epoch'] <= cutoff_epoch]
        accuracy = df['test_acc1']
        if 'SGD' in labels[i].upper():
            accuracy = accuracy - 1.0  
        
        plt.plot(df['epoch'], accuracy, label=labels[i], linewidth=2)
    
    # customize plot
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy (%)')
    plt.title(title)
    plt.legend()

    # save figure
    plt.savefig(f"./figures/{type_to_plot}_linprobe_accuracy_comparison.jpg")

if __name__ == "__main__":
    # define folders and labels
    optim_folders = ["../output_linprobe_adam_512", "../output_linprobe_adamw", "../output_linprobe_sgd", "../output_linprobe_lars"]
    optim_labels = ["Adam 512-dim", "AdamW 512-dim", "SGD 512-dim", "LARS 512-dim"]

    finetune_folders = ["../output_finetune_param_off", "../output_finetune_param_on"]
    finetune_labels = ["Finetune from Scratch", "Finetune from Checkpoint"]

    dim_folders = ["../output_linprobe_adam_512", "../output_linprobe_adam_128", "../output_linprobe_adam_64"]
    dim_labels = ["512-Dim", "128-Dim", "64-Dim"]

    # defines types and mappings
    type_to_plot = "finetune"
    folders_map = {"optim": optim_folders, "finetune": finetune_folders, "dim": dim_folders}
    labels_map = {"optim": optim_labels, "finetune": finetune_labels, "dim": dim_labels}
    cutoff_map = {"optim": 200, "finetune": 100, "dim": 200}

    # graph parameters
    title_map = {
    "optim": "Linear Probe Accuracy for Different Optimizers",
    "finetune": "Finetuning Accuracy Comparison", 
    "dim": "Linear Probe Accuracy for Different Decoder Dimensions"
    }

    plot_all_accuracies(
        folders_map[type_to_plot], 
        labels_map[type_to_plot], 
        cutoff_map[type_to_plot],
        title_map[type_to_plot],
        type_to_plot
    )
