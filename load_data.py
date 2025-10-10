"""
Galaxy10 Dataset Loader for MAE Training

Labels list
0 : Disturbed Galaxies
1: Merging Galaxies
2: Round Smooth Galaxies
3: In-between Round Smooth Galaxies
4: Cigar Shaped Smooth Galaxies
5: Barred Spiral Galaxies
6 : Unbarred Tight Spiral Galaxies
7 : Unbarred Loose Spiral Galaxies
8 : Edge-on Galaxies without Bulge
9 : Edge-on Galaxies with Bulge
"""

# import modules
from datasets import load_dataset
import os

def load_data(data_dir="./galaxy_data"):

    # load data
    print("Loading dataset...")
    ds = load_dataset("matthieulel/galaxy10_decals")
    
    # define folder locations
    train_data_path = os.path.join(data_dir, "train")
    val_data_path = os.path.join(data_dir, "val")

    # create folders
    print("Creating folder structure...")
    for class_id in range(10):
        os.makedirs(os.path.join(train_data_path, f"class_{class_id}"), exist_ok=True)
        os.makedirs(os.path.join(val_data_path, f"class_{class_id}"), exist_ok=True)

    # add data to folders
    splits = {"train": train_data_path, "test": val_data_path}
    for split in splits: 
        print(f"Saving {split} images to folders...")
        for i, sample in enumerate(ds[split]):
            img = sample['image']
            label = sample['label'] 
            filepath = os.path.join(splits[split], f"class_{label}", f"{split}_{i}.jpg")
            img.save(filepath)

    print("Done saving images!")


if __name__ == "__main__":
    load_data()
