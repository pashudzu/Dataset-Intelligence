import numpy as np
import pandas as pd
import kagglehub
import yaml
import os

with open("dataset_info.yaml", "r") as file:
    data_conf = yaml.safe_load(file)

def download_dataset():
    url = data_conf["dataset_download_url"]
    path = kagglehub.dataset_download(url)
    print(path)

    return path

def main():
    dataset_path = download_dataset()

    dataset = pd.read_csv(os.path.join(dataset_path, "ai_jobs.csv"))
    print(dataset.head())

if __name__ == "__main__":
    main()