import pandas as pd
import kagglehub
import yaml
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(base_dir)
config_path = os.path.join(project_dir, "config.yaml")
with open(config_path, "r") as file:
    config = yaml.safe_load(file)
data_conf = config["dataset"]

def download_dataset():
    url = data_conf["kaggle_download_url"]
    path = kagglehub.dataset_download(url)
    print(path)

    return path

def load_dataset():
    dataset_path = download_dataset()
    columns = data_conf["columns"]
    rows = data_conf["rows"]
    separator = data_conf["separator"]
    encoding = data_conf["encoding"]

    dataset = pd.read_csv(os.path.join(dataset_path, "ai_jobs.csv"), sep=separator, encoding=encoding)
    if columns:
        dataset = dataset[columns]
    if rows:
        dataset = dataset.iloc[rows]

    saving_file_name = data_conf["saving_file_name"]
    saving_file_path = os.path.join(project_dir, "data", "raw", saving_file_name)

    os.makedirs(os.path.dirname(saving_file_path), exist_ok=True)
    dataset.to_csv(saving_file_path)

    return dataset

def main():
    dataset = load_dataset()
    print(dataset.head())

if __name__ == "__main__":
    main()