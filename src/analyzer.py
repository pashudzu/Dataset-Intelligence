import pandas as pd
import yaml
import os

base_dir = os.path.abspath(os.path.dirname(__file__))
project_dir = os.path.dirname(base_dir)
with open(os.path.join(project_dir, "config.yaml")) as file:
    config = yaml.safe_load(file)
analyzer_conf = config["analyzer"]

def analyze_dataset(dataset: pd.DataFrame, correlation_treshold: float, categorical_treshold: int):
    info = pd.DataFrame({
        "dtype": dataset.dtypes,
        "types": dataset.isna().sum(),
        "count": dataset.count(),
        "mean_for_numeric": dataset.mean(numeric_only=True)
    })
    info["dtype"] = info["dtype"].astype(str)
    info = info.sort_values("dtype")
    correlation = dataset.corr(numeric_only=True)
    correlation = correlation[correlation.abs() > correlation_treshold]
    correlation = correlation.dropna()
    unique_counts = dataset.nunique()
    categorical = unique_counts[unique_counts <= categorical_treshold]
    duplications = dataset.duplicated().sum()

    print(f"Info about dataset:\n{info.to_string()}")
    print(f"Correlations:\n{correlation}")
    print(f"Can be categorical:\n{categorical}")
    print(f"In the dataset there's {duplications} duplications")
    print(f"There's {unique_counts <= 1} constant columns")

def main():
    correlation_treshold = analyzer_conf["correlation_treshold"]
    categorical_treshold = analyzer_conf["categorical_treshold"]
    dataset_path = os.path.join(project_dir, "data", "raw", config["dataset"]["saving_file_name"])

    if not os.path.isfile(dataset_path):
        print("Dataset haven't been downloaded and saved yet. Launch loader.py first.")
        raise

    dataset = pd.read_csv(dataset_path)
    
    analyze_dataset(dataset, correlation_treshold=correlation_treshold, categorical_treshold=categorical_treshold)

if __name__ == "__main__":
    main()