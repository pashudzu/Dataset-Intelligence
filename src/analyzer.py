import pandas as pd
import yaml
import os
from loader import load_dataset

base_dir = os.path.abspath(os.path.dirname(__file__))
project_dir = os.path.dirname(base_dir)
with open(os.path.join(project_dir, "config.yaml")) as file:
    config = yaml.safe_load(file)
analyzer_conf = config["analyzer"]

def analyze_dataset(dataset: pd.DataFrame, correlation_treshold: float, categorical_treshold: int):
    info = pd.DataFrame({
        "dtype": dataset.dtypes,
        "missing_values": dataset.isna().sum(),
        "missing_percentage": round((dataset.isna().mean() * 100)),
        "count": dataset.count(),
        "mean_for_numeric": dataset.mean(numeric_only=True)
    })
    info["dtype"] = info["dtype"].astype(str)
    info = info.sort_values("dtype")
    correlation = dataset.corr(numeric_only=True)
    correlation = correlation[correlation.abs() > correlation_treshold]
    correlation = correlation.dropna()
    unique_counts = dataset.nunique()
    potential_categorical_columns = unique_counts[unique_counts <= categorical_treshold]
    duplications = dataset.duplicated().sum()

    print(f"Info about dataset:\n{info.to_string()}")
    print(f"Correlations:\n{correlation}")
    print(f"Can be categorical column:\n{potential_categorical_columns}")
    print(f"In the dataset there's {duplications} duplications")
    print(f"Constant columns: {unique_counts[unique_counts <= 1].index.tolist()}")

def main():
    correlation_treshold = analyzer_conf["correlation_treshold"]
    categorical_treshold = analyzer_conf["categorical_treshold"]
    dataset = load_dataset()
    
    analyze_dataset(dataset, correlation_treshold=correlation_treshold, categorical_treshold=categorical_treshold)

if __name__ == "__main__":
    main()