import pandas as pd
import numpy as np
import yaml
import os
from loader import load_dataset

base_dir = os.path.abspath(os.path.dirname(__file__))
project_dir = os.path.dirname(base_dir)
with open(os.path.join(project_dir, "config.yaml")) as file:
    config = yaml.safe_load(file)
analyzer_conf = config["analyzer"]

def analyze_dataset():
    correlation_treshold = analyzer_conf["correlation_treshold"]
    categorical_treshold = analyzer_conf["categorical_treshold"]
    dataset = load_dataset()

    info = pd.DataFrame({
        "dtype": dataset.dtypes,
        "missing_values": dataset.isna().sum(),
        "missing_percentage": round((dataset.isna().mean() * 100)),
        "count": dataset.count()
    })
    info["dtype"] = info["dtype"].astype(str)
    info = info.sort_values("dtype")
    correlation = dataset.corr(numeric_only=True)
    mask = np.triu(np.ones(correlation.shape), k=1).astype(bool)
    correlation_filtered = correlation.where(
        mask & (correlation.abs() > correlation_treshold)
    )
    correlation_pairs = correlation_filtered.stack().reset_index().dropna()
    correlation_pairs.columns = ["column_1", "column_2", "correlation"]
    unique_counts = dataset.nunique()
    potential_categorical_columns = unique_counts[unique_counts <= categorical_treshold]
    duplications = dataset.duplicated().sum()

    print(f"""Info about dataset:\n
        Columns: {len(dataset.columns)}\n
        Rows: {len(dataset)}\n
        Memory: {round(dataset.memory_usage(deep=True).sum() / 1024**2)} MB\n
        {info.to_string()}""")
    print(f"Correlations:\n{correlation_pairs.to_string()}")
    print(f"Can be categorical column:\n{potential_categorical_columns}")
    print(f"In the dataset there's {duplications} duplications")
    print(f"Constant columns: {unique_counts[unique_counts <= 1].index.tolist()}")

def main():
    analyze_dataset()

if __name__ == "__main__":
    main()