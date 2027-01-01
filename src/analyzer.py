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

dataset = load_dataset()

def get_dataset_info():
    info = pd.DataFrame({
        "dtype": dataset.dtypes,
        "missing_values": dataset.isna().sum(),
        "missing_percentage": round((dataset.isna().mean() * 100)),
        "count": dataset.count(),
        "Unique values": dataset.nunique()
    })
    info["dtype"] = info["dtype"].astype(str)
    info = info.sort_values("dtype")

    print(f"""Info about dataset:\n
        Columns: {len(dataset.columns)}\n
        Rows: {len(dataset)}\n
        Memory: {round(dataset.memory_usage(deep=True).sum() / 1024**2)} MB\n
        {info.to_string()}""")

def get_column_statistics():
    statistics = pd.DataFrame({
        "Mean": dataset.mean(numeric_only=True),
        "Median": dataset.median(numeric_only=True),
        "Standard deviation": dataset.std(numeric_only=True),
        "Minimum": dataset.min(numeric_only=True),
        "Maximum": dataset.max(numeric_only=True),
        "Q25%": dataset.select_dtypes(exclude=bool).quantile(0.25, numeric_only=True),
        "Q50%": dataset.select_dtypes(exclude=bool).quantile(0.5, numeric_only=True),
        "Q75%": dataset.select_dtypes(exclude=bool).quantile(0.75, numeric_only=True)
    })

    print(f"Statistics of dataset:\n{statistics.to_string()}")

def detect_data_issues():
    get_duplications()
    get_constant_columns()
    get_potential_categorical_columns()

def get_duplications():
    duplications = dataset.duplicated().sum()

    print(f"In the dataset there's {duplications} duplications")

def get_constant_columns():
    unique_counts = dataset.nunique()
    
    print(f"Constant columns: {unique_counts[unique_counts == 1].index.tolist()}")

def get_potential_categorical_columns():
    categorical_treshold = analyzer_conf["categorical_treshold"]
    unique_counts = dataset.nunique()
    potential_categorical_columns = unique_counts[unique_counts <= categorical_treshold]

    print(f"Can be categorical column:\n{potential_categorical_columns}")

def get_correlation():
    correlation_treshold = analyzer_conf["correlation_treshold"]

    correlation = dataset.corr(numeric_only=True)
    mask = np.triu(np.ones(correlation.shape), k=1).astype(bool)
    correlation_filtered = correlation.where(
        mask & (correlation.abs() > correlation_treshold)
    )
    correlation_pairs = correlation_filtered.stack().reset_index().dropna()
    correlation_pairs.columns = ["column_1", "column_2", "correlation"]

    print(f"Correlation pairs:\n{correlation_pairs.to_string()}")

def main():
    detect_data_issues()

if __name__ == "__main__":
    main()