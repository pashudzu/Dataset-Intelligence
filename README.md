# AI Jobs Dataset Analyzer

A Python tool for downloading and performing initial exploratory data analysis (EDA) on the AI Jobs dataset from Kaggle. It provides a quick summary of dataset structure, correlations, potential categorical features, duplicates, and constant columns.

## Features

- **Automatic dataset download** from Kaggle via `kagglehub`
- **Configurable analysis** through a YAML configuration file
- **Data profiling**, including:
  - Column data types and counts
  - Missing value counts
  - Numeric column means
  - Correlation matrix filtered by a threshold
  - Potential categorical columns (based on unique value count)
  - Duplicate row detection
  - Constant column detection

## Requirements

- Python 3.8+
- Dependencies:
  - `numpy`
  - `pandas`
  - `kagglehub`
  - `pyyaml`

Install dependencies:

```bash
pip install numpy pandas kagglehub pyyaml
```

> **Note:** `kagglehub` requires Kaggle API credentials to be configured. See the [kagglehub documentation](https://github.com/Kaggle/kagglehub) for setup instructions.

## Project Structure

```
.
├── main.py                  # Main script
├── dataset_info.yaml        # Configuration file
└── README.md
```

## Configuration

Create a `dataset_info.yaml` file in the project root with the following structure:

```yaml
dataset_download_url: "username/dataset-name"   # Kaggle dataset identifier
correlation_treshold: 0.6                        # Minimum absolute correlation to display
categorical_treshold: 100                        # Max unique values to consider a column categorical
```

### Parameters

| Parameter | Description |
|-----------|-------------|
| `dataset_download_url` | Kaggle dataset handle (e.g., `"username/dataset-name"`) |
| `correlation_treshold` | Correlation values with absolute value below this threshold are filtered out |
| `categorical_treshold` | Columns with unique value count ≤ this value are flagged as potentially categorical |

> ⚠️ Note: The key names use the spelling `treshold` (not `threshold`) — make sure your YAML matches this spelling, as the script reads these exact keys.

## Usage

1. Configure your `dataset_info.yaml` file (see above).
2. Ensure Kaggle credentials are set up for `kagglehub`.
3. Run the script:

```bash
python main.py
```

## Example Output

The script prints:

```
Info about dataset:
                          dtype  types  count  mean_for_numeric
column_name              float64      0   1000             42.5
...

Correlations:
           col_a     col_b
col_a     1.000000  0.732145
col_b     0.732145  1.000000

Can be categorical:
column_name    5
dtype: int64

In the dataset there's 3 duplications
There's 0    0
dtype: int64 constant columns
```

### Output Sections

- **Info about dataset** — per-column summary: dtype, missing values count, non-null count, and mean (for numeric columns)
- **Correlations** — correlation matrix restricted to absolute values above the threshold, with NaN rows/columns dropped
- **Can be categorical** — columns with unique value count ≤ `categorical_treshold`
- **Duplications** — total number of duplicate rows
- **Constant columns** — count/indicator of columns with only one unique value

## How It Works

1. **`download_dataset()`** — reads the dataset URL from the YAML config and downloads it using `kagglehub`, returning the local path.
2. **`analyze_dataset()`** — takes a pandas DataFrame and thresholds, and prints the EDA summary.
3. **`main()`** — orchestrates the download, loads `ai_jobs.csv`, and triggers the analysis.

## Customization

- **Change the dataset file:** Update the `"ai_jobs.csv"` filename in `main()` if your dataset contains a differently named CSV.
- **Add analysis steps:** Extend `analyze_dataset()` with additional profiling logic (e.g., value distributions, outliers).
- **Tune thresholds:** Adjust `correlation_treshold` and `categorical_treshold` in `dataset_info.yaml` to control sensitivity.

## Limitations & Notes

- The script currently loads a hardcoded CSV file name (`ai_jobs.csv`).
- Correlation filtering uses `dropna()`, which may remove rows/columns with no strong correlations; the resulting matrix can appear sparse.
- Constant column detection relies on `unique_counts <= 1`; if the dataset is empty, results may be misleading.
- The `info` DataFrame assigns `mean_for_numeric` to all rows, leaving non-numeric entries as `NaN`.
- Threshold key names use `treshold` (typo) — keep this consistent between code and YAML.

## License

This project is provided as-is for educational and exploratory purposes. Please respect the licensing terms of the original Kaggle dataset.