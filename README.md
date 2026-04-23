# Model Comparison CLI

A production-ready command-line tool to evaluate and compare machine learning models for churn prediction using stratified cross-validation.

## Setup
```bash
source setup.sh
```

## Usage

Run the script directly from your terminal:

```bash
python compare_models.py --data-path <path_to_csv> [options]
```


## Arguments

| Argument | Type | Description |
| :--- | :--- | :--- |
| `--data-path` | Required | Path to the input dataset (CSV). |
| `--output-dir`| Optional | Directory to save results and plots (Default: `./output`). |
| `--n-folds`   | Optional | Number of cross-validation folds (Default: 5). |
| `--random-seed`| Optional | Random seed for reproducibility (Default: 42). |
| `--dry-run`   | Flag | Validates data and prints configuration without training models. |

## Examples

**Standard Pipeline Execution:**
```bash
python compare_models.py --data-path data/telecom_churn.csv --output-dir ./results
```

**Configuration Validation (Dry Run):**
```bash
python compare_models.py --data-path data/telecom_churn.csv --dry-run
```

## Outputs
After a full run, the following artifacts are generated in the output directory:
* `metrics.csv`: Detailed performance metrics for all 6 model configurations.
* `best_model.joblib`: The serialized model with the highest PR-AUC.
* `pr_curves.png`: Precision-Recall visualization for model comparison.
* `calibration.png`: Calibration curves for assessing probability reliability.
```