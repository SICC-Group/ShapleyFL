# Shapley-Guided Adaptive Sampling for Federated Materials Learning

ShapleyFL studies adaptive sampling for federated materials property prediction.

Formation-energy prediction is the application implemented in this repository. The continuous regression target is `formation_energy_per_atom` (eV/atom). Four simulated clients sample from four formation-energy intervals defined using the training targets. The `label_class` column marks these intervals for sampling; it is not a classification target.

## Data

For this formation-energy application, the repository includes a fixed processed dataset in `data/processed_data/`.

| File or directory | Contents |
| --- | --- |
| `train.csv`, `val.csv`, `test.csv` | 16,006 training, 2,001 validation, and 1,993 test records. |
| `clients/non_iid_label/client_0.csv`–`client_3.csv` | The training records partitioned among four simulated clients. About 55% of each client's records come from its dominant stratum. This is the only client partition included in the repository. |
| `preprocessing.json` | Feature columns, imputation and standardization parameters fitted on training data, and training-derived stratum boundaries. |
| `test_distributions/test_1.csv`–`test_6.csv` | Six fixed test subsets of 800 records each; `test_distributions/manifest.json` describes their sampling. |

T1 is balanced across the four strata. T2–T5 each contain 55% from strata 0–3, respectively. T6 contains 40% from stratum 0 and 40% from stratum 3. All six subsets come from the same held-out test pool and may overlap with one another; they are not independent test cohorts.

## Run the formation-energy case study

From the repository root, install the dependencies and run the RL method:

```powershell
python -m pip install -r requirements.txt
python main.py --mode sampling --sampling-method rl
```

To run the natural-distribution baseline on its own:

```powershell
python main.py --mode sampling --baseline-only
```

`baseline_run` defaults to `None`. If no matching baseline cache exists, the runner computes the baseline. The main hyperparameters are in `config.py`.

## Main files

- `main.py` and `sampling_runner.py`: entry point, RL training, and the natural-distribution baseline.
- `sampling.py` and `sampling_policy.py`: fixed-budget stratum sampling, Shapley calculations, and policy updates.
- `dataset.py` and `models.py`: processed-data loading, predictor, and metrics.
- `config.py`: experiment settings.
- `single_category_baseline.py`: four single-stratum baselines; it computes the natural baseline by default or can reuse a completed run.
