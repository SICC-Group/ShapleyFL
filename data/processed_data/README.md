# Processed formation-energy regression data

This repository includes a fixed processed data snapshot under this directory. The original raw source file and the scripts that regenerate the split are not included.

The target is continuous `formation_energy_per_atom` in eV/atom. `label_class` is metadata used for sampling strata, not a classification target. Features were imputed and standardized using training rows only; do not fit another scaler.

`train.csv` contains the training pool; `clients/non_iid_label/` partitions it across four simulated clients. `val.csv` is used for policy feedback. `test.csv` is held out, and `test_distributions/` contains six overlapping offline evaluation subsets.

| Split | Rows | Composition groups |
| --- | ---: | ---: |
| train | 16006 | 15812 |
| val | 2001 | 1977 |
| test | 1993 | 1977 |

See `preprocessing.json`, `label_summary.csv`, `client_label_summary.csv`, and `test_distributions/manifest.json` for feature preprocessing and split metadata.
