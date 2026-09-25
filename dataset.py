"""Load only preprocessed feature columns; the test set is deliberately lazy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


class MaterialData:
    def __init__(self, frame, features, clusters, target_column,
                 group_column="cluster_id"):
        if frame.empty or not frame.sample_id.is_unique:
            raise ValueError("Dataset is empty or contains duplicate sample IDs")
        self.frame = frame.reset_index(drop=True)
        self.target_column = target_column
        if target_column not in frame:
            raise ValueError(f"Missing target column: {target_column}")
        self.x = torch.tensor(frame[features].to_numpy(dtype=np.float32))
        self.y = torch.tensor(frame[target_column].to_numpy(dtype=np.float32))
        if group_column not in frame:
            raise ValueError(f"Missing sampling group column: {group_column}")
        ids = frame[group_column].to_numpy(dtype=float)
        if not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all():
            raise ValueError("Invalid cluster IDs")
        self.groups = torch.tensor(ids, dtype=torch.long)
        if (self.groups < 0).any() or (self.groups >= clusters).any():
            raise ValueError("Cluster ID outside preprocessing schema")
        if not torch.isfinite(self.x).all() or not torch.isfinite(self.y).all():
            raise ValueError("Nonfinite features or target")


class DataBundle:
    def __init__(self, folder, partition="non_iid_label"):
        self.folder = Path(folder)
        self.partition = partition
        self.schema = json.loads((self.folder / "preprocessing.json").read_text(encoding="utf-8"))
        if not self.schema["csv_features_are_standardized"]:
            raise ValueError("This runner expects the standardized processed CSV files")
        self.features = self.schema["feature_columns"]
        self.target_column = self.schema["target_column"]
        partition_schema = self.schema.get("sampling_partitions", {}).get(partition)
        if partition_schema is None:
            raise ValueError(f"Unknown data partition: {partition}")
        self.group_column = partition_schema["group_column"]
        self.clusters = int(partition_schema["classes"])
        self.target_scale = float(self.schema["target_std_train_ddof0"])
        self.target_mean = float(self.schema["target_mean_train"])
        if not np.isfinite(self.target_scale) or self.target_scale < 0:
            raise ValueError("Training target standard deviation must be finite and nonnegative")
        self.train = self.read(self.folder / "train.csv")
        self.val = self.read(self.folder / "val.csv")
        self._assert_disjoint(self.train, self.val)
        paths = sorted((self.folder / "clients" / partition).glob("client_*.csv"),
                       key=lambda p: int(p.stem.split("_")[-1]))
        if not paths:
            raise ValueError("No client CSV files found")
        self.clients = [self.read(p) for p in paths]
        merged = pd.concat([c.frame for c in self.clients])
        if not merged.sample_id.is_unique or set(merged.sample_id) != set(self.train.frame.sample_id):
            raise ValueError("Client files must partition the training pool exactly once")
        columns = self.features + [self.target_column, "label_class", "composition_group"]
        pd.testing.assert_frame_equal(
            merged.set_index("sample_id")[columns].sort_index(),
            self.train.frame.set_index("sample_id")[columns].sort_index(), check_exact=False)

    def read(self, path):
        return MaterialData(pd.read_csv(path, keep_default_na=False), self.features, self.clusters,
                            self.target_column, self.group_column)

    @staticmethod
    def _assert_disjoint(left, right):
        if set(left.frame.composition_group) & set(right.frame.composition_group):
            raise ValueError("Composition leakage between datasets")

    def test(self):
        data = self.read(self.folder / "test.csv")
        self._assert_disjoint(data, self.train)
        self._assert_disjoint(data, self.val)
        return data

    def searchable_features(self):
        """Remove training-constant columns only; never inspect validation/test."""
        varying = self.train.frame[self.features].nunique().to_numpy() > 1
        return np.flatnonzero(varying).tolist()
