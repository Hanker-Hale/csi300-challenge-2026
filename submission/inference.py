"""Submission inference entry point (CSI 300 index-enhancement challenge).

Implements the interface required by the submission guide:

    class InferenceModel:
        def __init__(self, model_dir: str)
        def predict(self, as_of_date: str, data: dict[str, pd.DataFrame]) -> pd.DataFrame

Everything the model needs (weights, feature lists, fill statistics) is loaded
once in ``__init__`` from ``model_dir``.  ``predict`` performs no fitting and
reads nothing outside the ``data`` argument; it only uses information up to
``as_of_date``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:  # imported as a package (e.g. ``python -m submission.inference``)
    from .pipeline import CODE, DATE, build_features, merge_tables, normalise_table
except ImportError:  # the platform loads inference.py as a top-level module
    from pipeline import CODE, DATE, build_features, merge_tables, normalise_table


class InferenceModel:
    def __init__(self, model_dir: str):
        directory = Path(model_dir)
        self.metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        self.feature_medians = self.metadata.get("feature_medians") or {}
        self.models = []
        for entry in self.metadata["models"]:
            kind = entry.get("kind")
            if kind == "lightgbm":
                import lightgbm as lgb

                model = lgb.Booster(model_file=str(directory / entry["file"]))
                model_features = list(model.feature_name())
            elif kind == "catboost":
                from catboost import CatBoost

                model = CatBoost()
                model.load_model(str(directory / entry["file"]))
                model_features = list(model.feature_names_)
            else:
                raise ValueError(f"unsupported model kind: {kind}")
            expected = entry.get("features_list")
            if expected is not None and list(expected) != model_features:
                raise ValueError(f"metadata feature list does not match {entry['file']}")
            self.models.append((model, model_features, float(entry.get("weight", 1.0))))
        if not self.models:
            raise ValueError("metadata.json contains no models")
        total = sum(weight for _, _, weight in self.models)
        self.models = [(model, columns, weight / total) for model, columns, weight in self.models]
        self._catboost_pool = None
        if any(entry.get("kind") == "catboost" for entry in self.metadata["models"]):
            from catboost import Pool  # noqa: F401  (import check: dependency must exist)

            self._catboost_pool = Pool

    @staticmethod
    def _table_day(table: pd.DataFrame, day: int) -> pd.DataFrame:
        frame = normalise_table(table)
        return frame.loc[frame[DATE].eq(day)]

    def _score_day(self, day: int, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        barra = self._table_day(data["Barra_factor"], day)
        if barra.empty:
            raise ValueError(f"Barra_factor has no rows for {day}")
        universe = barra[[DATE, CODE]].copy()
        industry = None
        if "HS300_industry" in data:
            industry = normalise_table(data["HS300_industry"])

        # Building every rolling / EWM feature for the whole history window is the
        # expensive part, so the result is memoised for the day it was built for.
        # This is a pure speed optimisation: the cached frame covers exactly the
        # same as-of window and is discarded as soon as another day is scored, so
        # no information from a later day can ever leak into an earlier one.
        cached = getattr(self, "_feature_cache", None)
        if cached is not None and cached[0] == day:
            features = cached[1]
        else:
            merged = merge_tables(
                normalise_table(data["Barra_factor"]),
                normalise_table(data["Factor33_winsor"]),
                normalise_table(data["MarketData"]),
                None,
            )
            merged = merged.loc[merged[DATE] <= day].copy()
            features, _ = build_features(merged, industry)
            self._feature_cache = (day, features)

        today = features.loc[features[DATE].eq(day)].copy()
        today = today.loc[today[CODE].isin(set(universe[CODE]))]
        if today.empty:
            return pd.DataFrame(columns=["date", "code", "score"])
        if self.feature_medians:
            today = today.fillna({k: v for k, v in self.feature_medians.items() if k in today.columns})

        scores = np.zeros(len(today), dtype=float)
        for booster, columns, weight in self.models:
            missing = [c for c in columns if c not in today.columns]
            if missing:
                raise ValueError(f"features missing at inference time: {missing[:5]}")
            matrix = today[columns].astype("float32").replace([np.inf, -np.inf], np.nan)
            raw = np.asarray(booster.predict(matrix), dtype=float)
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            scores += weight * pd.Series(raw).rank(pct=True).to_numpy()
        return today.assign(score=scores)

    def predict(self, as_of_date: str, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        day = int(str(as_of_date).replace("-", ""))
        prepared = self._score_day(day, data)
        if prepared.empty:  # never hand the platform an empty frame
            prepared = normalise_table(data["Barra_factor"]).loc[lambda f: f[DATE].eq(day), [DATE, CODE]].copy()
            prepared["score"] = 0.0
        scores = np.asarray(prepared["score"], dtype=float)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        return pd.DataFrame({
            "date": str(as_of_date),
            "code": prepared[CODE].astype(str).to_numpy(),
            "score": scores,
        })
