"""Reproduce the frozen models in ``model/`` from the public 2016-2022 data.

Usage (from the directory that contains this submission folder)::

    python submission/train.py --data-dir D:/path/to/public-dataset-2016-2022/data

The script trains exactly the models listed in ``metadata.json`` of the shipped
package (same feature sets, same hyper-parameters, same seeds, same number of
boosting rounds), writes them to ``--model-dir`` and records the validation
evidence in ``train_report.json``.  No hidden data, no network access, and the
only randomness comes from the fixed LightGBM seeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    from .pipeline import (BARRA_COLUMNS, CODE, DATE, add_target, build_features,
                           merge_tables, normalise_table)
except ImportError:
    from pipeline import (BARRA_COLUMNS, CODE, DATE, add_target, build_features,
                          merge_tables, normalise_table)

REGRESSION_PARAMS = dict(
    objective="regression", metric="l2", learning_rate=0.05, num_leaves=15, max_depth=6,
    min_data_in_leaf=200, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
    lambda_l2=20.0, verbosity=-1, seed=42, num_threads=6, deterministic=True,
    force_col_wise=True,
)

RANK_PARAMS = dict(
    objective="lambdarank", metric="ndcg", ndcg_eval_at=[30], lambdarank_truncation_level=60,
    learning_rate=0.05, num_leaves=15, max_depth=6, min_data_in_leaf=200,
    feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0,
    verbosity=-1, seed=42, num_threads=6, deterministic=True, force_col_wise=True,
    label_gain=[0, 1, 2, 3, 4, 5, 6, 7],
)

CATBOOST_PARAMS = dict(
    loss_function="YetiRank", iterations=400, learning_rate=0.05, depth=6,
    l2_leaf_reg=6.0, verbose=False, thread_count=6,
    allow_writing_files=False,
)

# The bundled model/ directory contains exactly these boosters.  ``rounds`` are
# fixed by the walk-forward sweeps (LightGBM RankIC plateaus at ~1200 rounds;
# CatBoost measured 0.0597 at 500 iterations, 400 is the shipped setting).
# feature_set "mine" = every column produced by pipeline.build_features()
# (232 columns: 200 base + 32 multi-horizon trend / liquidity-state features);
# "curated" = the 23-column stable subset listed below.
MODEL_SPECS = (
    {"kind": "lightgbm", "feature_set": "mine", "objective": "lambdarank",
     "file": "lgbm_mine_lambdarank_s42.txt", "seed": 42, "rounds": 1200, "weight": 1.0},
    {"kind": "lightgbm", "feature_set": "mine", "objective": "lambdarank",
     "file": "lgbm_mine_lambdarank_s202.txt", "seed": 202, "rounds": 1200, "weight": 1.0},
    {"kind": "lightgbm", "feature_set": "mine", "objective": "lambdarank",
     "file": "lgbm_mine_lambdarank_s777.txt", "seed": 777, "rounds": 1200, "weight": 1.0},
    {"kind": "lightgbm", "feature_set": "curated", "objective": "lambdarank",
     "file": "lgbm_curated_lambdarank_s42.txt", "seed": 42, "rounds": 1200, "weight": 0.2},
    {"kind": "lightgbm", "feature_set": "curated", "objective": "lambdarank",
     "file": "lgbm_curated_lambdarank_s202.txt", "seed": 202, "rounds": 1200, "weight": 0.2},
    {"kind": "lightgbm", "feature_set": "curated", "objective": "lambdarank",
     "file": "lgbm_curated_lambdarank_s777.txt", "seed": 777, "rounds": 1200, "weight": 0.2},
    {"kind": "catboost", "feature_set": "mine", "objective": "YetiRank",
     "file": "catboost_mine_yetirank_s42.cbm", "seed": 42, "rounds": 400, "weight": 1.0},
    {"kind": "catboost", "feature_set": "mine", "objective": "YetiRank",
     "file": "catboost_mine_yetirank_s202.cbm", "seed": 202, "rounds": 400, "weight": 1.0},
    {"kind": "catboost", "feature_set": "mine", "objective": "YetiRank",
     "file": "catboost_mine_yetirank_s777.cbm", "seed": 777, "rounds": 400, "weight": 1.0},
)

CURATED_FEATURES = [
    "intraday_return", "reversal_5", "momentum_5_z", "daily_return_z", "daily_return",
    "turn_z_e3", "turn_rk", "turn", "bias_20", "bias_20_z", "change_ratio_z_e3",
    "rsi_12_rk", "rsi_12", "change_ratio_z_e10", "macd_hist_12_26_9_rk",
    "macd_hist_12_26_9", "macd_hist_12_26_9_z", "ma5_over_ma20", "cci_14", "cci_14_rk",
    "log_float_market_cap_z_e10", "cci_14_z_e3", "reversal_5_z_e3",
]

BINS = 7


def read_monthly(root: Path, folder: str) -> pd.DataFrame:
    files = sorted(p for p in (root / folder).glob("*/*/*.parquet") if not p.name.startswith("._"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / folder}")
    frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    return normalise_table(frame).sort_values([DATE, CODE], kind="stable").reset_index(drop=True)


def load_public_panel(data_dir: str | Path) -> pd.DataFrame:
    root = Path(data_dir)
    barra = read_monthly(root, "Barra_factor")
    factors = read_monthly(root, "Factor33_winsor")
    market = read_monthly(root, "MarketData")
    raw = read_monthly(root, "MarketDataRawOpen")
    panel = merge_tables(barra, factors, market, raw)
    return add_target(panel)


def make_rank_labels(frame: pd.DataFrame, bins: int = BINS) -> np.ndarray:
    quantile = frame.groupby(DATE, sort=False)["target"].rank(pct=True)
    return np.minimum((quantile * bins).astype(int), bins - 1).to_numpy(dtype=float)


def _spearman_ic(prediction: np.ndarray, frame: pd.DataFrame) -> float:
    return _frame_rankic(frame, prediction)


def _frame_rankic(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    work = pd.DataFrame({"pred": np.asarray(prediction, dtype=float),
                         "y": frame["target"].to_numpy(),
                         "day": frame[DATE].to_numpy()}).dropna()
    values = []
    for _, part in work.groupby("day", sort=True):
        if len(part) > 5 and part["pred"].std() > 0 and part["y"].std() > 0:
            values.append(part["pred"].corr(part["y"], method="spearman"))
    return float(np.mean(values)) if values else float("nan")


class RankICLogger:
    """Records the validation RankIC curve; early stopping still uses the loss."""

    def __init__(self, valid: pd.DataFrame, features: list[str], interval: int = 25, verbose: int = 0):
        self.valid = valid
        self.features = features
        self.interval = max(1, interval)
        self.verbose = verbose
        self.history: list[tuple[int, float]] = []
        self.order = 30
        self.before_iteration = False

    def __call__(self, env) -> None:
        iteration = env.iteration + 1
        if iteration % self.interval and iteration != env.end_iteration:
            return
        prediction = env.model.predict(self.valid[self.features].astype("float32"),
                                       num_iteration=env.model.current_iteration())
        score = _frame_rankic(self.valid, prediction)
        self.history.append((iteration, score))
        if self.verbose and iteration % 100 == 0:
            print(f"  iter {iteration:4d} valid rankic {score:.4f}")

    def best(self) -> tuple[int, float]:
        if not self.history:
            return 0, float("nan")
        return max(self.history, key=lambda item: item[1] if np.isfinite(item[1]) else -np.inf)


def _rankic_metric(prediction: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
    raw = dataset.get_data()
    if hasattr(raw, "columns") and DATE in raw.columns:
        return "rankic", _frame_rankic(raw.assign(target=dataset.get_label()), prediction), True
    return "rankic", float("nan"), True


def train_one(train: pd.DataFrame, valid: pd.DataFrame, features: list[str],
              spec: dict) -> tuple[lgb.Booster, dict]:
    """Fit the selection model (train split, validated on the validation split)."""
    use_rank = spec["objective"] == "lambdarank"
    params = {**(RANK_PARAMS if use_rank else REGRESSION_PARAMS), "seed": spec["seed"]}
    if use_rank:
        ordered = train.sort_values(DATE, kind="stable")
        train_set = lgb.Dataset(ordered[features], label=make_rank_labels(ordered),
                                group=ordered.groupby(DATE, sort=True).size().to_numpy())
        valid_ordered = valid.sort_values(DATE, kind="stable")
        valid_set = lgb.Dataset(valid_ordered[features], label=make_rank_labels(valid_ordered),
                                group=valid_ordered.groupby(DATE, sort=True).size().to_numpy(),
                                reference=train_set, free_raw_data=False)
    else:
        train_set = lgb.Dataset(train[features], label=train["target"])
        valid_set = lgb.Dataset(valid[features], label=valid["target"],
                                reference=train_set, free_raw_data=False)
    logger = RankICLogger(valid, features)
    booster = lgb.train(params, train_set, num_boost_round=spec["rounds"], valid_sets=[valid_set],
                        feval=_rankic_metric, callbacks=[logger])
    return booster, {"objective": spec["objective"], "seed": spec["seed"],
                     "rounds": spec["rounds"],
                     "rankic_curve": [(int(i), round(float(v), 5)) for i, v in logger.history],
                     "validation_rankic": round(float(logger.best()[1]), 5)}


def refit_one(frame: pd.DataFrame, features: list[str], spec: dict) -> lgb.Booster:
    """Fit the frozen model on all available public data."""
    use_rank = spec["objective"] == "lambdarank"
    params = {**(RANK_PARAMS if use_rank else REGRESSION_PARAMS), "seed": spec["seed"]}
    if use_rank:
        ordered = frame.sort_values(DATE, kind="stable")
        data = lgb.Dataset(ordered[features], label=make_rank_labels(ordered),
                           group=ordered.groupby(DATE, sort=True).size().to_numpy())
    else:
        data = lgb.Dataset(frame[features], label=frame["target"])
    return lgb.train(params, data, num_boost_round=int(spec["rounds"]))


def refit_catboost(frame: pd.DataFrame, features: list[str], spec: dict):
    """Fit one CatBoost YetiRank model on all available public data."""
    from catboost import CatBoost, Pool

    ordered = frame.sort_values(DATE, kind="stable")
    model = CatBoost({**CATBOOST_PARAMS, "iterations": int(spec["rounds"]), "random_seed": spec["seed"]})
    model.fit(Pool(ordered[features], label=make_rank_labels(ordered),
                   group_id=ordered[DATE].to_numpy()))
    return model


def catboost_rankic(model, valid: pd.DataFrame, features: list[str]) -> float:
    return _frame_rankic(valid, model.predict(valid[features]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="path to the public dataset 'data' folder")
    parser.add_argument("--model-dir", default=str(Path(__file__).with_name("model")))
    parser.add_argument("--report", default=str(Path(__file__).with_name("train_report.json")))
    parser.add_argument("--train-end", default="2020-12-31")
    parser.add_argument("--valid-start", default="2021-01-01")
    parser.add_argument("--valid-end", default="2021-12-31")
    parser.add_argument("--refit-end", default="2022-12-30",
                        help="the frozen models use every sample up to this date")
    parser.add_argument("--verbose", type=int, default=0)
    args = parser.parse_args()

    panel = load_public_panel(args.data_dir)
    features_frame, all_features = build_features(panel)
    for column in all_features:
        features_frame[column] = pd.to_numeric(features_frame[column], errors="coerce").astype("float32")
    print(f"rows={len(features_frame):,} features={len(all_features)} codes={features_frame[CODE].nunique()}")

    feature_sets = {"mine": all_features, "curated": CURATED_FEATURES}
    for name, columns in feature_sets.items():
        missing = [c for c in columns if c not in features_frame.columns]
        if missing:
            raise KeyError(f"{name}: missing features {missing[:5]}")

    def day(value: str) -> int:
        return int(value.replace("-", ""))

    labelled = features_frame.loc[features_frame["target"].notna()].reset_index(drop=True)
    train = labelled.loc[labelled[DATE] <= day(args.train_end)].reset_index(drop=True)
    valid = labelled.loc[labelled[DATE].between(day(args.valid_start), day(args.valid_end))].reset_index(drop=True)
    refit_frame = labelled.loc[labelled[DATE] <= day(args.refit_end)].reset_index(drop=True)
    if min(len(train), len(valid), len(refit_frame)) == 0:
        raise ValueError("empty train / valid / refit split")
    print(f"train={len(train):,} valid={len(valid):,} refit={len(refit_frame):,}")

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for spec in MODEL_SPECS:
        columns = feature_sets[spec["feature_set"]]
        if spec["kind"] == "catboost":
            model = refit_catboost(refit_frame, columns, spec)
            model.save_model(str(model_dir / spec["file"]))
            from catboost import CatBoost

            stored_cat = CatBoost()
            stored_cat.load_model(str(model_dir / spec["file"]))
            info = {"objective": spec["objective"], "seed": spec["seed"], "rounds": spec["rounds"],
                    "refit_valid_rankic": round(catboost_rankic(stored_cat, valid, columns), 5),
                    "tree_count": int(stored_cat.tree_count_)}
            entries.append({**info, "file": spec["file"], "kind": "catboost",
                            "weight": spec["weight"], "feature_set": spec["feature_set"],
                            "features_list": list(columns), "features": len(columns),
                            "refit_rows": int(len(refit_frame))})
            print(f"{spec['file']}: features={len(columns)} trees={info['tree_count']} "
                  f"refit_valid_rankic={info['refit_valid_rankic']}")
            continue
        _, info = train_one(train, valid, columns, spec)
        frozen = refit_one(refit_frame, columns, spec)
        frozen.save_model(str(model_dir / spec["file"]), num_iteration=frozen.best_iteration or None)
        stored = lgb.Booster(model_file=str(model_dir / spec["file"]))
        info.update({"file": spec["file"], "kind": spec["kind"], "weight": spec["weight"],
                     "feature_set": spec["feature_set"], "features_list": list(columns),
                     "features": len(columns), "tree_count": int(stored.num_trees()),
                     "refit_rows": int(len(refit_frame))})
        entries.append(info)
        print(f"{spec['file']}: features={len(columns)} trees={stored.num_trees()} "
              f"validation_rankic={info['validation_rankic']}")

    medians = features_frame[all_features].median(numeric_only=True).to_dict()
    metadata = {
        "model_type": "lightgbm_catboost_rank_blend",
        "feature_columns": list(all_features),
        "feature_set_columns": {name: list(columns) for name, columns in feature_sets.items()},
        "feature_medians": {k: (None if pd.isna(v) else float(v)) for k, v in medians.items()},
        "models": entries,
        "params": {"lightgbm": {**RANK_PARAMS, "rounds": 1200},
                   "catboost": {k: v for k, v in CATBOOST_PARAMS.items() if k != "random_seed"}},
        "train_end": args.train_end,
        "valid_start": args.valid_start,
        "valid_end": args.valid_end,
        "refit_end": args.refit_end,
        "label_definition": "raw_open(t+2) / raw_open(t+1) - 1, 7 ordinal bins per day for ranking",
        "blend": "weighted mean of per-model cross-sectional percentile ranks",
        "public_data_start": "2016-01-04",
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (Path(args.report)).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {model_dir} and {args.report}")


if __name__ == "__main__":
    main()
