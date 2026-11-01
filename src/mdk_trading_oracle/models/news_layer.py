"""Monthly walk-forward news layer applied on top of the crowned hybrid forecast.

A ridge estimate of the base forecast's error, per horizon and pooled across stocks. It is refit on the first trading
day of each month from outcomes realized before that day, so each session is graded with the layer then in force.
Configured in config/agents.yaml under `forecast_layer`. Evidence: docs/AGENTIC_DECISIONS.md, D-020 to D-023.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from mdk_trading_oracle.core.config import get_settings

CLIP_Z = 3.0
MIN_TRAIN_ROWS = 300


def load_layer_config() -> dict[str, Any]:
    return get_settings().load_yaml("agents.yaml").get("forecast_layer", {"enabled": False})


def fit_residual(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], penalty: float) -> np.ndarray:
    """Base forecast plus its estimated error. No intercept, so it cannot learn the training period's market drift."""
    all_cols = ["pred", *columns]
    mean, std = train[all_cols].mean(), train[all_cols].std().replace(0.0, 1.0)
    mean["pred"] = 0.0  # The base forecast keeps its zero point: its sign carries the direction.
    x_train = ((train[all_cols] - mean) / std).clip(-CLIP_Z, CLIP_Z).fillna(0.0).to_numpy()
    x_test = ((test[all_cols] - mean) / std).clip(-CLIP_Z, CLIP_Z).fillna(0.0).to_numpy()
    model = Ridge(alpha=penalty, fit_intercept=False).fit(x_train, train["actual"] - train["pred"])
    return test["pred"].to_numpy(float) + model.predict(x_test)


def apply_min_size(pred: np.ndarray, min_abs_return_pct: float | None) -> np.ndarray:
    """Keep the layer's direction but stay outside the deadband, so a forecast remains a usable BUY or SELL call."""
    if not min_abs_return_pct:
        return pred
    return np.where(pred >= 0.0, 1.0, -1.0) * np.maximum(np.abs(pred), min_abs_return_pct)


def first_trading_days(dates: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for d in sorted(dates):
        seen.setdefault(d[:7], d)
    return sorted(seen.values())


def walk_forward(rows: pd.DataFrame, columns: list[str], penalty: float, min_abs_return_pct: float | None = None) -> pd.DataFrame:
    """Add `layer_pred` and `layer_active` to one horizon's rows. Months without enough history keep the base forecast."""
    crowns = first_trading_days(rows["trade_date"].unique().tolist())
    parts = []
    for i, crown in enumerate(crowns):
        end = crowns[i + 1] if i + 1 < len(crowns) else "9999"
        test = rows[(rows["trade_date"] >= crown) & (rows["trade_date"] < end)]
        if test.empty:
            continue
        train = rows[rows["target_date_end"] < crown]
        if len(train) < MIN_TRAIN_ROWS:
            parts.append(test.assign(layer_pred=test["pred"], layer_active=False))
        else:
            parts.append(test.assign(layer_pred=apply_min_size(fit_residual(train, test, columns, penalty), min_abs_return_pct), layer_active=True))
    return pd.concat(parts, ignore_index=True)


def predict_live(
    rows: pd.DataFrame, live: pd.DataFrame, columns: list[str], penalty: float, as_of: str, min_abs_return_pct: float | None = None
) -> np.ndarray:
    """Live forecast with the current month's layer, trained on outcomes realized before that month began."""
    crown = first_trading_days([*rows["trade_date"].unique().tolist(), as_of])[-1]
    train = rows[rows["target_date_end"] < crown]
    if len(train) < MIN_TRAIN_ROWS:
        return live["pred"].to_numpy(float)
    return apply_min_size(fit_residual(train, live, columns, penalty), min_abs_return_pct)
