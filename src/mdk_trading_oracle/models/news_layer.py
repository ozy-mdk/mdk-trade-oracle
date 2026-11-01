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
SELECTION_SESSIONS = 60
MIN_SELECTION_ROWS = 20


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


def shape_forecast(layer: np.ndarray, base: np.ndarray, shape: str | None, deadband: float) -> np.ndarray:
    """Turn the layer's estimate into the published forecast.

    `direction` keeps the layer's call at half the base size, so forecasts can still be ranked. `size` keeps the base
    call at the layer's size, staying outside the deadband, which lowers error without changing direction.
    """
    if shape == "direction":
        return np.where(layer >= 0.0, 1.0, -1.0) * np.abs(base) * 0.5
    if shape == "size":
        return np.where(base >= 0.0, 1.0, -1.0) * np.maximum(np.abs(layer), deadband * 1.05)
    return layer


def first_trading_days(dates: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for d in sorted(dates):
        seen.setdefault(d[:7], d)
    return sorted(seen.values())


def walk_forward(
    rows: pd.DataFrame, columns: list[str], penalty: float, shape: str | None = None, deadband: float = 0.25, selection_weight: float = 0.0
) -> pd.DataFrame:
    """Add `layer_pred` and `layer_active` to one horizon's rows. Months without enough history keep the base forecast.

    `selection_weight` adds the rows' `selection_score` to the layer's estimate, scaled by the typical estimate in training.
    """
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
            layer = fit_residual(train, test, columns, penalty)
            if selection_weight:
                scale = float(np.median(np.abs(fit_residual(train, train, columns, penalty))))
                layer = layer + selection_weight * scale * test["selection_score"].to_numpy(float)
            parts.append(test.assign(layer_pred=shape_forecast(layer, test["pred"].to_numpy(float), shape, deadband), layer_active=True))
    return pd.concat(parts, ignore_index=True)


def select_monthly(rows: pd.DataFrame, check_hit: Any, trailing_sessions: int = SELECTION_SESSIONS) -> pd.DataFrame:
    """Per stock and month, use the layer only if it beat the base on outcomes realized before that month began.

    Compares hit rate, then absolute error. A stock without enough realized layer history keeps the base forecast. Adds
    `final_pred` and `use_layer`.
    """
    parts = []
    crowns = first_trading_days(rows["trade_date"].unique().tolist())
    for _, g in rows.groupby("symbol"):
        for i, crown in enumerate(crowns):
            end = crowns[i + 1] if i + 1 < len(crowns) else "9999"
            test = g[(g["trade_date"] >= crown) & (g["trade_date"] < end)]
            if test.empty:
                continue
            seen = g[(g["target_date_end"] < crown) & g["layer_active"]].sort_values("trade_date").tail(trailing_sessions)
            use_layer = False
            if len(seen) >= MIN_SELECTION_ROWS:
                horizon = seen["horizon"].iloc[0]
                base_hits = np.mean([check_hit(p, a, horizon) for p, a in zip(seen["pred"], seen["actual"])])
                layer_hits = np.mean([check_hit(p, a, horizon) for p, a in zip(seen["layer_pred"], seen["actual"])])
                base_err = (seen["pred"] - seen["actual"]).abs().mean()
                layer_err = (seen["layer_pred"] - seen["actual"]).abs().mean()
                use_layer = bool(layer_hits > base_hits or (layer_hits == base_hits and layer_err < base_err))
            parts.append(test.assign(use_layer=use_layer, final_pred=test["layer_pred"] if use_layer else test["pred"]))
    return pd.concat(parts, ignore_index=True)


def predict_live(
    rows: pd.DataFrame,
    live: pd.DataFrame,
    columns: list[str],
    penalty: float,
    as_of: str,
    shape: str | None = None,
    deadband: float = 0.25,
    selection_weight: float = 0.0,
) -> np.ndarray:
    """Live forecast with the current month's layer, trained on outcomes realized before that month began."""
    crown = first_trading_days([*rows["trade_date"].unique().tolist(), as_of])[-1]
    train = rows[rows["target_date_end"] < crown]
    if len(train) < MIN_TRAIN_ROWS:
        return live["pred"].to_numpy(float)
    layer = fit_residual(train, live, columns, penalty)
    if selection_weight:
        scale = float(np.median(np.abs(fit_residual(train, train, columns, penalty))))
        layer = layer + selection_weight * scale * live["selection_score"].to_numpy(float)
    return shape_forecast(layer, live["pred"].to_numpy(float), shape, deadband)


def load_stock_selection_config() -> dict[str, dict[str, int]]:
    return get_settings().load_yaml("agents.yaml").get("stock_selection", {})


def stock_selection_score(rows: pd.DataFrame, signals: dict[str, int]) -> pd.Series:
    """Equal-weight score from signals z-scored across stocks in each session. Missing values score 0."""
    grouped = rows.groupby("trade_date")
    parts = []
    for name, sign in signals.items():
        z = (rows[name] - grouped[name].transform("mean")) / grouped[name].transform("std").replace(0.0, np.nan)
        parts.append(z.clip(-CLIP_Z, CLIP_Z).fillna(0.0) * float(sign))
    return sum(parts) / len(parts)


def raw_stock_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """Selection signals for one stock's research frame, each known at that session's close."""
    turnover = frame["total_turnover_tl"].clip(lower=1.0)
    out = pd.DataFrame(index=frame.index)
    out["mlb_1d"] = frame["mlb_flow"] / turnover * 100.0
    out["mlb_w5_1d"] = frame["mlb_w5_flow"] / turnover * 100.0
    out["mlb_3d"] = out["mlb_1d"].rolling(3).mean()
    out["kamu_10d"] = (frame["kamu_flow"] / turnover * 100.0).rolling(10).mean()
    out["kamu_cost"] = frame["feat_kamu_cost_spread_pct"]
    out["big5_cost"] = frame["feat_big5_cost_spread_pct"]
    px = frame["adj_close_price"]
    out["ret_1d"] = px.pct_change() * 100.0
    out["ret_5d"] = px.pct_change(5) * 100.0
    return out


def add_selection(pred: float, add: float, cap: float) -> float:
    """Add the selection amount, without letting it push a forecast past `cap` or past the base size if that is larger."""
    value = pred + add
    limit = max(abs(pred), cap)
    return float(np.sign(value) * min(abs(value), limit))


def load_router_config() -> dict[str, Any]:
    return get_settings().load_yaml("agents.yaml").get("news_router", {})


def _design(frame: pd.DataFrame, columns: list[str], mean: pd.Series, std: pd.Series, structure: str, sector_of: dict[str, str]) -> pd.DataFrame:
    z = ((frame[columns] - mean[columns]) / std[columns]).clip(-CLIP_Z, CLIP_Z).fillna(0.0)
    parts = [(frame["pred"] / std["pred"]).clip(-CLIP_Z, CLIP_Z).to_frame("pred"), z]
    if structure == "sector_adj":
        sectors = frame["symbol"].map(sector_of)
        for sector in sorted(set(sector_of.values())):
            parts.append(z.mul((sectors == sector).astype(float), axis=0).add_suffix(f"__{sector}"))
    return pd.concat(parts, axis=1)


def fit_structured(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], structure: str, penalty: float, sector_of: dict[str, str]) -> np.ndarray:
    """The layer's estimate, with one shared effect per channel or shared plus a shrunken sector adjustment."""
    mean, std = train[columns].mean(), train[[*columns, "pred"]].std().replace(0.0, 1.0)
    model = Ridge(alpha=penalty, fit_intercept=False).fit(
        _design(train, columns, mean, std, structure, sector_of), train["actual"] - train["pred"]
    )
    return test["pred"].to_numpy(float) + model.predict(_design(test, columns, mean, std, structure, sector_of))


def route_monthly(rows: pd.DataFrame, cfg: dict[str, Any], check_hit: Any) -> tuple[pd.DataFrame, dict[tuple[str, str], tuple[str, str] | None]]:
    """Crown a news signal per sector for one horizon each month, from outcomes realized before that month.

    Each candidate is a signal and structure, walked forward so its past calls were themselves honest. A sector uses the
    candidate that most improved on the base forecast over its recent realized sessions, or the base if none did. Adds
    `route_dir` (+1, -1) and `route_signal`. Returns the rows and the choice per (sector, first trading day).
    """
    sector_of = {s: name for name, stocks in cfg["sectors"].items() for s in stocks}
    penalty = float(cfg["penalty"])
    rows = rows[rows["symbol"].isin(sector_of)].copy()
    rows["sector"] = rows["symbol"].map(sector_of)
    horizon = rows["horizon"].iloc[0]
    rows["base_hit"] = [check_hit(p, a, horizon) for p, a in zip(rows["pred"], rows["actual"])]
    crowns = first_trading_days(rows["trade_date"].unique().tolist())
    candidates = [(sig, st) for sig in cfg["signals"] for st in cfg["structures"]]
    calls: dict[tuple[str, str], pd.Series] = {}
    for sig, st in candidates:
        columns = list(cfg["signals"][sig])
        estimate = pd.Series(np.nan, index=rows.index)
        for i, crown in enumerate(crowns):
            end = crowns[i + 1] if i + 1 < len(crowns) else "9999"
            mask = (rows["trade_date"] >= crown) & (rows["trade_date"] < end)
            train = rows[rows["target_date_end"] < crown]
            if mask.any() and len(train) >= MIN_TRAIN_ROWS:
                estimate[mask] = fit_structured(train, rows[mask], columns, st, penalty, sector_of)
        calls[(sig, st)] = estimate
    hits = {
        key: pd.Series(
            [check_hit(np.sign(e) * abs(p), a, horizon) if np.isfinite(e) else np.nan for e, p, a in zip(est, rows["pred"], rows["actual"])],
            index=rows.index,
            dtype=float,
        )
        for key, est in calls.items()
    }
    rows["route_dir"] = np.where(rows["pred"] >= 0.0, 1.0, -1.0)
    rows["route_signal"] = "base"
    choices: dict[tuple[str, str], tuple[str, str] | None] = {}
    trailing, min_rows = int(cfg["trailing_sessions"]), int(cfg["min_realized_rows"])
    for i, crown in enumerate(crowns):
        end = crowns[i + 1] if i + 1 < len(crowns) else "9999"
        for sector, g in rows.groupby("sector"):
            seen = g[g["target_date_end"] < crown].sort_values("trade_date").groupby("symbol").tail(trailing).index
            best, best_lift = None, float(cfg.get("min_lift_pp", 0.0)) / 100.0
            for key, h_series in hits.items():
                realized = h_series.loc[seen].dropna()
                if len(realized) < min_rows:
                    continue
                lift = float(realized.mean() - rows.loc[realized.index, "base_hit"].astype(float).mean())
                if lift > best_lift:
                    best, best_lift = key, lift
            choices[(sector, crown)] = best
            if best is not None:
                mask = (rows["sector"] == sector) & (rows["trade_date"] >= crown) & (rows["trade_date"] < end) & calls[best].notna()
                rows.loc[mask, "route_dir"] = np.where(calls[best][mask] >= 0.0, 1.0, -1.0)
                rows.loc[mask, "route_signal"] = f"{best[0]}/{best[1]}"
    return rows, choices
