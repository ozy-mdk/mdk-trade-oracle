#!/usr/bin/env python
"""Add a cross-sectional stock-selection signal to the published forecasts.

A stock's own tournament model cannot learn "this stock against the others". Signals with stable daily rank correlation
to stock-relative returns are z-scored across stocks each session and added to the forecast. Their signs were read from
both evaluation periods, so these results include some hindsight. Weights are fixed and equal, with nothing fitted.

    PYTHONPATH=. .venv/bin/python scripts/experiments/experiment_stock_selection.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mdk_trading_oracle.data.gold.tertip_multi_horizon_crowning import constant_call_hit_rates
from mdk_trading_oracle.models.news_layer import (
    load_stock_selection_config,
    raw_stock_signals,
    stock_selection_score,
)
from mdk_trading_oracle.models.timestral_forecaster import GOLD_BUNDLE_PATH, HORIZON_DAYS, check_horizon_hit

BASE = Path.home() / "data" / "mdk_oracle" / "experiments"
ROWS_PATH = GOLD_BUNDLE_PATH.with_name("layer_base_rows.parquet")
FOCUS = {"ASELS", "AKBNK", "ISCTR", "GARAN", "YKBNK", "THYAO"}
WEIGHTS = (0.25, 0.5, 1.0, 2.0)


def signal_frame() -> pd.DataFrame:
    parts = []
    for path in sorted((BASE / "feature_importance" / "frames").glob("*.parquet")):
        f = pd.read_parquet(path).sort_values("trade_date")
        parts.append(raw_stock_signals(f).assign(symbol=path.stem, trade_date=f["trade_date"].astype(str).str[:10].to_numpy()))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    cfg = load_stock_selection_config()
    rows = pd.read_parquet(ROWS_PATH).merge(signal_frame(), on=["symbol", "trade_date"], how="left")
    results: dict = {}
    print(f"{'h':<4}{'weight':>7} | {'LAST all':>9}{'focus':>7}{'other':>7}{'IC':>8}{'top-bot':>9} | {'PRE all':>9}{'focus':>7}{'other':>7}{'IC':>8}{'top-bot':>9}")
    for h in HORIZON_DAYS:
        d = rows[rows["horizon"] == h].copy().reset_index(drop=True)
        d["rel"] = d["actual"] - d.groupby("trade_date")["actual"].transform("mean")
        d["score"] = stock_selection_score(d, cfg[h])
        d["base_hit"] = [check_horizon_hit(p, a, h) for p, a in zip(d["pred"], d["actual"])]
        last = d.sort_values("trade_date").groupby("symbol").tail(90).index
        start = d.loc[last].groupby("symbol")["trade_date"].min()
        masks = {"LAST": d.index.isin(last), "PRE": (d["target_date_end"] < d["symbol"].map(start)).to_numpy()}
        scale = float(d["pred"].abs().median())
        for label, weight in [("base", 0.0), *[(str(w), w) for w in WEIGHTS]]:
            d["new"] = d["pred"] + weight * scale * d["score"]
            d["hit"] = [check_horizon_hit(p, a, h) for p, a in zip(d["new"], d["actual"])]
            line = f"{h:<4}{label:>7} |"
            entry = {}
            for name, mask in masks.items():
                p = d[mask]
                ic = float(p.groupby("trade_date").apply(lambda x: x["new"].rank().corr(x["rel"].rank())).mean())
                spread = float(p.groupby("trade_date").apply(lambda x: x.nlargest(5, "new")["rel"].mean() - x.nsmallest(5, "new")["rel"].mean()).mean())
                focus, other = p[p["symbol"].isin(FOCUS)], p[~p["symbol"].isin(FOCUS)]
                entry[name] = {"all": round(p["hit"].mean() * 100, 1), "focus": round(focus["hit"].mean() * 100, 1), "other": round(other["hit"].mean() * 100, 1), "ic": round(ic, 3), "top_minus_bottom": round(spread, 2)}
                line += f"{p['hit'].mean() * 100:>9.1f}{focus['hit'].mean() * 100:>7.1f}{other['hit'].mean() * 100:>7.1f}{ic:>+8.3f}{spread:>+9.2f} |"
            results[f"{h}/{label}"] = entry
            print(line, flush=True)
        for name, mask in masks.items():
            up, down = constant_call_hit_rates(d.loc[mask, "actual"].to_numpy(float), HORIZON_DAYS[h])
            print(f"     {name} always-UP {up:.1f}, always-DOWN {down:.1f}")
    (BASE / "timestral" / "stock_selection.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
