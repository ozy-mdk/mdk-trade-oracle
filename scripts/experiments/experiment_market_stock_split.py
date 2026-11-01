#!/usr/bin/env python
"""Split each forecast into a market call and a stock-relative call, and test what improves each part.

Market news moves stocks together, so a shared layer turns into a single market call. This separates:

1. Market direction: which news sources best call the whole market, including international outlets and the gap
   between international and domestic coverage.
2. Stock selection: what ranks stocks against each other, measured by daily rank correlation (stock IC) with returns
   relative to that day's average.

Every model is refit on the first trading day of each month from outcomes realized before it.

    PYTHONPATH=. .venv/bin/python scripts/experiments/experiment_market_stock_split.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.data.bronze.news import (
    INTERNATIONAL_SCOPE,
    POLITICS_SCOPE,
    detect_explicit_title_stocks,
    load_headlines_with_sessions,
    load_trading_dates,
)
from mdk_trading_oracle.models.news_layer import CLIP_Z, first_trading_days
from mdk_trading_oracle.models.timestral_forecaster import GOLD_BUNDLE_PATH, HORIZON_DAYS, check_horizon_hit

ROWS_PATH = GOLD_BUNDLE_PATH.with_name("layer_base_rows.parquet")
OUT = Path.home() / "data" / "mdk_oracle" / "experiments" / "timestral" / "market_stock_split.json"
FOCUS = {"ASELS", "AKBNK", "ISCTR", "GARAN", "YKBNK", "THYAO"}
HORIZONS = ("1d", "3d", "5d", "10d", "15d", "30d")
INTENSITIES = ["fon_krizi", "bofa_sell", "kamu_floor", "bullish_catalyst", "geo_escalation", "geo_peace", "domestic_political_risk", "domestic_political_relief"]
ABOUT_TURKEY = re.compile(r"turkey|turkish|türkei|türkisch|turkiye|türkiye|erdogan|erdoğan|lira|istanbul|ankara|imamoglu|imamoğlu|borsa", re.I)
SURPRISE_HALFLIFE = 20
PENALTY = 300.0
MIN_TRAIN = 300
MARKET_SETS = {
    "domestic_market": [f"dom_fresh_{c}" for c in INTENSITIES[:4]],
    "domestic_all": [f"dom_fresh_{c}" for c in INTENSITIES],
    "intl_market": [f"intl_fresh_{c}" for c in INTENSITIES[:4]],
    "intl_politics": [f"intl_fresh_{c}" for c in INTENSITIES[6:8]],
    "intl_all": [f"intl_fresh_{c}" for c in INTENSITIES],
    "intl_surprise": [f"intl_sur_{c}" for c in INTENSITIES],
    "gap_all": [f"gap_{c}" for c in INTENSITIES],
    "gap_politics_market": [f"gap_{c}" for c in (*INTENSITIES[:2], *INTENSITIES[6:8])],
    "domestic_plus_intl": [f"dom_fresh_{c}" for c in INTENSITIES[:4]] + [f"intl_fresh_{c}" for c in INTENSITIES],
    "domestic_plus_gap": [f"dom_fresh_{c}" for c in INTENSITIES[:4]] + [f"gap_{c}" for c in INTENSITIES],
}
FLOW = ["mlb_5d_share_pct", "kamu_5d_share_pct", "big5_5d_share_pct", "three_forces_clash_score"]
STOCK_NEWS = [f"stock_{c}" for c in INTENSITIES[:4]] + ["stock_count"]
SELECTION_SETS = {
    "base_only": [],
    "flow": FLOW,
    "stock_news": STOCK_NEWS,
    "flow_and_stock_news": [*FLOW, *STOCK_NEWS],
}


def source_vectors(db: PostgresManager, sessions: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per session: domestic and international market-wide channels. Per stock and session: headlines naming the stock."""
    heads = load_headlines_with_sessions(db, sessions)
    labels = db.query_df(f"SELECT headline_id, {', '.join(INTENSITIES)} FROM silver_news_llm_labels WHERE prompt_version = 'news_classifier_v2'")
    df = heads.merge(labels, on="headline_id", how="inner")
    df["named"] = [detect_explicit_title_stocks(str(t)) for t in df["title"]]
    no_stock = df["named"].map(len) == 0
    domestic = df[df["scope"].isin(["MACRO", POLITICS_SCOPE]) & no_stock]
    intl = df[(df["scope"] == INTERNATIONAL_SCOPE) & df["title"].map(lambda t: bool(ABOUT_TURKEY.search(str(t))))]
    print(f"labeled headlines {len(df)}; domestic market-wide {len(domestic)}; international about Turkey {len(intl)}; "
          f"international sessions in the last 90 {intl[intl['effective_trade_date'] >= sessions[-90]]['effective_trade_date'].nunique()}", flush=True)

    def daily(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.groupby("effective_trade_date")[INTENSITIES].mean().reindex(sessions).fillna(0.0)

    dom, foreign = daily(domestic), daily(intl)
    dom_sur = dom - dom.ewm(halflife=SURPRISE_HALFLIFE, adjust=False).mean()
    foreign_sur = foreign - foreign.ewm(halflife=SURPRISE_HALFLIFE, adjust=False).mean()
    market = pd.concat(
        [dom.add_prefix("dom_fresh_"), dom_sur.add_prefix("dom_sur_"), foreign.add_prefix("intl_fresh_"), foreign_sur.add_prefix("intl_sur_"), (foreign_sur - dom_sur).add_prefix("gap_")],
        axis=1,
    ).rename_axis("trade_date").reset_index()
    named = df[~no_stock].explode("named").rename(columns={"named": "symbol"})
    stock = named.groupby(["symbol", "effective_trade_date"])[INTENSITIES[:4]].mean().add_prefix("stock_")
    stock["stock_count"] = named.groupby(["symbol", "effective_trade_date"]).size()
    return market, stock.reset_index().rename(columns={"effective_trade_date": "trade_date"})


def monthly(rows: pd.DataFrame, fit) -> pd.Series:
    crowns = first_trading_days(rows["trade_date"].unique().tolist())
    out = pd.Series(np.nan, index=rows.index)
    for i, crown in enumerate(crowns):
        end = crowns[i + 1] if i + 1 < len(crowns) else "9999"
        mask = (rows["trade_date"] >= crown) & (rows["trade_date"] < end)
        train = rows[rows["target_date_end"] < crown]
        if mask.any() and len(train) >= MIN_TRAIN:
            out[mask] = fit(train, rows[mask])
    return out


def ridge_fit(columns: list[str], target: str, base: str | None):
    def fit(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        cols = [*([base] if base else []), *columns]
        mean, std = train[cols].mean(), train[cols].std().replace(0.0, 1.0)
        if base:
            mean[base] = 0.0
        x = ((train[cols] - mean) / std).clip(-CLIP_Z, CLIP_Z).fillna(0.0)
        y = train[target]
        model = Ridge(alpha=PENALTY, fit_intercept=False).fit(x, y)
        return model.predict(((test[cols] - mean) / std).clip(-CLIP_Z, CLIP_Z).fillna(0.0))
    return fit


def splits(df: pd.DataFrame) -> dict[str, pd.Series]:
    last = df.sort_values("trade_date").groupby("symbol").tail(90).index
    start = df.loc[last].groupby("symbol")["trade_date"].min()
    return {"LAST": pd.Series(df.index.isin(last), index=df.index), "PRE": df["target_date_end"] < df["symbol"].map(start)}


def daily_ic(df: pd.DataFrame, signal: str) -> float:
    return float(df.groupby("trade_date").apply(lambda x: x[signal].rank().corr(x["act_rel"].rank())).mean())


def main() -> None:
    db = PostgresManager()
    sessions = load_trading_dates(db)
    market, stock = source_vectors(db, sessions)
    rows = pd.read_parquet(ROWS_PATH).merge(market, on="trade_date", how="left").merge(stock, on=["symbol", "trade_date"], how="left")
    rows[STOCK_NEWS] = rows[STOCK_NEWS].fillna(0.0)
    results: dict = {}
    for h in HORIZONS:
        d = rows[rows["horizon"] == h].copy().reset_index(drop=True)
        d["mkt_base"] = d.groupby("trade_date")["pred"].transform("mean")
        d["rel_base"] = d["pred"] - d["mkt_base"]
        d["act_mkt"] = d.groupby("trade_date")["actual"].transform("mean")
        d["act_rel"] = d["actual"] - d["act_mkt"]
        d["market_resid"] = d["act_mkt"] - d["mkt_base"]
        d["base_hit"] = [check_horizon_hit(p, a, h) for p, a in zip(d["pred"], d["actual"])]
        masks = splits(d)
        results[h] = {"market": {}, "selection": {}}
        print(f"\n===== {h} =====\n-- market direction, right on the whole market's direction --", flush=True)
        for name, part in masks.items():
            print(f"   base {name}: {(np.sign(d['mkt_base'][part]) == np.sign(d['act_mkt'][part])).mean() * 100:.1f}%  always-down {(d['act_mkt'][part] < 0).mean() * 100:.1f}%")
        for set_name, columns in MARKET_SETS.items():
            d["mkt_new"] = d["mkt_base"] + monthly(d, ridge_fit(columns, "market_resid", "mkt_base"))
            valid = d["mkt_new"].notna()
            line = f"   {set_name:<22}"
            entry = {}
            for name, part in masks.items():
                m = part & valid
                right = float((np.sign(d["mkt_new"][m]) == np.sign(d["act_mkt"][m])).mean() * 100)
                final = np.where(d["mkt_new"][m] + d["rel_base"][m] >= 0, 1.0, -1.0) * d["pred"][m].abs()
                hits = np.array([check_horizon_hit(p, a, h) for p, a in zip(final, d["actual"][m])])
                focus = d["symbol"][m].isin(FOCUS).to_numpy()
                gain = hits.mean() * 100 - d["base_hit"][m].mean() * 100
                entry[name] = {"market_right": round(right, 1), "gain_all": round(float(gain), 2), "focus": round(float(hits[focus].mean() * 100), 1), "other": round(float(hits[~focus].mean() * 100), 1)}
                line += f" {name}: market {right:5.1f} gain {gain:+6.2f} focus {hits[focus].mean() * 100:5.1f} other {hits[~focus].mean() * 100:5.1f} |"
            results[h]["market"][set_name] = entry
            print(line, flush=True)
        print("-- stock selection, daily rank correlation with stock-relative returns --", flush=True)
        for set_name, columns in SELECTION_SETS.items():
            d["rel_new"] = monthly(d, ridge_fit(columns, "act_rel", "rel_base"))
            valid = d["rel_new"].notna()
            line = f"   {set_name:<22}"
            entry = {}
            for name, part in masks.items():
                m = d[part & valid]
                base_ic, new_ic = daily_ic(m, "rel_base"), daily_ic(m, "rel_new")
                top = m.groupby("trade_date").apply(lambda x: x.nlargest(5, "rel_new")["act_rel"].mean() - x.nsmallest(5, "rel_new")["act_rel"].mean()).mean()
                entry[name] = {"base_ic": round(base_ic, 3), "new_ic": round(new_ic, 3), "top5_minus_bottom5_pct": round(float(top), 2)}
                line += f" {name}: base IC {base_ic:+.3f} new IC {new_ic:+.3f} top5-bottom5 {top:+.2f}% |"
            results[h]["selection"][set_name] = entry
            print(line, flush=True)
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nSaved {OUT}; horizon days {HORIZON_DAYS}")


if __name__ == "__main__":
    main()
