#!/usr/bin/env python
"""Log news-adjusted forecasts beside production every day, without changing production, and grade them later.

Each row is written once and never updated, so the track cannot be rewritten after outcomes are known. Decisions:
docs/AGENTIC_DECISIONS.md, D-022.

    PYTHONPATH=. .venv/bin/python scripts/agents/shadow_news_forecasts.py          # log the latest session
    PYTHONPATH=. .venv/bin/python scripts/agents/shadow_news_forecasts.py --grade  # compare against production
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.experiments.experiment_news_learned_layer as layer
from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.data.bronze.news import ensure_news_tables, load_trading_dates, now_trt
from mdk_trading_oracle.data.gold.tertip_multi_horizon_crowning import constant_call_hit_rates
from mdk_trading_oracle.models.timestral_forecaster import HORIZON_DAYS, check_horizon_hit
from scripts.experiments.experiment_timestral_news_covariates import (
    FOCUS_6,
    llm_channels,
    llm_surprise_channels,
    political_channels,
)

FOREIGN_COLS = ["event_leader_us", "event_leader_russia"]
SURPRISE_MARKET_COLS = ["sur_fon_krizi", "sur_bofa_sell", "sur_kamu_floor", "sur_bullish_catalyst"]
FRESH_POLITICS_COLS = ["fresh_domestic_political_risk", "fresh_domestic_political_relief"]
MAX_LOG_DELAY_DAYS = 3  # A forecast written later than this could have seen part of its outcome, so it is not graded.
SIGNALS = {
    "foreign_surprise": {"horizons": ("5d", "10d", "15d"), "columns": [*FOREIGN_COLS, *SURPRISE_MARKET_COLS]},
    "fresh_politics": {"horizons": ("1d",), "columns": FRESH_POLITICS_COLS},
}
SHADOW_DDL = """
CREATE TABLE IF NOT EXISTS gold_agentic_shadow_forecasts (
    signal VARCHAR(32) NOT NULL,
    symbol VARCHAR(16) NOT NULL,
    as_of_date DATE NOT NULL,
    horizon VARCHAR(8) NOT NULL,
    base_return_pct DOUBLE PRECISION NOT NULL,
    shadow_return_pct DOUBLE PRECISION NOT NULL,
    trained_rows INTEGER NOT NULL,
    trained_through DATE NOT NULL,
    live_headline_share DOUBLE PRECISION NOT NULL,
    created_at_trt TIMESTAMP NOT NULL,
    PRIMARY KEY (signal, symbol, as_of_date, horizon)
);
"""


def latest_vectors(db: PostgresManager, trading_dates: list[str], symbol: str) -> pd.Series:
    """Vectors at the latest loaded session, from the database calendar rather than cached research frames."""
    events = pd.read_csv(Path(__file__).parents[2] / "config" / "political_events.csv", dtype=str, keep_default_na=False)
    flat = np.ones(len(trading_dates))
    vectors = political_channels(trading_dates, flat, events)[FOREIGN_COLS]
    vectors = vectors.join(llm_surprise_channels(db, trading_dates, trading_dates, symbol)[SURPRISE_MARKET_COLS])
    vectors = vectors.join(llm_channels(db, trading_dates, trading_dates, symbol, fresh=True)[FRESH_POLITICS_COLS])
    return vectors.iloc[-1]


def production_forecasts(db: PostgresManager) -> pd.DataFrame:
    swing = db.query_df(
        """
        SELECT DISTINCT ON (symbol, horizon) symbol, as_of_date::text AS as_of_date, horizon, expected_return_pct
        FROM gold_tertip_multi_horizon_forecasts
        ORDER BY symbol, horizon, as_of_date DESC
        """
    )
    next_day = db.query_df(
        """
        SELECT DISTINCT ON (symbol) symbol, as_of_date::text AS as_of_date, '1d' AS horizon, expected_return_pct
        FROM gold_tertip_daily_forecasts
        ORDER BY symbol, as_of_date DESC
        """
    )
    return pd.concat([swing, next_day], ignore_index=True)


def log_latest(db: PostgresManager) -> None:
    trading_dates = load_trading_dates(db)
    latest = trading_dates[-1]
    db.execute(SHADOW_DDL)
    history = layer.load_base_table()
    history = history[history["target_date_end"] < latest]
    production = production_forecasts(db)
    live = db.query_df(
        "SELECT avg((collection_mode = 'LIVE')::int)::float AS share FROM bronze_news_headlines WHERE first_seen_at_trt >= now() - interval '3 days'"
    )["share"].iloc[0]
    written = 0
    for symbol in FOCUS_6:
        vector = latest_vectors(db, trading_dates, symbol)
        for signal, spec in SIGNALS.items():
            for horizon in spec["horizons"]:
                base = production[(production["symbol"] == symbol) & (production["horizon"] == horizon)]
                if base.empty or base["as_of_date"].iloc[0] != latest:
                    continue
                train = history[history["horizon"] == horizon]
                test = pd.DataFrame([{**vector.to_dict(), "pred": float(base["expected_return_pct"].iloc[0])}])
                shadow = float(layer.fit_predict("residual", train, test, spec["columns"])[0])
                cur = db.execute(
                    """
                    INSERT INTO gold_agentic_shadow_forecasts (signal, symbol, as_of_date, horizon, base_return_pct,
                        shadow_return_pct, trained_rows, trained_through, live_headline_share, created_at_trt)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                    """,
                    [signal, symbol, latest, horizon, float(test["pred"].iloc[0]), shadow, len(train),
                     train["target_date_end"].max(), float(live or 0.0), now_trt()],
                )
                written += max(cur.rowcount, 0) if hasattr(cur, "rowcount") else 1
    print(f"Shadow forecasts for {latest}: {written} written")


def grade(db: PostgresManager) -> None:
    db.execute(SHADOW_DDL)
    rows = db.query_df("SELECT *, as_of_date::text AS d FROM gold_agentic_shadow_forecasts")
    if rows.empty:
        print("No shadow forecasts yet.")
        return
    late = (pd.to_datetime(rows["created_at_trt"]) - pd.to_datetime(rows["d"])).dt.days > MAX_LOG_DELAY_DAYS
    print(f"Excluding {int(late.sum())} rows written more than {MAX_LOG_DELAY_DAYS} days after their session")
    rows = rows[~late]
    if rows.empty:
        return
    prices = db.query_df("SELECT symbol, trade_date::text AS d, adj_close_price AS px FROM silver_daily_stock_summary ORDER BY 1, 2")
    graded = []
    for r in rows.to_dict("records"):
        series = prices[prices["symbol"] == r["symbol"]].reset_index(drop=True)
        at = series.index[series["d"] == r["d"]]
        n = HORIZON_DAYS[r["horizon"]]
        if len(at) == 0 or at[0] + n >= len(series):
            continue
        actual = (series["px"].iloc[at[0] + n] / series["px"].iloc[at[0]] - 1.0) * 100.0
        graded.append({**r, "actual": actual})
    print(f"Logged {len(rows)} rows across {rows['d'].nunique()} sessions; {len(graded)} have outcomes")
    if not graded:
        return
    df = pd.DataFrame(graded)
    df["base_hit"] = [check_horizon_hit(p, a, h) for p, a, h in zip(df["base_return_pct"], df["actual"], df["horizon"])]
    df["shadow_hit"] = [check_horizon_hit(p, a, h) for p, a, h in zip(df["shadow_return_pct"], df["actual"], df["horizon"])]
    for (signal, horizon), g in df.groupby(["signal", "horizon"]):
        up, down = constant_call_hit_rates(g["actual"].to_numpy(float), HORIZON_DAYS[horizon])
        print(
            f"{signal:<18}{horizon:<4} n={len(g):<5} sessions={g['d'].nunique():<4} production={g['base_hit'].mean() * 100:5.1f}% "
            f"shadow={g['shadow_hit'].mean() * 100:5.1f}% always-UP={up:5.1f}% always-DOWN={down:5.1f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grade", action="store_true")
    args = ap.parse_args()
    db = PostgresManager()
    ensure_news_tables(db)
    if args.grade:
        grade(db)
    else:
        log_latest(db)


if __name__ == "__main__":
    main()
