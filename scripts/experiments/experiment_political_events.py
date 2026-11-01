#!/usr/bin/env python
"""Event study of Turkish political events on BIST 30, sector baskets, flows and forecast accuracy.

Events come from config/political_events.csv and were selected by type, never by market reaction (docs/AGENTIC_DECISIONS.md,
D-017). An event date has no reliable time, so it counts as known only from the close of the NEXT session. The reaction
window runs from the close before the event to that close; everything after it is a return a forecaster could have used.

Writes bronze_political_events and ~/data/mdk_oracle/experiments/timestral/political_event_study.json
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mdk_trading_oracle.core.config import get_settings
from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.data.bronze.news import load_trading_dates, map_pubdate_to_trading_session
from mdk_trading_oracle.data.gold.tertip_multi_horizon_crowning import constant_call_hit_rates
from mdk_trading_oracle.models.timestral_forecaster import (
    HORIZON_DAYS,
    RAW_CACHE_DIR,
    blend_policy_c_with_timestral,
    check_horizon_hit,
)

BASE = Path.home() / "data" / "mdk_oracle" / "experiments"
FORWARD = (1, 3, 5, 10)
LARGE_REACTION_PCT = 3.0
PERMUTATIONS = 5000
BASKETS = {
    "banks": ["AKBNK", "GARAN", "ISCTR", "VAKBN", "YKBNK"],
    "defense": ["ASELS"],
    "aviation": ["THYAO", "PGSUS", "TAVHL"],
    "holdings": ["KCHOL", "SAHOL"],
    "energy_refining": ["TUPRS"],
    "retail": ["BIMAS", "MGROS"],
}


def load_events(db: PostgresManager, trading_dates: list[str]) -> pd.DataFrame:
    ev = pd.read_csv(get_settings().project_root / "config" / "political_events.csv", dtype=str, keep_default_na=False)
    ev["effective_session"] = [
        map_pubdate_to_trading_session(datetime.strptime(d, "%Y-%m-%d"), trading_dates, True) for d in ev["event_date"]
    ]
    db.execute("""
        CREATE TABLE IF NOT EXISTS bronze_political_events (
            event_date DATE NOT NULL,
            category VARCHAR(32) NOT NULL,
            description TEXT NOT NULL,
            verification VARCHAR(16) NOT NULL,
            source_url TEXT,
            ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (event_date, category, description)
        );
    """)
    for r in ev.itertuples(index=False):
        db.execute(
            """
            INSERT INTO bronze_political_events (event_date, category, description, verification, source_url)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (event_date, category, description) DO UPDATE
            SET verification = EXCLUDED.verification, source_url = EXCLUDED.source_url
            """,
            [r.event_date, r.category, r.description, r.verification, r.source_url or None],
        )
    return ev[ev["effective_session"].notna()].reset_index(drop=True)


def load_prices(db: PostgresManager) -> pd.DataFrame:
    """Close-price columns by session: BIST 30, then equal-weight sector baskets built from adjusted returns."""
    idx = db.query_df(
        "SELECT trade_date::text AS d, close_price AS bist30 FROM silver_daily_benchmark_index "
        "WHERE COALESCE(is_forward_filled, FALSE) = FALSE ORDER BY 1"
    ).set_index("d")
    frames = {}
    for sym in sorted({s for v in BASKETS.values() for s in v}):
        f = pd.read_parquet(BASE / "feature_importance" / "frames" / f"{sym}.parquet", columns=["trade_date", "adj_close_price"])
        frames[sym] = f.assign(d=f["trade_date"].astype(str).str[:10]).set_index("d")["adj_close_price"]
    stocks = pd.DataFrame(frames).sort_index()
    out = idx.join(stocks, how="inner")
    for name, syms in BASKETS.items():
        returns = out[syms].pct_change().mean(axis=1).fillna(0.0)
        out[name] = 100.0 * (1.0 + returns).cumprod()
    return out[["bist30", *BASKETS]]


def forward_table(prices: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    dates = list(prices.index)
    pos = {d: i for i, d in enumerate(dates)}
    rows = []
    for e in ev.itertuples(index=False):
        before = [d for d in dates if d < e.event_date]
        if e.effective_session not in pos or not before:
            continue
        t, t0 = pos[e.effective_session], pos[before[-1]]
        for col in prices.columns:
            series = prices[col].to_numpy(float)
            row = {
                "event_date": e.event_date,
                "category": e.category,
                "description": e.description,
                "verification": e.verification,
                "series": col,
                "reaction_pct": (series[t] / series[t0] - 1.0) * 100.0,
            }
            for n in FORWARD:
                row[f"fwd_{n}"] = (series[t + n] / series[t] - 1.0) * 100.0 if t + n < len(series) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def permutation_p(values: np.ndarray, population: np.ndarray, rng: np.random.Generator) -> float:
    """Two-sided chance that a random sample of sessions has a mean this far from the population mean."""
    observed = abs(values.mean() - population.mean())
    samples = rng.choice(population, size=(PERMUTATIONS, len(values)), replace=True).mean(axis=1)
    return float((np.abs(samples - population.mean()) >= observed).mean())


def summarize(tbl: pd.DataFrame, prices: pd.DataFrame, rng: np.random.Generator) -> dict:
    out: dict = {}
    for col, g in tbl.groupby("series"):
        out[col] = {}
        for n in FORWARD:
            vals = g[f"fwd_{n}"].dropna().to_numpy(float)
            population = (prices[col].pct_change(n).dropna().to_numpy(float)) * 100.0
            if len(vals) == 0:
                continue
            out[col][f"{n}d"] = {
                "n": int(len(vals)),
                "mean_pct": round(float(vals.mean()), 2),
                "all_sessions_mean_pct": round(float(population.mean()), 2),
                "up_share_pct": round(float((vals > 0).mean() * 100), 1),
                "all_sessions_up_share_pct": round(float((population > 0).mean() * 100), 1),
                "p_value": round(permutation_p(vals, population, rng), 3),
            }
    return out


def volatility_after(prices: pd.DataFrame, tbl: pd.DataFrame) -> dict:
    """Mean absolute daily BIST 30 move in the 5 sessions after an event becomes known, against all sessions."""
    ret = prices["bist30"].pct_change().abs() * 100.0
    dates = list(prices.index)
    pos = {d: i for i, d in enumerate(dates)}
    windows, large = [], []
    rows = tbl[tbl["series"] == "bist30"]
    for r in rows.itertuples(index=False):
        eff = [d for d in dates if d > r.event_date]
        if not eff or eff[0] not in pos:
            continue
        t = pos[eff[0]]
        w = ret.iloc[t + 1:t + 6]
        if len(w):
            windows.append(float(w.mean()))
            if abs(r.reaction_pct) >= LARGE_REACTION_PCT:
                large.append(float(w.mean()))
    return {
        "all_sessions_abs_move_pct": round(float(ret.mean()), 2),
        "after_events_abs_move_pct": round(float(np.mean(windows)), 2),
        "after_large_reaction_abs_move_pct": round(float(np.mean(large)), 2) if large else None,
        "n_large": len(large),
    }


def large_move_comparison(prices: pd.DataFrame, ev: pd.DataFrame) -> dict:
    """Do large moves around political events continue more than other large moves over the same two-session window?"""
    c = prices["bist30"].to_numpy(float)
    dates = list(prices.index)
    effective = {dates.index(s) for s in ev["effective_session"] if s in dates}
    rows = []
    for t in range(2, len(c) - max(FORWARD)):
        reaction = (c[t] / c[t - 2] - 1.0) * 100.0
        if abs(reaction) >= LARGE_REACTION_PCT:
            rows.append({"event": t in effective, "reaction": reaction, **{f"fwd_{n}": (c[t + n] / c[t] - 1.0) * 100.0 for n in FORWARD}})
    moves = pd.DataFrame(rows)
    out = {}
    for name, g in (("political", moves[moves["event"]]), ("other", moves[~moves["event"]])):
        out[name] = {"n": int(len(g)), "n_down": int((g["reaction"] < 0).sum())}
        for n in FORWARD:
            out[name][f"continued_{n}d_pct"] = round(float((np.sign(g["reaction"]) == np.sign(g[f"fwd_{n}"])).mean() * 100), 1)
            out[name][f"after_down_mean_{n}d_pct"] = round(float(g.loc[g["reaction"] < 0, f"fwd_{n}"].mean()), 2)
            out[name][f"after_up_mean_{n}d_pct"] = round(float(g.loc[g["reaction"] > 0, f"fwd_{n}"].mean()), 2)
    return out


def forecast_accuracy(ev: pd.DataFrame, trading_dates: list[str]) -> dict:
    """Hit rate of current forecasts in the 5 sessions after an event becomes known, against other sessions."""
    df = pd.read_parquet(RAW_CACHE_DIR / "direction_experiment_data.parquet")
    grid = pd.read_parquet(RAW_CACHE_DIR / "timestral_cross_asset_grid.parquet")
    reg = pd.read_parquet(RAW_CACHE_DIR / "agentic_news_regimes.parquet")
    keep = [
        "symbol", "trade_date", "mlb_5d_share_pct", "mlb_10d_share_pct", "kamu_5d_share_pct", "big5_5d_share_pct",
        "big5_cost_spread_pct", "is_passive_absorption_trap", "three_forces_clash_score",
    ]
    rows = (
        df.merge(grid[["symbol", "trade_date", "horizon", "s10_med", "m6_10_med", "p10_med", "mkt6_ts128_mean"]],
                 on=["symbol", "trade_date", "horizon"], how="left")
        .merge(reg[keep], on=["symbol", "trade_date"], how="left")
    )
    pos = {d: i for i, d in enumerate(trading_dates)}
    window: set[str] = set()
    for s in ev["effective_session"]:
        i = pos[s]
        window.update(trading_dates[i:i + 5])
    hits, recs = [], rows.to_dict("records")
    for r in recs:
        pred, _ = blend_policy_c_with_timestral(
            r["polc_crowned"], r["ts128_med"], r["ts128_q25"], r["ts128_q75"], r["horizon"],
            bist30_med=r["bist_l128"], bist30_ret_1d=r["bist30_return_pct"],
            days_since_neg_shock=r["feat_days_since_neg_shock"], days_since_pos_shock=r["feat_days_since_pos_shock"],
            bist30_vs_sma50=r["mkt_bist30_vs_sma50"], bist30_ret_20d=r["mkt_bist30_ret_20d"], ts_row=r, gate_mode="flow_only",
        )
        hits.append(bool(check_horizon_hit(float(pred), float(r["actual"]), r["horizon"])))
    rows = rows.assign(hit=hits, after_event=rows["trade_date"].astype(str).str[:10].isin(window))
    out = {}
    for h, g in rows.groupby("horizon"):
        out[h] = {}
        for flag, name in ((True, "after_event"), (False, "other")):
            s = g[g["after_event"] == flag]
            if s.empty:
                continue
            up, down = constant_call_hit_rates(s["actual"].to_numpy(float), HORIZON_DAYS[h])
            out[h][name] = {
                "n": int(len(s)),
                "hit_pct": round(float(s["hit"].mean() * 100), 1),
                "always_up_pct": round(float(up), 1),
                "always_down_pct": round(float(down), 1),
            }
    return out


def main() -> None:
    db = PostgresManager()
    trading_dates = load_trading_dates(db)
    ev = load_events(db, trading_dates)
    prices = load_prices(db)
    tbl = forward_table(prices, ev)
    rng = np.random.default_rng(7)

    bist = tbl[tbl["series"] == "bist30"].sort_values("event_date")
    print("=== Events on BIST 30 (reaction to known close, then forward from that close) ===")
    print(bist[["event_date", "category", "verification", "reaction_pct", "fwd_1", "fwd_3", "fwd_5", "fwd_10"]].round(2).to_string(index=False))

    result: dict = {
        "n_events": int(len(bist)),
        "all_events": summarize(tbl, prices, rng),
        "by_category": {},
        "volatility": volatility_after(prices, tbl),
    }
    print("\n=== All events, forward returns ===")
    for col, stats in result["all_events"].items():
        print(col, {k: (v["mean_pct"], v["all_sessions_mean_pct"], v["p_value"]) for k, v in stats.items()})

    print("\n=== BIST 30 forward returns by category (n, mean, up%, p) ===")
    for cat, g in tbl.groupby("category"):
        result["by_category"][cat] = summarize(g, prices, rng)
        stats = result["by_category"][cat]["bist30"]
        print(f"{cat:<18}", {k: (v["n"], v["mean_pct"], v["up_share_pct"], v["p_value"]) for k, v in stats.items()})

    result["large_move_comparison"] = large_move_comparison(prices, ev)
    print(f"\n=== Large two-session moves (>= {LARGE_REACTION_PCT}%), political vs other ===")
    for name, stats in result["large_move_comparison"].items():
        print(name, stats)

    print("\n=== Volatility after events ===")
    print(result["volatility"])

    result["forecast_accuracy"] = forecast_accuracy(ev, trading_dates)
    print("\n=== Current forecasts after events vs other sessions (6 focus stocks) ===")
    for h, stats in result["forecast_accuracy"].items():
        print(h, stats)

    path = BASE / "timestral" / "political_event_study.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
