#!/usr/bin/env python
"""Try to repair decayed LLM news vectors, which hurt the 5D-15D learned layer (docs/AGENTIC_DECISIONS.md, D-020).

The current vector sums headlines, so it grows with the number of articles, and coverage rises sharply toward the
present. It also stays non-zero most of the time. Each remedy changes one of those properties:

- `mean`: average intensity per session, so article count does not matter.
- `surprise`: today's average minus its own trailing average.
- `stock_relative`: headlines naming the stock minus market-wide headlines.
- `sparse`: only strong headlines count, so it behaves like the event markers that worked.
- `hl2`, `hl20`: other decay speeds.
- `strong_penalty`: the current vector with a much stronger ridge penalty.
- `market_only`, `stock_only`: one headline source at a time.

    PYTHONPATH=. .venv/bin/python scripts/experiments/experiment_news_decay_remedies.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import scripts.experiments.experiment_news_learned_layer as layer
from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.data.bronze.news import (
    POLITICS_SCOPE,
    detect_explicit_title_stocks,
    load_headlines_with_sessions,
    load_trading_dates,
)
from mdk_trading_oracle.models.timestral_forecaster import check_horizon_hit
from scripts.experiments.experiment_timestral_news_covariates import (
    BASE,
    FOCUS_6,
    HALFLIFE,
    LLM_INTENSITIES,
    PROMPT_VERSION,
)

STRONG = 0.7
SURPRISE_HALFLIFE = 20
PENALTIES = (300.0, 1000.0, 3000.0)
PLACEBO_OFFSETS = 30
CHANNEL_GROUPS = {
    "market": ["fon_krizi", "bofa_sell", "kamu_floor", "bullish_catalyst"],
    "politics": ["domestic_political_risk", "domestic_political_relief"],
    "geo": ["geo_escalation", "geo_peace"],
    "all": list(LLM_INTENSITIES),
}


def load_labeled_headlines(db: PostgresManager) -> pd.DataFrame:
    heads = load_headlines_with_sessions(db, load_trading_dates(db))
    labels = db.query_df(
        f"SELECT headline_id, {', '.join(LLM_INTENSITIES)} FROM silver_news_llm_labels WHERE prompt_version = %s",
        [PROMPT_VERSION],
    )
    df = heads.merge(labels, on="headline_id", how="inner")
    df["named"] = [detect_explicit_title_stocks(str(t)) for t in df["title"]]
    df["market_wide"] = df["scope"].isin(["MACRO", POLITICS_SCOPE]) & (df["named"].map(len) == 0)
    return df


def daily(frame: pd.DataFrame, sessions: list[str], how: str) -> pd.DataFrame:
    """One value per session and channel, with 0 on sessions without headlines."""
    if frame.empty:
        return pd.DataFrame(0.0, index=sessions, columns=LLM_INTENSITIES)
    grouped = frame.groupby("effective_trade_date")[LLM_INTENSITIES]
    if how == "mean":
        out = grouped.mean()
    elif how == "strong_count":
        out = grouped.agg(lambda s: float((s >= STRONG).sum()))
    else:
        out = grouped.agg(lambda s: 1.0 - float(np.prod(1.0 - np.clip(s.to_numpy(float), 0.0, 0.98))))
    return out.reindex(sessions).fillna(0.0)


def ewm(frame: pd.DataFrame, halflife: int) -> pd.DataFrame:
    return frame.ewm(halflife=halflife, adjust=False).mean()


def build_remedies(heads: pd.DataFrame, sessions: list[str], symbol: str) -> dict[str, pd.DataFrame]:
    about = heads["named"].map(lambda n: symbol in n)
    both = heads[heads["market_wide"] | about]
    market_rows, stock_rows = heads[heads["market_wide"]], heads[about]
    mean_all = daily(both, sessions, "mean")
    return {
        "current": ewm(daily(both, sessions, "sum"), HALFLIFE),
        "strong_penalty": ewm(daily(both, sessions, "sum"), HALFLIFE),
        "mean": ewm(mean_all, HALFLIFE),
        "surprise": mean_all - ewm(mean_all, SURPRISE_HALFLIFE),
        "surprise_smoothed": ewm(mean_all - ewm(mean_all, SURPRISE_HALFLIFE), 2),
        "stock_relative": ewm(daily(stock_rows, sessions, "mean"), HALFLIFE) - ewm(daily(market_rows, sessions, "mean"), HALFLIFE),
        "sparse": ewm(daily(both, sessions, "strong_count").clip(upper=1.0), HALFLIFE),
        "sparse_market_only": ewm(daily(market_rows, sessions, "strong_count").clip(upper=1.0), HALFLIFE),
        "sparse_stock_only": ewm(daily(stock_rows, sessions, "strong_count").clip(upper=1.0), HALFLIFE),
        "hl2": ewm(mean_all, 2),
        "hl20": ewm(mean_all, 20),
    }


def evaluate(table: pd.DataFrame, columns: list[str], penalty: float) -> dict[str, float]:
    layer.STRENGTH["residual"] = penalty
    result = {}
    for split, rows in layer.split_rows(layer.walk_forward(table, "residual", columns)).items():
        rows = rows[rows["horizon"].isin(layer.SELECTED_HORIZONS)]
        base = [check_horizon_hit(p, a, h) for p, a, h in zip(rows["pred"], rows["actual"], rows["horizon"])]
        result[split] = round(float(rows["new_hit"].mean() - np.mean(base)) * 100.0, 2)
        result[f"{split}_flips"] = int((np.sign(rows["new_pred"]) != np.sign(rows["pred"])).sum())
    return result


def main() -> None:
    db = PostgresManager()
    heads = load_labeled_headlines(db)
    base = layer.hybrid_hits(layer.wide_table(layer.load_variant("uni")))
    base = base[base["horizon"].isin(layer.SELECTED_HORIZONS)]
    sessions = sorted(load_trading_dates(db))
    per_symbol = {s: build_remedies(heads, sessions, s) for s in FOCUS_6}
    names = list(next(iter(per_symbol.values())))
    results: dict = {}
    best: tuple[float, str, str, float] | None = None
    print("Gain at 5D/10D/15D against the base forecast (pp); flips in brackets")
    for name in names:
        vectors = pd.concat(
            [per_symbol[s][name].rename_axis("trade_date").reset_index().assign(symbol=s) for s in FOCUS_6], ignore_index=True
        )
        table = base.merge(vectors, on=["symbol", "trade_date"], how="left")
        penalties = (3000.0, 10000.0) if name == "strong_penalty" else PENALTIES
        for group, columns in CHANNEL_GROUPS.items():
            for penalty in penalties:
                res = evaluate(table, columns, penalty)
                results[f"{name}/{group}/{penalty:.0f}"] = res
                print(f"{name:<20}{group:<10}{penalty:>7.0f}  LAST-90 {res['LAST-90']:+6.2f} ({res['LAST-90_flips']:>4})  PRE-90 {res['PRE-90']:+6.2f} ({res['PRE-90_flips']:>4})", flush=True)
                # A candidate must help on both periods and actually change some forecasts.
                if res["LAST-90_flips"] >= 10 and res["PRE-90_flips"] >= 10:
                    score = min(res["LAST-90"], res["PRE-90"])
                    if best is None or score > best[0]:
                        best = (score, name, group, penalty)
    if best is not None:
        _, name, group, penalty = best
        vectors = pd.concat(
            [per_symbol[s][name].rename_axis("trade_date").reset_index().assign(symbol=s) for s in FOCUS_6], ignore_index=True
        )
        table = base.merge(vectors, on=["symbol", "trade_date"], how="left")
        columns = CHANNEL_GROUPS[group]
        real = evaluate(table, columns, penalty)
        offsets = np.linspace(20, table["trade_date"].nunique() - 20, PLACEBO_OFFSETS).astype(int)
        placebo = [evaluate(layer.slide_vectors(table, columns, int(k)), columns, penalty) for k in offsets]
        results["best"] = {"name": name, "group": group, "penalty": penalty, **real}
        print(f"\nBest on both periods: {name}/{group}/{penalty:.0f} {real}")
        for split in ("LAST-90", "PRE-90"):
            values = np.array([p[split] for p in placebo])
            share = float((values >= real[split]).mean())
            results["best"][f"{split}_moved_date_share"] = round(share, 3)
            print(f"  {split}: moved-date mean {values.mean():+.2f}, max {values.max():+.2f}, share at or above real {share:.3f}")
    path = BASE / "timestral" / "news_decay_remedies.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
