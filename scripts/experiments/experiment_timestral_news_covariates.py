#!/usr/bin/env python
"""Feed news and political vectors into Timestral-209M as past covariates, and grade the forecasts.

Every variant forecasts the same origins with the same price context. Only `past_covariates` changes, and each origin
sees covariate values up to and including its own session. Two controls run alongside the real variants because adding
any covariate row moves the forecast: `placebo_zeros` (all-zero rows) and `placebo_shuffled` (the `all` rows with their
dates permuted). A real signal has to beat the univariate model and both controls.

    PYTHONPATH=. .venv/bin/python scripts/experiments/experiment_timestral_news_covariates.py --forecast
    PYTHONPATH=. .venv/bin/python scripts/experiments/experiment_timestral_news_covariates.py --evaluate

Caveats are recorded in docs/AGENTIC_DECISIONS.md, D-019.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.data.bronze.news import (
    POLITICS_SCOPE,
    detect_explicit_title_stocks,
    load_headlines_with_sessions,
    load_trading_dates,
    map_pubdate_to_trading_session,
)
from mdk_trading_oracle.data.gold.tertip_multi_horizon_crowning import constant_call_hit_rates
from mdk_trading_oracle.models.timestral_forecaster import (
    HORIZON_DAYS,
    RAW_CACHE_DIR,
    blend_policy_c_with_timestral,
    check_horizon_hit,
    get_timestral_forecaster,
    sanitize_bist_log_prices,
    size_directional_call,
)

BASE = Path.home() / "data" / "mdk_oracle" / "experiments"
OUT_DIR = BASE / "timestral" / "news_covariates"
FOCUS_6 = ["AKBNK", "ASELS", "GARAN", "ISCTR", "THYAO", "YKBNK"]
PRIORITY_7 = [*FOCUS_6, "TTKOM"]
CONTEXTS = (32, 64, 128, 256)
STEP_INDEX = {"1d": 0, "3d": 2, "5d": 4, "10d": 9, "15d": 14, "30d": 29}
HALFLIFE = 5
SURPRISE_HALFLIFE = 20
BATCH = 64
EVAL_SESSIONS = 90
BOOTSTRAPS = 2000
PROMPT_VERSION = "news_classifier_v2"

FLOW_COLS = ["mlb_5d_share_pct", "kamu_5d_share_pct", "big5_5d_share_pct", "three_forces_clash_score"]
KEYWORD_COLS = ["fon_krizi_ewm5", "bofa_sell_ewm5", "kamu_floor_ewm5", "bullish_catalyst_ewm5"]
EVENT_CATEGORIES = ["ELECTION", "ECON_MANAGEMENT", "OPPOSITION_LEGAL", "PEACE_PROCESS", "LEADER_US", "LEADER_RUSSIA"]
LLM_INTENSITIES = [
    "fon_krizi", "bofa_sell", "kamu_floor", "bullish_catalyst", "geo_escalation", "geo_peace",
    "domestic_political_risk", "domestic_political_relief",
]
LLM_COLS = [*LLM_INTENSITIES, "tone_us", "tone_russia"]
POLITICAL_COLS = [f"event_{c.lower()}" for c in EVENT_CATEGORIES] + ["event_reaction_pct"]
SIGNED_COLS = ["signed_risk", "signed_relief", "signed_us", "signed_russia", "contact_us", "contact_russia"]
KNOWN_ELECTIONS = ("2023-05-14", "2023-05-28", "2024-03-31")
VARIANT_CHANNELS = {
    "uni": [],
    "placebo_zeros": ["__zeros__"],
    "flow": FLOW_COLS,
    "keyword_news": KEYWORD_COLS,
    "political": POLITICAL_COLS,
    "llm": LLM_COLS,
    "llm_political": [*LLM_COLS, *POLITICAL_COLS],
    "all": [*KEYWORD_COLS, *FLOW_COLS, *LLM_COLS, *POLITICAL_COLS],
    "placebo_shuffled": [*KEYWORD_COLS, *FLOW_COLS, *LLM_COLS, *POLITICAL_COLS],
    "signed": SIGNED_COLS,
    "known_scheduled": [],
    "foreign_surprise": ["event_leader_us", "event_leader_russia", "sur_fon_krizi", "sur_bofa_sell", "sur_kamu_floor", "sur_bullish_catalyst"],
    "fresh_politics": ["fresh_domestic_political_risk", "fresh_domestic_political_relief"],
}


def causal_ewm(values: pd.Series) -> pd.Series:
    return values.ewm(halflife=HALFLIFE, adjust=False).mean()


def political_channels(dates: list[str], close: np.ndarray, events: pd.DataFrame) -> pd.DataFrame:
    """Decayed event indicators per category plus the decayed signed reaction, from the session each event is known.

    An event date has no reliable time, so it starts at the next session's close, when its reaction is also known.
    """
    pos = {d: i for i, d in enumerate(dates)}
    raw = pd.DataFrame(0.0, index=dates, columns=POLITICAL_COLS)
    for e in events[events["category"].isin(EVENT_CATEGORIES)].itertuples(index=False):
        session = map_pubdate_to_trading_session(datetime.strptime(e.event_date, "%Y-%m-%d"), dates, True)
        before = [d for d in dates if d < e.event_date]
        if session is None or not before:
            continue
        t = pos[session]
        raw.iloc[t, raw.columns.get_loc(f"event_{e.category.lower()}")] += 1.0
        raw.iloc[t, raw.columns.get_loc("event_reaction_pct")] += (close[t] / close[pos[before[-1]]] - 1.0) * 100.0
    return raw.apply(causal_ewm)


def signed_channels(dates: list[str], scored: pd.DataFrame) -> pd.DataFrame:
    """Decayed direction of each event from the LLM's reading of its text, from the session the event is known."""
    pos = {d: i for i, d in enumerate(dates)}
    raw = pd.DataFrame(0.0, index=dates, columns=SIGNED_COLS)
    for e in scored.itertuples(index=False):
        session = map_pubdate_to_trading_session(datetime.strptime(e.event_date, "%Y-%m-%d"), dates, True)
        if session is None:
            continue
        t = pos[session]
        raw.iloc[t, raw.columns.get_loc("signed_risk")] += float(e.domestic_political_risk)
        raw.iloc[t, raw.columns.get_loc("signed_relief")] += float(e.domestic_political_relief)
        if e.foreign_counterpart == "US":
            raw.iloc[t, raw.columns.get_loc("signed_us")] += float(e.foreign_relations_tone)
            raw.iloc[t, raw.columns.get_loc("contact_us")] += 1.0
        elif e.foreign_counterpart == "RUSSIA":
            raw.iloc[t, raw.columns.get_loc("signed_russia")] += float(e.foreign_relations_tone)
            raw.iloc[t, raw.columns.get_loc("contact_russia")] += 1.0
    return raw.apply(causal_ewm)


def known_schedule(dates: list[str], meetings: list[str]) -> np.ndarray:
    """Days with a scheduled MPC decision or election, published well in advance. Covers 30 business days past the data."""
    future = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(dates[-1], periods=31)[1:]]
    timeline = [*dates, *future]
    return np.array(
        [[float(d in set(meetings)) for d in timeline], [float(d in set(KNOWN_ELECTIONS)) for d in timeline]], dtype=np.float32
    )


def saturating_sum(values: pd.Series) -> float:
    return float(1.0 - np.prod(1.0 - np.clip(values.to_numpy(float), 0.0, 0.98)))


def llm_channels(db: PostgresManager, trading_dates: list[str], dates: list[str], symbol: str, fresh: bool = False) -> pd.DataFrame:
    """Daily LLM scores for one stock from market-wide headlines and those naming it, decayed unless `fresh`."""
    heads = load_headlines_with_sessions(db, trading_dates)
    labels = db.query_df(
        f"SELECT headline_id, {', '.join(LLM_INTENSITIES)}, foreign_relations_tone, foreign_counterpart "
        "FROM silver_news_llm_labels WHERE prompt_version = %s",
        [PROMPT_VERSION],
    )
    df = heads.merge(labels, on="headline_id", how="inner")
    if df.empty:
        empty = pd.DataFrame(0.0, index=dates, columns=LLM_COLS)
        return empty.add_prefix("fresh_") if fresh else empty
    named = [detect_explicit_title_stocks(str(t)) for t in df["title"]]
    market_wide = df["scope"].isin(["MACRO", POLITICS_SCOPE]).to_numpy() & np.array([not n for n in named])
    about_stock = np.array([symbol in n for n in named])
    df = df[market_wide | about_stock]
    daily = pd.DataFrame(0.0, index=dates, columns=LLM_COLS)
    for session, g in df.groupby("effective_trade_date"):
        if session not in daily.index:
            continue
        for col in LLM_INTENSITIES:
            daily.loc[session, col] = saturating_sum(g[col])
        for name, code in (("tone_us", "US"), ("tone_russia", "RUSSIA")):
            tones = g.loc[g["foreign_counterpart"] == code, "foreign_relations_tone"]
            daily.loc[session, name] = float(tones.mean()) if len(tones) else 0.0
    if fresh:
        return daily.add_prefix("fresh_")
    return daily.apply(causal_ewm)


def llm_surprise_channels(db: PostgresManager, trading_dates: list[str], dates: list[str], symbol: str) -> pd.DataFrame:
    """Each session's average headline intensity minus its own trailing average, so article count does not matter."""
    heads = load_headlines_with_sessions(db, trading_dates)
    labels = db.query_df(
        f"SELECT headline_id, {', '.join(LLM_INTENSITIES)} FROM silver_news_llm_labels WHERE prompt_version = %s",
        [PROMPT_VERSION],
    )
    df = heads.merge(labels, on="headline_id", how="inner")
    named = [detect_explicit_title_stocks(str(t)) for t in df["title"]]
    market_wide = df["scope"].isin(["MACRO", POLITICS_SCOPE]).to_numpy() & np.array([not n for n in named], dtype=bool)
    about_stock = np.array([symbol in n for n in named], dtype=bool)
    mean = df[market_wide | about_stock].groupby("effective_trade_date")[LLM_INTENSITIES].mean().reindex(dates).fillna(0.0)
    return (mean - mean.ewm(halflife=SURPRISE_HALFLIFE, adjust=False).mean()).add_prefix("sur_")


def build_covariates(db: PostgresManager, trading_dates: list[str], symbol: str, frame: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    dates = frame["td"].tolist()
    regimes = pd.read_parquet(RAW_CACHE_DIR / "agentic_news_regimes.parquet")
    regimes = regimes[regimes["symbol"] == symbol].assign(td=lambda x: x["trade_date"].astype(str).str[:10]).set_index("td")
    cov = regimes.reindex(dates)[[*FLOW_COLS, *KEYWORD_COLS]].astype(float).ffill().fillna(0.0)
    cov = cov.join(political_channels(dates, frame["adj_close_price"].to_numpy(float), events))
    cov = cov.join(llm_channels(db, trading_dates, dates, symbol))
    fresh = llm_channels(db, trading_dates, dates, symbol, fresh=True)
    cov = cov.join(fresh)
    cov["fresh_net_sentiment"] = (
        fresh["fresh_bullish_catalyst"] + fresh["fresh_domestic_political_relief"] + fresh["fresh_geo_peace"]
        + fresh["fresh_tone_us"] + fresh["fresh_tone_russia"] - fresh["fresh_fon_krizi"] - fresh["fresh_bofa_sell"]
        - fresh["fresh_domestic_political_risk"] - fresh["fresh_geo_escalation"]
    )
    cov = cov.join(llm_surprise_channels(db, trading_dates, dates, symbol))
    scored_path = Path(__file__).parents[2] / "config" / "political_events_scored.csv"
    if scored_path.exists():
        cov = cov.join(signed_channels(dates, pd.read_csv(scored_path, dtype=str, keep_default_na=False)))
    else:
        cov = cov.join(pd.DataFrame(0.0, index=cov.index, columns=SIGNED_COLS))
    cov["__zeros__"] = 0.0
    return cov


def forecast_variant(
    variant: str, symbol: str, frame: pd.DataFrame, cov: pd.DataFrame, origins: list[int], known: np.ndarray | None = None
) -> pd.DataFrame:
    forecaster = get_timestral_forecaster()
    log_px = sanitize_bist_log_prices(frame["adj_close_price"].to_numpy(float))
    columns = VARIANT_CHANNELS[variant]
    matrix = cov[columns].to_numpy(np.float32).T if columns else None
    if variant == "placebo_shuffled":
        # Permute whole sessions with a fixed seed, so the rows keep their distribution but lose their dates.
        rng = np.random.default_rng(sum(map(ord, symbol)))
        matrix = matrix[:, rng.permutation(matrix.shape[1])]
    rows: list[dict] = []
    dates = frame["td"].tolist()
    for length in CONTEXTS:
        valid = [t for t in origins if t >= length - 1]
        for start in range(0, len(valid), BATCH):
            batch = valid[start:start + BATCH]
            context = np.stack([log_px[t - length + 1:t + 1] for t in batch]).astype(np.float32)[:, None, :]
            kwargs = {}
            if matrix is not None:
                kwargs["past_covariates"] = np.stack([matrix[:, t - length + 1:t + 1] for t in batch])
            if variant == "known_scheduled":
                kwargs["known_covariates"] = np.stack([known[:, t - length + 1:t + 31] for t in batch])
            quantiles = forecaster.forecast(context, prediction_length=30, clip_nonnegative=False, **kwargs).quantiles.numpy()[:, 0]
            for i, t in enumerate(batch):
                base = float(context[i, 0, -1])
                for horizon, step in STEP_INDEX.items():
                    pct = (np.exp((quantiles[i, step] - base) / 100.0) - 1.0) * 100.0
                    rows.append({
                        "symbol": symbol, "trade_date": dates[t], "horizon": horizon, "L": length,
                        "q25": float(pct[5]), "med": float(pct[10]), "q75": float(pct[15]),
                    })
    return pd.DataFrame(rows)


def load_frame(symbol: str) -> pd.DataFrame:
    frame = pd.read_parquet(BASE / "feature_importance" / "frames" / f"{symbol}.parquet", columns=["trade_date", "adj_close_price"])
    frame["td"] = frame["trade_date"].astype(str).str[:10]
    return frame.sort_values("td").reset_index(drop=True)


def run_forecasts(variants: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db = PostgresManager()
    trading_dates = load_trading_dates(db)
    events = pd.read_csv(Path(__file__).parents[2] / "config" / "political_events.csv", dtype=str, keep_default_na=False)
    experiment_dates = sorted(pd.read_parquet(RAW_CACHE_DIR / "direction_experiment_data.parquet", columns=["trade_date"])["trade_date"].unique())
    meetings = db.query_df("SELECT meeting_date::text AS d FROM bronze_tcmb_mpc_meetings WHERE meeting_type = 'scheduled'")["d"].tolist()
    for symbol in PRIORITY_7:
        frame = load_frame(symbol)
        cov = build_covariates(db, trading_dates, symbol, frame, events)
        origins = [i for i, d in enumerate(frame["td"]) if d in set(experiment_dates)]
        known = known_schedule(frame["td"].tolist(), meetings)
        for variant in variants:
            path = OUT_DIR / f"{variant}__{symbol}.parquet"
            if path.exists():
                continue
            forecast_variant(variant, symbol, frame, cov, origins, known).to_parquet(path, index=False)
            print(f"{variant} {symbol} done", flush=True)


def load_variant(variant: str) -> pd.DataFrame:
    parts = [pd.read_parquet(OUT_DIR / f"{variant}__{s}.parquet") for s in PRIORITY_7]
    return pd.concat(parts, ignore_index=True)


def wide_table(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per stock, session and horizon, with the same multi-scale and basket columns as production."""
    keys = ["symbol", "trade_date", "horizon"]
    med = raw.pivot_table(index=keys, columns="L", values="med")
    med.columns = [f"ts{c}_med" for c in med.columns]
    l128 = raw[raw["L"] == 128].set_index(keys)[["q25", "q75"]].rename(columns={"q25": "ts128_q25", "q75": "ts128_q75"})
    wide = med.join(l128).reset_index()
    wide["tsshort_med"] = wide[["ts32_med", "ts64_med", "ts128_med"]].mean(axis=1)
    wide["tsms3_med"] = wide[["ts64_med", "ts128_med", "ts256_med"]].mean(axis=1)
    basket = wide[wide["symbol"].isin(FOCUS_6)].groupby(["trade_date", "horizon"], as_index=False).agg(
        mkt6_ts128_med=("ts128_med", "mean"), mkt6_ts64_med=("ts64_med", "mean"), mkt6_tsms3_med=("tsms3_med", "mean")
    )
    return wide.merge(basket, on=["trade_date", "horizon"], how="left")


def actual_returns() -> pd.DataFrame:
    rows = []
    for symbol in PRIORITY_7:
        frame = load_frame(symbol)
        px = frame["adj_close_price"].to_numpy(float)
        for h, n in HORIZON_DAYS.items():
            ret = np.full(len(px), np.nan)
            ret[:-n] = (px[n:] / px[:-n] - 1.0) * 100.0
            rows.append(pd.DataFrame({"symbol": symbol, "trade_date": frame["td"], "horizon": h, "actual": ret, "idx": np.arange(len(px))}))
    return pd.concat(rows, ignore_index=True).dropna(subset=["actual"])


def timestral_hits(wide: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    df = wide.merge(actuals, on=["symbol", "trade_date", "horizon"])
    preds = [
        float(np.atleast_1d(size_directional_call(m, lo, hi, h))[0])
        for m, lo, hi, h in zip(df["ts128_med"], df["ts128_q25"], df["ts128_q75"], df["horizon"])
    ]
    df["pred"] = preds
    df["hit"] = [check_horizon_hit(p, a, h) for p, a, h in zip(df["pred"], df["actual"], df["horizon"])]
    return df[["symbol", "trade_date", "horizon", "actual", "pred", "hit"]]


def hybrid_hits(wide: pd.DataFrame) -> pd.DataFrame:
    """Production blend with the gate off, replacing only the Timestral inputs."""
    base = pd.read_parquet(RAW_CACHE_DIR / "direction_experiment_data.parquet")
    grid = pd.read_parquet(RAW_CACHE_DIR / "timestral_cross_asset_grid.parquet")
    base = base.merge(grid[["symbol", "trade_date", "horizon", "s10_med", "m6_10_med", "p10_med", "mkt6_ts128_mean"]], on=["symbol", "trade_date", "horizon"], how="left")
    replaced = ["ts128_med", "ts128_q25", "ts128_q75", "ts64_med", "tsshort_med", "tsms3_med", "mkt6_ts128_med", "mkt6_ts64_med", "mkt6_tsms3_med"]
    merged = base.drop(columns=replaced).merge(wide[["symbol", "trade_date", "horizon", *replaced]], on=["symbol", "trade_date", "horizon"])
    rows = []
    for r in merged.to_dict("records"):
        pred, _ = blend_policy_c_with_timestral(
            r["polc_crowned"], r["ts128_med"], r["ts128_q25"], r["ts128_q75"], r["horizon"],
            bist30_med=r["bist_l128"], bist30_ret_1d=r["bist30_return_pct"],
            days_since_neg_shock=r["feat_days_since_neg_shock"], days_since_pos_shock=r["feat_days_since_pos_shock"],
            bist30_vs_sma50=r["mkt_bist30_vs_sma50"], bist30_ret_20d=r["mkt_bist30_ret_20d"], ts_row=r, gate_mode="off",
        )
        rows.append({
            "symbol": r["symbol"], "trade_date": r["trade_date"], "horizon": r["horizon"], "target_date_end": r["target_date_end"],
            "actual": float(r["actual"]), "pred": float(pred), "hit": bool(check_horizon_hit(float(pred), float(r["actual"]), r["horizon"])),
        })
    return pd.DataFrame(rows)


def split_masks(df: pd.DataFrame, target_end: pd.Series) -> dict[str, pd.Series]:
    """LAST-90 is each stock-horizon's last 90 sessions; PRE-90 rows have outcomes realized before it starts."""
    keys = df[["symbol", "horizon", "trade_date"]].sort_values("trade_date")
    last = keys.groupby(["symbol", "horizon"]).tail(EVAL_SESSIONS).index
    is_last = df.index.isin(last)
    start = df[is_last].groupby(["symbol", "horizon"])["trade_date"].min()
    first = pd.Series([start[(s, h)] for s, h in zip(df["symbol"], df["horizon"])], index=df.index)
    return {"LAST-90": pd.Series(is_last, index=df.index), "PRE-90": target_end < first}


def paired_interval(diff: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of the hit-rate change, resampling whole sessions because one session's stocks move together."""
    by_date = diff.groupby("trade_date")["d"].agg(["sum", "count"]).to_numpy(float)
    picks = rng.integers(0, len(by_date), size=(BOOTSTRAPS, len(by_date)))
    means = by_date[picks, 0].sum(axis=1) / by_date[picks, 1].sum(axis=1) * 100.0
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(variants: list[str]) -> None:
    actuals = actual_returns()
    rng = np.random.default_rng(11)
    result: dict = {}
    tables = {v: wide_table(load_variant(v)) for v in variants}
    for track, fn in (("timestral_only_7_stocks", lambda w: timestral_hits(w, actuals)), ("hybrid_6_stocks_gate_off", hybrid_hits)):
        hits = {v: fn(tables[v]) for v in variants}
        base = hits["uni"].copy()
        if "target_date_end" not in base.columns:
            n_days = base["horizon"].map(HORIZON_DAYS)
            idx = actuals.set_index(["symbol", "trade_date", "horizon"])["idx"]
            lookup = actuals.groupby("symbol").apply(lambda g: dict(zip(g["idx"], g["trade_date"])))
            pos = [idx[(s, d, h)] for s, d, h in zip(base["symbol"], base["trade_date"], base["horizon"])]
            base["target_date_end"] = [lookup[s].get(p + n, "9999") for s, p, n in zip(base["symbol"], pos, n_days)]
        masks = split_masks(base, base["target_date_end"])
        result[track] = {}
        for split, mask in masks.items():
            result[track][split] = {}
            print(f"\n=== {track} / {split} ===")
            header = f"{'variant':<18}" + "".join(f"{h:>8}" for h in STEP_INDEX) + f"{'mean':>8}{'chg_vs_uni':>12}{'95% interval':>18}{'flips':>7}{'W/L':>9}"
            print(header)
            base_keys = base.loc[mask, ["symbol", "trade_date", "horizon"]]
            for variant in variants:
                g = hits[variant].merge(base_keys, on=["symbol", "trade_date", "horizon"])
                rates = {h: round(float(g.loc[g["horizon"] == h, "hit"].mean() * 100), 2) for h in STEP_INDEX}
                mean_rate = float(np.mean(list(rates.values())))
                entry = {"hit_by_horizon": rates, "mean_hit_pct": round(mean_rate, 2)}
                line = f"{variant:<18}" + "".join(f"{rates[h]:8.2f}" for h in STEP_INDEX) + f"{mean_rate:8.2f}"
                if variant != "uni":
                    m = g.merge(base.loc[mask, ["symbol", "trade_date", "horizon", "hit", "pred"]], on=["symbol", "trade_date", "horizon"], suffixes=("", "_uni"))
                    m["d"] = m["hit"].astype(float) - m["hit_uni"].astype(float)
                    lo, hi = paired_interval(m, rng)
                    flips = int((np.sign(m["pred"]) != np.sign(m["pred_uni"])).sum())
                    wins, losses = int((m["d"] > 0).sum()), int((m["d"] < 0).sum())
                    change = float(m["d"].mean() * 100)
                    entry.update({"change_pp": round(change, 2), "interval_pp": [round(lo, 2), round(hi, 2)], "flips": flips, "wins": wins, "losses": losses})
                    line += f"{change:+12.2f}{f'[{lo:+.2f}, {hi:+.2f}]':>18}{flips:7d}{f'{wins}/{losses}':>9}"
                print(line)
                result[track][split][variant] = entry
            g = base.loc[mask]
            constants = {h: constant_call_hit_rates(g.loc[g["horizon"] == h, "actual"].to_numpy(float), HORIZON_DAYS[h]) for h in STEP_INDEX}
            print(f"{'always-UP':<18}" + "".join(f"{constants[h][0]:8.2f}" for h in STEP_INDEX))
            print(f"{'always-DOWN':<18}" + "".join(f"{constants[h][1]:8.2f}" for h in STEP_INDEX))
            result[track][split]["always_up"] = {h: round(float(constants[h][0]), 2) for h in STEP_INDEX}
            result[track][split]["always_down"] = {h: round(float(constants[h][1]), 2) for h in STEP_INDEX}
    path = BASE / "timestral" / "timestral_news_covariates_results.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forecast", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--variants", nargs="*", default=list(VARIANT_CHANNELS))
    args = ap.parse_args()
    if args.forecast:
        run_forecasts(args.variants)
    if args.evaluate:
        evaluate(args.variants)


if __name__ == "__main__":
    main()
