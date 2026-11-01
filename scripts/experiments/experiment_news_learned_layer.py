#!/usr/bin/env python
"""Teach a small model what the news and political vectors mean, on top of the existing forecast.

Timestral's weights are pretrained and do not know what a covariate channel represents. Here a stacker is refit on the
first trading day of each month, using only rows whose outcomes were realized before that day. It runs per horizon and
pools the 6 focus stocks. Models:

- `logit`: direction from the base forecast plus vectors, keeping the base forecast's size.
- `residual`: base forecast plus a ridge estimate of its error.
- `trust`: flips the base call only when the model expects it to be wrong.

Controls: the same model with the base forecast only (`none`), and with session-shuffled vectors (`shuffled_*`). The
shock switch is a rule with no training: after a large political move, keep that direction for 3D and 5D for 5 sessions.

    PYTHONPATH=. .venv/bin/python scripts/experiments/experiment_news_learned_layer.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.data.bronze.news import load_trading_dates
from mdk_trading_oracle.data.gold.tertip_multi_horizon_crowning import constant_call_hit_rates
from mdk_trading_oracle.models.timestral_forecaster import HORIZON_DAYS, check_horizon_hit
from scripts.experiments.experiment_timestral_news_covariates import (
    BASE,
    EVAL_SESSIONS,
    FLOW_COLS,
    FOCUS_6,
    KEYWORD_COLS,
    LLM_COLS,
    POLITICAL_COLS,
    SIGNED_COLS,
    STEP_INDEX,
    build_covariates,
    hybrid_hits,
    load_frame,
    load_variant,
    paired_interval,
    wide_table,
)

FEATURE_SETS = {
    "none": [],
    "flow": FLOW_COLS,
    "keyword": KEYWORD_COLS,
    "political": POLITICAL_COLS,
    "llm": LLM_COLS,
    "llm_political": [*LLM_COLS, *POLITICAL_COLS],
    "flow_political": [*FLOW_COLS, *POLITICAL_COLS],
    "all": [*FLOW_COLS, *KEYWORD_COLS, *LLM_COLS, *POLITICAL_COLS],
    "political_events_only": [c for c in POLITICAL_COLS if c != "event_reaction_pct"],
    "political_reaction_only": ["event_reaction_pct"],
    "political_domestic": ["event_election", "event_econ_management", "event_opposition_legal", "event_peace_process"],
    "political_foreign": ["event_leader_us", "event_leader_russia"],
    "signed": SIGNED_COLS,
    "signed_foreign": ["signed_us", "signed_russia", "contact_us", "contact_russia"],
    "signed_domestic": ["signed_risk", "signed_relief"],
    "political_plus_signed": [*POLITICAL_COLS, *SIGNED_COLS],
}
SHUFFLED_SETS = ("political", "llm", "all")
MIN_TRAIN_ROWS = 300
STRENGTH = {"logit": 0.05, "residual": 300.0, "trust": 0.05}
TRUST_FLIP_BELOW = 0.45
ROLLING_SCALE_SESSIONS = 60
CLIP_Z = 3.0
SELECTED_HORIZONS = ("5d", "10d", "15d")
PLACEBO_SEEDS = 30
SHOCK_REACTION_PCT = 3.0
SHOCK_WINDOW = 5
SHOCK_HORIZONS = ("3d", "5d")


def load_base_table() -> pd.DataFrame:
    """Base forecasts with the gate off, plus the vectors each session could see."""
    base = hybrid_hits(wide_table(load_variant("uni"))).copy()
    db = PostgresManager()
    trading_dates = load_trading_dates(db)
    events = pd.read_csv(Path(__file__).parents[2] / "config" / "political_events.csv", dtype=str, keep_default_na=False)
    parts = []
    for symbol in FOCUS_6:
        cov = build_covariates(db, trading_dates, symbol, load_frame(symbol), events)
        parts.append(cov.drop(columns="__zeros__").rename_axis("trade_date").reset_index().assign(symbol=symbol))
    return base.merge(pd.concat(parts, ignore_index=True), on=["symbol", "trade_date"], how="left")


def rolling_scale(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Scale each vector by its own trailing window, using only earlier and current sessions.

    News coverage grows sharply toward the present, so a scale fitted on older sessions makes recent values explode.
    """
    sessions = df.drop_duplicates(["symbol", "trade_date"]).sort_values(["symbol", "trade_date"])[["symbol", "trade_date", *columns]]
    grouped = sessions.groupby("symbol")[columns]
    mean = grouped.transform(lambda x: x.rolling(ROLLING_SCALE_SESSIONS, min_periods=20).mean())
    std = grouped.transform(lambda x: x.rolling(ROLLING_SCALE_SESSIONS, min_periods=20).std()).replace(0.0, np.nan)
    sessions[columns] = ((sessions[columns] - mean) / std).clip(-CLIP_Z, CLIP_Z).fillna(0.0)
    return df.drop(columns=columns).merge(sessions, on=["symbol", "trade_date"], how="left")


def shuffle_vectors(df: pd.DataFrame, columns: list[str], seed: int) -> pd.DataFrame:
    """Reassign each session's vectors to another session, per stock, leaving forecasts and outcomes in place."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    sessions = np.array(sorted(df["trade_date"].unique()))
    mapping = dict(zip(sessions, rng.permutation(sessions)))
    source = df.drop_duplicates(["symbol", "trade_date"]).set_index(["symbol", "trade_date"])[columns]
    keys = pd.MultiIndex.from_arrays([df["symbol"], df["trade_date"].map(mapping)])
    out[columns] = source.reindex(keys).to_numpy()
    return out


def slide_vectors(df: pd.DataFrame, columns: list[str], offset: int) -> pd.DataFrame:
    """Slide each stock's vector series through time, keeping its shape and persistence but breaking its timing."""
    sessions = np.array(sorted(df["trade_date"].unique()))
    mapping = dict(zip(sessions, np.roll(sessions, offset)))
    source = df.drop_duplicates(["symbol", "trade_date"]).set_index(["symbol", "trade_date"])[columns]
    keys = pd.MultiIndex.from_arrays([df["symbol"], df["trade_date"].map(mapping)])
    out = df.copy()
    out[columns] = source.reindex(keys).to_numpy()
    return out


def first_trading_days(dates: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for d in dates:
        seen.setdefault(d[:7], d)
    return sorted(seen.values())


def fit_predict(kind: str, train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """New forecast for `test`. No intercept, so the layer cannot learn the training period's market drift."""
    all_cols = ["pred", *columns]
    mean, std = train[all_cols].mean(), train[all_cols].std().replace(0.0, 1.0)
    # The base forecast keeps its zero point: its sign carries the direction.
    mean["pred"] = 0.0
    x_train = ((train[all_cols] - mean) / std).clip(-CLIP_Z, CLIP_Z).fillna(0.0).to_numpy()
    x_test = ((test[all_cols] - mean) / std).clip(-CLIP_Z, CLIP_Z).fillna(0.0).to_numpy()
    base = test["pred"].to_numpy(float)
    if kind == "logit":
        model = LogisticRegression(C=STRENGTH[kind], fit_intercept=False, max_iter=500).fit(x_train, train["actual"] > 0)
        up = model.predict_proba(x_test)[:, list(model.classes_).index(True)] >= 0.5
        return np.where(up, 1.0, -1.0) * np.abs(base)
    if kind == "residual":
        model = Ridge(alpha=STRENGTH[kind], fit_intercept=False).fit(x_train, train["actual"] - train["pred"])
        return base + model.predict(x_test)
    correct = np.array([check_horizon_hit(p, a, h) for p, a, h in zip(train["pred"], train["actual"], train["horizon"])])
    x_abs_train, x_abs_test = x_train.copy(), x_test.copy()
    x_abs_train[:, 0], x_abs_test[:, 0] = np.abs(x_train[:, 0]), np.abs(x_test[:, 0])
    model = LogisticRegression(C=STRENGTH[kind], max_iter=500).fit(x_abs_train, correct)
    right = model.predict_proba(x_abs_test)[:, list(model.classes_).index(True)]
    return np.where(right < TRUST_FLIP_BELOW, -base, base)


def walk_forward(df: pd.DataFrame, kind: str, columns: list[str]) -> pd.DataFrame:
    crowns = first_trading_days(sorted(df["trade_date"].unique()))
    rows = []
    for h, g in df.groupby("horizon"):
        for i, crown in enumerate(crowns):
            end = crowns[i + 1] if i + 1 < len(crowns) else "9999"
            test = g[(g["trade_date"] >= crown) & (g["trade_date"] < end)]
            train = g[g["target_date_end"] < crown]
            if test.empty or len(train) < MIN_TRAIN_ROWS:
                continue
            rows.append(test.assign(new_pred=fit_predict(kind, train, test, columns)))
    out = pd.concat(rows, ignore_index=True)
    out["new_hit"] = [check_horizon_hit(p, a, h) for p, a, h in zip(out["new_pred"], out["actual"], out["horizon"])]
    return out


def shock_switch(df: pd.DataFrame) -> pd.DataFrame:
    """After a large political reaction, call that direction for the configured horizons over the next sessions."""
    any_sym = df[df["symbol"] == FOCUS_6[0]].drop_duplicates("trade_date").sort_values("trade_date")
    sessions = any_sym["trade_date"].tolist()
    reaction = any_sym["event_reaction_pct"].fillna(0.0).to_numpy(float)
    # The decayed reaction jumps on the session a new event becomes known; recover that jump.
    decay = 0.5 ** (1 / 5)
    alpha = 1.0 - decay
    jump = np.r_[0.0, (reaction[1:] - decay * reaction[:-1]) / alpha]
    active: dict[str, float] = {}
    for t, value in enumerate(jump):
        if abs(value) >= SHOCK_REACTION_PCT:
            for d in sessions[t:t + SHOCK_WINDOW]:
                active[d] = float(np.sign(value))
    out = df.copy()
    direction = out["trade_date"].map(active)
    fire = direction.notna() & out["horizon"].isin(SHOCK_HORIZONS)
    out["new_pred"] = np.where(fire, direction.fillna(1.0) * out["pred"].abs(), out["pred"])
    out["new_hit"] = [check_horizon_hit(p, a, h) for p, a, h in zip(out["new_pred"], out["actual"], out["horizon"])]
    return out


def split_rows(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    last_index = df.sort_values("trade_date").groupby(["symbol", "horizon"]).tail(EVAL_SESSIONS).index
    last = df.loc[last_index]
    start = last.groupby(["symbol", "horizon"])["trade_date"].min()
    first = pd.Series([start[(s, h)] for s, h in zip(df["symbol"], df["horizon"])], index=df.index)
    return {"LAST-90": last, "PRE-90": df[df["target_date_end"] < first]}


def score(res: pd.DataFrame, control: pd.DataFrame | None, rng: np.random.Generator) -> dict:
    out: dict = {"hit": {h: round(float(res.loc[res["horizon"] == h, "new_hit"].mean() * 100), 2) for h in sorted(res["horizon"].unique(), key=HORIZON_DAYS.get)}}
    out["base_hit"] = {h: round(float(np.mean([check_horizon_hit(p, a, h) for p, a in zip(g["pred"], g["actual"])]) * 100), 2) for h, g in res.groupby("horizon")}
    bars = {h: constant_call_hit_rates(g["actual"].to_numpy(float), HORIZON_DAYS[h]) for h, g in res.groupby("horizon")}
    out["beats_both"] = [h for h, v in out["hit"].items() if v > max(bars[h])]
    keys = ["symbol", "trade_date", "horizon"]
    m = res[[*keys, "pred", "actual", "new_pred", "new_hit"]].copy()
    m["base_hit_row"] = [check_horizon_hit(p, a, h) for p, a, h in zip(m["pred"], m["actual"], m["horizon"])]
    m["d"] = m["new_hit"].astype(float) - m["base_hit_row"].astype(float)
    out["vs_base_pp"] = round(float(m["d"].mean() * 100), 2)
    out["vs_base_interval"] = [round(x, 2) for x in paired_interval(m, rng)]
    out["flips"] = int((np.sign(m["new_pred"]) != np.sign(m["pred"])).sum())
    out["wins"], out["losses"] = int((m["d"] > 0).sum()), int((m["d"] < 0).sum())
    if control is not None:
        c = m.merge(control[[*keys, "new_hit"]], on=keys, suffixes=("", "_control"))
        c["d"] = c["new_hit"].astype(float) - c["new_hit_control"].astype(float)
        out["vs_control_pp"] = round(float(c["d"].mean() * 100), 2)
        out["vs_control_interval"] = [round(x, 2) for x in paired_interval(c, rng)]
    return out


def placebo_test(df: pd.DataFrame, kind: str, name: str, horizons: tuple[str, ...]) -> dict:
    """Is the real timing better than the same vector series slid to other dates, across many offsets?"""
    columns = FEATURE_SETS[name]

    def gain(table: pd.DataFrame, split: str) -> float:
        rows = split_rows(walk_forward(table, kind, columns))[split]
        rows = rows[rows["horizon"].isin(horizons)]
        base = np.mean([check_horizon_hit(p, a, h) for p, a, h in zip(rows["pred"], rows["actual"], rows["horizon"])])
        return float(rows["new_hit"].mean() - base) * 100.0

    out: dict = {"kind": kind, "features": name, "horizons": list(horizons)}
    for split in ("LAST-90", "PRE-90"):
        real = gain(df, split)
        n_sessions = df["trade_date"].nunique()
        offsets = np.linspace(20, n_sessions - 20, PLACEBO_SEEDS).astype(int)
        placebo = np.array([gain(slide_vectors(df, columns, int(k)), split) for k in offsets])
        out[split] = {
            "real_gain_pp": round(real, 2),
            "placebo_mean_pp": round(float(placebo.mean()), 2),
            "placebo_max_pp": round(float(placebo.max()), 2),
            "share_of_placebos_at_or_above_real": round(float((placebo >= real).mean()), 3),
        }
        print(f"  {kind}/{name} {split}: {out[split]}", flush=True)
    return out


def report(name: str, stats: dict) -> None:
    hits = " ".join(f"{h}={v:5.1f}" for h, v in stats["hit"].items())
    control = f" vs_ctrl={stats['vs_control_pp']:+5.2f} {stats['vs_control_interval']}" if "vs_control_pp" in stats else ""
    print(f"  {name:<26} {hits} | vs_base={stats['vs_base_pp']:+5.2f} {stats['vs_base_interval']} flips={stats['flips']} W/L={stats['wins']}/{stats['losses']}{control} beat_both={stats['beats_both']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--placebo", nargs=2, metavar=("KIND", "FEATURES"), help="Run only the many-shuffle test")
    ap.add_argument("--rolling-scale", action="store_true", help="Scale vectors on a trailing window first")
    args = ap.parse_args()
    df = load_base_table()
    vector_cols = [*FLOW_COLS, *KEYWORD_COLS, *LLM_COLS, *POLITICAL_COLS, *SIGNED_COLS]
    if args.rolling_scale:
        df = rolling_scale(df, vector_cols)
    if args.placebo:
        placebo_test(df, args.placebo[0], args.placebo[1], SELECTED_HORIZONS)
        return
    print(f"rows={len(df)}")
    rng = np.random.default_rng(23)
    results: dict = {}
    for kind in ("logit", "residual", "trust"):
        runs = {name: walk_forward(df, kind, cols) for name, cols in FEATURE_SETS.items()}
        for name in SHUFFLED_SETS:
            shuffled = shuffle_vectors(df, FEATURE_SETS[name], seed=101)
            runs[f"shuffled_{name}"] = walk_forward(shuffled, kind, FEATURE_SETS[name])
        results[kind] = {}
        for split in ("LAST-90", "PRE-90"):
            results[kind][split] = {}
            print(f"\n=== {kind} / {split} ===")
            control = split_rows(runs["none"])[split]
            for name, res in runs.items():
                stats = score(split_rows(res)[split], None if name == "none" else control, rng)
                results[kind][split][name] = stats
                report(name, stats)
    shock = shock_switch(df)
    results["shock_switch"] = {}
    print("\n=== shock switch (rule, no training) ===")
    for split, rows in split_rows(shock).items():
        stats = score(rows, None, rng)
        results["shock_switch"][split] = stats
        report(split, stats)
    path = BASE / "timestral" / "news_learned_layer_results.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {path}; horizons {list(STEP_INDEX)}")


if __name__ == "__main__":
    main()
