#!/usr/bin/env python3
"""Zero-Leakage Experiment: Triple-Barrier Win-Probability Classifier + Closing-Auction / VWAP-Control Microstructure
+ Strict Top-K & Multi-Horizon Confluence Filtering across all 30 BIST 30 stocks.

Evaluated strictly walk-forward (monthly refit on labels whose FULL forward barrier window ended
strictly BEFORE the month start) over BOTH:
  - Full 2-Year Holdout (2025-01-01 -> 2026-12-11)
  - Trailing 90 Sessions (ending 2026-12-11)

Compares:
  1. Baseline Pooled Regression (12 Spot+VIOP features) vs
  2. Triple-Barrier Calibrated Classifier (LightGBM + LogisticRegression Blend) on:
     - 12 Spot+VIOP features
     - 12 Spot+VIOP + 5 Microstructure features (MLB W5 closing sweep, W5 accel, MLB VWAP control, CLV, CR5)
  3. Filtering regimes:
     - All days (100%)
     - Strict Top-3 Longs + Top-3 Shorts per day (max 6 calls/day)
     - High-Probability Gate (P(Win) >= 0.60 and >= 0.65)
     - Multi-Horizon Confluence (10D agrees with 5D + Non-Carry-Arb filter)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mdk_trading_oracle.core.db import PostgresManager  # noqa: E402
from mdk_trading_oracle.data.gold.viop_decision_engine import (  # noqa: E402
    CLEAN_FEATURES,
    TRAIN_DAYS,
    _load_clean_panel,
)

MICRO_FEATURES = [
    "mlb_vwap_control_pct",
    "mlb_w5_sweep_share_pct",
    "mlb_w5_vs_early_accel",
    "close_location_value",
    "cr5_concentration",
]

ROUND_TRIP_COST_PCT = 0.10


def load_microstructure_enrichment(db: PostgresManager, base_df: pd.DataFrame) -> pd.DataFrame:
    """Join high/low prices, MLB VWAP control, CR5 concentration, and W5 closing-session sweeps."""
    extra_stock = db.query_df("""
        WITH active_syms AS (
            SELECT DISTINCT underlying_symbol AS sym
            FROM silver_viop_daily_summary
            WHERE NOT is_index_future
        )
        SELECT
            s.trade_date,
            s.canonical_symbol AS symbol,
            MAX(s.adj_high_price) AS adj_high,
            MAX(s.adj_low_price) AS adj_low,
            MAX(s.adj_bofa_buy_vwap) AS adj_bofa_buy_vwap,
            MAX(s.top_5_concentration_ratio) AS cr5_concentration
        FROM silver_daily_stock_summary s
        JOIN active_syms a ON s.canonical_symbol = a.sym
        WHERE s.trade_date >= '2022-01-01'
        GROUP BY 1, 2
    """)

    w5_df = db.query_df("""
        WITH active_syms AS (
            SELECT DISTINCT underlying_symbol AS sym
            FROM silver_viop_daily_summary
            WHERE NOT is_index_future
        ),
        w AS (
            SELECT
                i.trade_date,
                COALESCE(adj.canonical_symbol, i.symbol) AS symbol,
                SUM(CASE WHEN i.window_name = 'closing_session' THEN i.net_flow_tl ELSE 0.0 END) AS mlb_w5_net_tl,
                SUM(CASE WHEN i.window_name != 'closing_session' THEN i.net_flow_tl ELSE 0.0 END) AS mlb_early_net_tl
            FROM silver_intraday_broker_window_summary i
            LEFT JOIN silver_corporate_action_adjustment_periods adj
                ON i.symbol = adj.source_symbol
               AND i.trade_date >= adj.effective_from
               AND i.trade_date <= adj.effective_to
            WHERE i.broker_id = 'MLB'
              AND i.trade_date >= '2022-01-01'
            GROUP BY 1, 2
        )
        SELECT w.trade_date, w.symbol, w.mlb_w5_net_tl, w.mlb_early_net_tl
        FROM w
        JOIN active_syms a ON w.symbol = a.sym
    """)

    extra_stock["trade_date"] = pd.to_datetime(extra_stock["trade_date"])
    w5_df["trade_date"] = pd.to_datetime(w5_df["trade_date"])

    df = base_df.merge(extra_stock, on=["trade_date", "symbol"], how="left")
    df = df.merge(w5_df, on=["trade_date", "symbol"], how="left")

    px = df["adj_close"].astype(float)
    hi = df["adj_high"].astype(float).fillna(px)
    lo = df["adj_low"].astype(float).fillna(px)
    to = df["turnover_tl"].astype(float).replace(0, np.nan)
    bvwap = df["adj_bofa_buy_vwap"].astype(float)

    df["mlb_vwap_control_pct"] = ((px - bvwap) / px * 100.0).clip(-10.0, 10.0).fillna(0.0)
    df["mlb_w5_sweep_share_pct"] = (df["mlb_w5_net_tl"].astype(float).fillna(0.0) / to * 100.0).clip(-20.0, 20.0).fillna(0.0)
    early_share = (df["mlb_early_net_tl"].astype(float).fillna(0.0) / to * 100.0).clip(-20.0, 20.0).fillna(0.0)
    df["mlb_w5_vs_early_accel"] = (df["mlb_w5_sweep_share_pct"] - early_share).clip(-25.0, 25.0).fillna(0.0)
    rng = (hi - lo).replace(0, np.nan)
    df["close_location_value"] = (((px - lo) / rng) * 2.0 - 1.0).clip(-1.0, 1.0).fillna(0.0)
    df["cr5_concentration"] = df["cr5_concentration"].astype(float).clip(0.0, 1.0).fillna(0.5)
    return df


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    horizon_days: int,
    tp_pct: float = 3.0,
    sl_pct: float = 3.0,
) -> pd.DataFrame:
    """Compute point-in-time Triple-Barrier directional labels & exact trade PnL for LONG and SHORT.

    For each row t:
      - `tb_label`: 1 if +tp_pct hit strictly before -sl_pct (or positive close if neither hit);
                    0 if -sl_pct hit strictly before +tp_pct (or negative close if neither hit).
      - `long_pnl`: exact realized % return of a LONG trade with +tp_pct TP / -sl_pct SL / horizon timeout.
      - `short_pnl`: exact realized % return of a SHORT trade with -tp_pct TP / +sl_pct SL / horizon timeout.
      - `tb_end_date`: trade_date[t + horizon_days] (strict zero-leakage horizon end).
    """
    parts = []
    for _, g in df.groupby("symbol", sort=False):
        g = g.sort_values("trade_date").reset_index(drop=True)
        n = len(g)
        closes = g["adj_close"].to_numpy(float)
        highs = g["adj_high"].to_numpy(float)
        lows = g["adj_low"].to_numpy(float)
        dates = g["trade_date"].to_numpy()

        tb_label = np.full(n, np.nan)
        long_pnl = np.full(n, np.nan)
        short_pnl = np.full(n, np.nan)
        end_dates = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")

        for i in range(n - horizon_days):
            p0 = closes[i]
            if not np.isfinite(p0) or p0 <= 0:
                continue
            end_dates[i] = dates[i + horizon_days]
            up_lvl = p0 * (1.0 + tp_pct / 100.0)
            dn_lvl = p0 * (1.0 - sl_pct / 100.0)

            # Long trade outcome (+tp vs -sl)
            l_res = None
            for k in range(1, horizon_days + 1):
                hit_up = highs[i + k] >= up_lvl
                hit_dn = lows[i + k] <= dn_lvl
                if hit_up and not hit_dn:
                    l_res = tp_pct
                    break
                if hit_dn and not hit_up:
                    l_res = -sl_pct
                    break
                if hit_up and hit_dn:
                    # Conservative tie-break: assume stop hit first
                    l_res = -sl_pct
                    break
            if l_res is None:
                l_res = (closes[i + horizon_days] / p0 - 1.0) * 100.0

            # Short trade outcome (-tp vs +sl)
            s_tp_lvl = p0 * (1.0 - tp_pct / 100.0)
            s_sl_lvl = p0 * (1.0 + sl_pct / 100.0)
            s_res = None
            for k in range(1, horizon_days + 1):
                hit_tp = lows[i + k] <= s_tp_lvl
                hit_sl = highs[i + k] >= s_sl_lvl
                if hit_tp and not hit_sl:
                    s_res = tp_pct
                    break
                if hit_sl and not hit_tp:
                    s_res = -sl_pct
                    break
                if hit_tp and hit_sl:
                    s_res = -sl_pct
                    break
            if s_res is None:
                s_res = -(closes[i + horizon_days] / p0 - 1.0) * 100.0

            long_pnl[i] = l_res - ROUND_TRIP_COST_PCT
            short_pnl[i] = s_res - ROUND_TRIP_COST_PCT
            tb_label[i] = 1.0 if l_res > 0 else 0.0

        g[f"tb_label_{horizon_days}d"] = tb_label
        g[f"long_pnl_{horizon_days}d"] = long_pnl
        g[f"short_pnl_{horizon_days}d"] = short_pnl
        g[f"tb_end_{horizon_days}d"] = end_dates
        parts.append(g)

    return pd.concat(parts, ignore_index=True)


def run_tb_walkforward(
    df: pd.DataFrame,
    horizon_days: int,
    features: list[str],
    start_eval: str = "2024-11-01",
) -> pd.DataFrame:
    """Monthly walk-forward pooled Triple-Barrier probability classifier (LogReg + LightGBM ensemble)."""
    all_dates = sorted(df["trade_date"].unique())
    eval_dates = [d for d in all_dates if d >= pd.Timestamp(start_eval)]
    months = sorted({d.strftime("%Y-%m") for d in eval_dates})

    y_col = f"tb_label_{horizon_days}d"
    end_col = f"tb_end_{horizon_days}d"
    lp_col = f"long_pnl_{horizon_days}d"
    sp_col = f"short_pnl_{horizon_days}d"

    out_parts = []
    for ym in months:
        m_dates = [d for d in eval_dates if d.strftime("%Y-%m") == ym]
        first_d = m_dates[0]
        tr_start = all_dates[max(0, all_dates.index(first_d) - TRAIN_DAYS - 20)]
        tr = df[
            (df["trade_date"] >= tr_start)
            & (df[end_col].notna())
            & (df[end_col] < first_d)
            & df[y_col].notna()
        ]
        te = df[df["trade_date"].isin(m_dates) & df[y_col].notna()].copy()
        if len(tr) < 500 or te.empty:
            continue

        X_tr = tr[features].fillna(0.0).to_numpy(float)
        y_tr = tr[y_col].to_numpy(int)
        X_te = te[features].fillna(0.0).to_numpy(float)

        sc = StandardScaler()
        p_lr = LogisticRegression(C=0.05, max_iter=300).fit(sc.fit_transform(X_tr), y_tr).predict_proba(sc.transform(X_te))[:, 1]
        p_lgb = lgb.LGBMClassifier(
            n_estimators=120,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=60,
            reg_alpha=5.0,
            reg_lambda=10.0,
            random_state=42,
            verbose=-1,
            n_jobs=4,
        ).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

        p_up = 0.5 * p_lr + 0.5 * p_lgb
        te["p_up"] = p_up
        te["p_win"] = np.maximum(p_up, 1.0 - p_up)
        te["action"] = np.where(p_up >= 0.5, "BUY", "SELL")
        te["trade_pnl"] = np.where(p_up >= 0.5, te[lp_col], te[sp_col])
        te["is_win"] = te["trade_pnl"] > 0.0
        out_parts.append(te[[
            "trade_date", "symbol", "p_up", "p_win", "action", "trade_pnl", "is_win", "big5_hedge_ratio", y_col
        ]].rename(columns={y_col: "y_true"}))

    return pd.concat(out_parts, ignore_index=True) if out_parts else pd.DataFrame()


def summarize_subset(name: str, sub: pd.DataFrame) -> None:
    if sub.empty:
        print(f"  {name:<42s} | n=   0")
        return
    win_pct = float(sub["is_win"].mean() * 100.0)
    avg_pnl = float(sub["trade_pnl"].mean())
    wins = sub[sub["trade_pnl"] > 0]["trade_pnl"].sum()
    losses = abs(sub[sub["trade_pnl"] <= 0]["trade_pnl"].sum())
    pf = float(wins / losses) if losses > 0 else 99.0
    n_days = max(sub["trade_date"].nunique(), 1)
    buys = sub[sub["action"] == "BUY"]
    sells = sub[sub["action"] == "SELL"]
    b_wr = float(buys["is_win"].mean() * 100.0) if len(buys) else 0.0
    s_wr = float(sells["is_win"].mean() * 100.0) if len(sells) else 0.0
    print(
        f"  {name:<42s} | n={len(sub):5d} ({len(sub)/n_days:4.1f}/d) | "
        f"Win={win_pct:5.2f}% (B:{b_wr:4.1f}% S:{s_wr:4.1f}%) | "
        f"NetPnL={avg_pnl:+5.2f}% | PF={pf:4.2f}"
    )


def evaluate_tb_table(label: str, res: pd.DataFrame, other_res: pd.DataFrame | None = None) -> None:
    print(f"\n=== {label} ===")
    for w_name, sub in [
        ("2Y 2025-2026", res[res["trade_date"] >= pd.Timestamp("2025-01-01")].copy()),
        ("Last 90D", res[res["trade_date"].isin(sorted(res["trade_date"].unique())[-90:])].copy()),
    ]:
        print(f"--- {w_name} ---")
        summarize_subset("All Calls (100%)", sub)

        # Strict Top-3 Longs + Top-3 Shorts per day
        top_longs = sub[sub["action"] == "BUY"].sort_values(["trade_date", "p_up"], ascending=[True, False]).groupby("trade_date").head(3)
        top_shorts = sub[sub["action"] == "SELL"].sort_values(["trade_date", "p_up"], ascending=[True, True]).groupby("trade_date").head(3)
        top3 = pd.concat([top_longs, top_shorts], ignore_index=True)
        summarize_subset("Strict Top-3 Long + Top-3 Short / day", top3)

        summarize_subset("High-Prob Gate P(Win) >= 0.60", sub[sub["p_win"] >= 0.60])
        summarize_subset("Ultra-Prob Gate P(Win) >= 0.65", sub[sub["p_win"] >= 0.65])
        summarize_subset("Top-3/day + P(Win)>=0.60 + Non-Arb", top3[(top3["p_win"] >= 0.60) & (top3["big5_hedge_ratio"] < 0.50)])

        if other_res is not None:
            m = sub.merge(
                other_res[["trade_date", "symbol", "action", "p_win"]].rename(columns={"action": "act_5d", "p_win": "pwin_5d"}),
                on=["trade_date", "symbol"],
                how="inner",
            )
            conf = m[(m["action"] == m["act_5d"]) & (m["p_win"] >= 0.60) & (m["pwin_5d"] >= 0.55) & (m["big5_hedge_ratio"] < 0.50)]
            summarize_subset("Confluence (10D+5D Agree, P>=0.60, NonArb)", conf)


def main() -> None:
    db = PostgresManager()
    print("Loading unified BIST 30 Spot + VIOP + Closing-Auction Microstructure panel...")
    base_df = _load_clean_panel(db)
    df = load_microstructure_enrichment(db, base_df)
    print(f"Panel ready: {len(df):,} rows across {df['symbol'].nunique()} BIST 30 stocks.")

    # Compute Triple-Barrier labels: +3.0% TP / -3.0% SL (1:1 symmetric) for 5D and 10D
    df = compute_triple_barrier_labels(df, horizon_days=5, tp_pct=3.0, sl_pct=3.0)
    df = compute_triple_barrier_labels(df, horizon_days=10, tp_pct=4.0, sl_pct=2.5)

    res_5d_base = run_tb_walkforward(df, 5, CLEAN_FEATURES)
    res_5d_micro = run_tb_walkforward(df, 5, CLEAN_FEATURES + MICRO_FEATURES)

    res_10d_base = run_tb_walkforward(df, 10, CLEAN_FEATURES)
    res_10d_micro = run_tb_walkforward(df, 10, CLEAN_FEATURES + MICRO_FEATURES)

    evaluate_tb_table("5D TRIPLE-BARRIER (+3% TP / -3% SL) — 12 Spot+VIOP Base", res_5d_base)
    evaluate_tb_table("5D TRIPLE-BARRIER (+3% TP / -3% SL) — +5 Microstructure (W5/VWAP/CLV/CR5)", res_5d_micro)
    evaluate_tb_table("10D TRIPLE-BARRIER (+4% TP / -2.5% SL, 1.6:1 R/R) — 12 Spot+VIOP Base", res_10d_base, res_5d_base)
    evaluate_tb_table("10D TRIPLE-BARRIER (+4% TP / -2.5% SL, 1.6:1 R/R) — +5 Microstructure", res_10d_micro, res_5d_micro)


if __name__ == "__main__":
    main()
