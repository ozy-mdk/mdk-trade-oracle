#!/usr/bin/env python3
"""Unified Zero-Leakage Benchmark for Tracks 1, 2, 3, and 4 across all 30 BIST 30 stocks.

All four tracks produce per-stock actionable calls and are evaluated strictly walk-forward
(monthly refit on labels realized strictly BEFORE each month start, causal thresholds only,
zero peeking) over BOTH:
  - Recent 90-session track (ending 2026-12-11)
  - Full 2-year holdout (2025-01-01 -> 2026-12-11)

Tracks evaluated:
  Track 1: Clean 12 stationary Spot+VIOP features, POOLED across all 30 BIST 30 stocks (1D, 3D, 5D, 10D)
  Track 2: Decoupled Market (XU030) + Stock Excess Alpha (stock - XU030), combined into per-stock calls
  Track 3: High-Conviction Abstention (Top 30% & Top 15% causal conviction thresholds vs 100% all-days)
  Track 4: Pre-Market (F_XU030 evening + pre-open) & 11:30 Morning Confirmation for 1D (Open->Close & 11:30->Close)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mdk_trading_oracle.core.db import PostgresManager  # noqa: E402

DEADBAND_PCT = 0.25
HORIZONS = {"1d": 1, "3d": 3, "5d": 5, "10d": 10}
TRAIN_DAYS = 252

CLEAN_FEATURES = [
    "mlb_net_share_1d",
    "mlb_net_share_5d",
    "mlb_flow_div_3d_10d",
    "big5_unhedged_share_1d",
    "big5_unhedged_share_5d",
    "viop_xs_excess_basis",
    "viop_basis_chg_5d",
    "viop_dte_pressure",
    "mlb_macro_unhedged_z",
    "mlb_macro_hedge_ratio",
    "xu030_excess_basis",
    "stock_rel_ret_5d",
    "stock_vol_20d",
]

MACRO_FEATURES = [
    "mlb_macro_unhedged_z",
    "mlb_macro_hedge_ratio",
    "xu030_excess_basis",
    "xu030_ret_5d",
    "xu030_vs_sma20",
    "xu030_vol_20d",
    "tcmb_repo_rate",
]


def load_bist30_panel(db: PostgresManager) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load unified BIST 30 Spot + VIOP + Macro + Session Prices panel (2022-01 -> 2026-12-11)."""
    # Active 30 BIST 30 underlyings (canonical symbols present in VIOP SSFs)
    panel = db.query_df("""
        WITH active_syms AS (
            SELECT DISTINCT underlying_symbol AS sym
            FROM silver_viop_daily_summary
            WHERE NOT is_index_future
        ),
        spot AS (
            SELECT
                s.trade_date,
                s.canonical_symbol AS symbol,
                MAX(s.adj_open_price) AS adj_open,
                MAX(s.adj_close_price) AS adj_close,
                MAX(s.open_price) AS raw_open,
                MAX(s.close_price) AS raw_close,
                SUM(s.total_turnover_tl) AS turnover_tl,
                SUM(s.bofa_net_flow_tl) AS mlb_net_tl,
                SUM(s.top_5_domestic_net_flow_tl) AS big5_spot_net_tl
            FROM silver_daily_stock_summary s
            JOIN active_syms a ON s.canonical_symbol = a.sym
            WHERE s.trade_date >= '2022-01-01'
            GROUP BY 1, 2
        ),
        sess AS (
            SELECT
                sp.trade_date,
                COALESCE(adj.canonical_symbol, sp.symbol) AS symbol,
                MAX(sp.open_price) AS sess_open,
                MAX(sp.price_1130) AS price_1130,
                MAX(sp.vwap_1130_1135) AS vwap_1130_1135,
                MAX(sp.close_price) AS sess_close
            FROM silver_daily_session_prices sp
            LEFT JOIN silver_corporate_action_adjustment_periods adj
                ON sp.symbol = adj.source_symbol
               AND sp.trade_date >= adj.effective_from
               AND sp.trade_date <= adj.effective_to
            GROUP BY 1, 2
        )
        SELECT
            sp.trade_date,
            sp.symbol,
            sp.adj_open,
            sp.adj_close,
            sp.raw_open,
            sp.raw_close,
            sp.turnover_tl,
            sp.mlb_net_tl,
            sp.big5_spot_net_tl,
            v.excess_basis_pct,
            v.days_to_expiry,
            v.roll_ratio,
            v.big5_unhedged_directional_flow_tl,
            v.viop_to_spot_turnover_ratio,
            se.sess_open,
            se.price_1130,
            se.vwap_1130_1135,
            se.sess_close
        FROM spot sp
        LEFT JOIN silver_viop_daily_summary v
            ON sp.trade_date = v.trade_date AND sp.symbol = v.underlying_symbol AND NOT v.is_index_future
        LEFT JOIN sess se
            ON sp.trade_date = se.trade_date AND sp.symbol = se.symbol
        ORDER BY sp.symbol, sp.trade_date
    """)

    macro = db.query_df("""
        SELECT
            b.trade_date,
            b.open_price AS xu030_open,
            b.close_price AS xu030_close,
            b.daily_return_pct AS xu030_ret_1d,
            b.rolling_5d_return_pct AS xu030_ret_5d,
            b.rolling_20d_volatility AS xu030_vol_20d,
            b.index_trend_vs_20d_sma AS xu030_vs_sma20,
            r.interest_rate AS tcmb_repo_rate,
            m.xu030_excess_basis_pct,
            m.xu030_eve_return_pct,
            m.xu030_preopen_return_pct,
            m.mlb_macro_unhedged_flow_tl,
            m.mlb_macro_hedge_ratio,
            m.mlb_xu030_eve_net_tl
        FROM silver_daily_benchmark_index b
        LEFT JOIN silver_daily_macro_rates r ON b.trade_date = r.trade_date
        LEFT JOIN silver_viop_xu030_macro_daily m ON b.trade_date = m.trade_date
        WHERE b.trade_date >= '2022-01-01'
        ORDER BY b.trade_date
    """)
    return panel, macro


def engineer_clean_panel(panel: pd.DataFrame, macro: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal stationary Spot + VIOP + Macro features and forward targets."""
    m = macro.sort_values("trade_date").reset_index(drop=True).copy()
    m["trade_date"] = pd.to_datetime(m["trade_date"])

    # Causal 20d Z-score of MLB macro unhedged flow
    uf = m["mlb_macro_unhedged_flow_tl"].astype(float)
    m["mlb_macro_unhedged_z"] = ((uf - uf.rolling(20, min_periods=5).mean()) / uf.rolling(20, min_periods=5).std().replace(0, np.nan)).clip(-4, 4).fillna(0.0)
    m["mlb_macro_hedge_ratio"] = m["mlb_macro_hedge_ratio"].astype(float).clip(0, 1).fillna(0.0)
    m["xu030_excess_basis"] = m["xu030_excess_basis_pct"].astype(float).clip(-40, 40).fillna(0.0)
    for c in ["xu030_ret_5d", "xu030_vs_sma20", "xu030_vol_20d", "tcmb_repo_rate"]:
        m[c] = m[c].astype(float).ffill().fillna(0.0)

    # Forward XU030 returns (targets)
    for h_name, n in HORIZONS.items():
        m[f"xu030_fwd_{h_name}"] = (m["xu030_close"].shift(-n) / m["xu030_close"] - 1.0) * 100.0
        m[f"xu030_end_{h_name}"] = m["trade_date"].shift(-n)

    # Pre-open drift of T+1 is visible at 09:50 on T+1 (before Spot opens at 09:55 on T+1)
    m["next_preopen_ret_pct"] = m["xu030_preopen_return_pct"].shift(-1)

    p = panel.copy()
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    p = p.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    # Cross-sectional daily median of excess basis (strictly same-day <= 18:15 TRT)
    p["excess_basis_clean"] = p["excess_basis_pct"].astype(float).clip(-40, 40)
    xs_med = p.groupby("trade_date")["excess_basis_clean"].transform("median")
    p["viop_xs_excess_basis"] = (p["excess_basis_clean"] - xs_med).fillna(0.0)

    parts = []
    for sym, g in p.groupby("symbol", sort=False):
        g = g.sort_values("trade_date").copy()
        px = g["adj_close"].astype(float)
        to = g["turnover_tl"].astype(float).replace(0, np.nan)
        mlb = g["mlb_net_tl"].astype(float).fillna(0.0)
        b5_unh = g["big5_unhedged_directional_flow_tl"].astype(float).fillna(g["big5_spot_net_tl"].astype(float).fillna(0.0))

        g["mlb_net_share_1d"] = (mlb / to * 100.0).clip(-30, 30).fillna(0.0)
        g["mlb_net_share_3d"] = (mlb.rolling(3, min_periods=1).sum() / to.rolling(3, min_periods=1).sum() * 100.0).clip(-30, 30).fillna(0.0)
        g["mlb_net_share_5d"] = (mlb.rolling(5, min_periods=2).sum() / to.rolling(5, min_periods=2).sum() * 100.0).clip(-30, 30).fillna(0.0)
        g["mlb_net_share_10d"] = (mlb.rolling(10, min_periods=3).sum() / to.rolling(10, min_periods=3).sum() * 100.0).clip(-30, 30).fillna(0.0)
        g["mlb_flow_div_3d_10d"] = (g["mlb_net_share_3d"] - g["mlb_net_share_10d"]).clip(-30, 30).fillna(0.0)

        g["big5_unhedged_share_1d"] = (b5_unh / to * 100.0).clip(-30, 30).fillna(0.0)
        g["big5_unhedged_share_5d"] = (b5_unh.rolling(5, min_periods=2).sum() / to.rolling(5, min_periods=2).sum() * 100.0).clip(-30, 30).fillna(0.0)

        g["viop_basis_chg_5d"] = g["excess_basis_clean"].diff(5).clip(-30, 30).fillna(0.0)
        dte = g["days_to_expiry"].astype(float)
        g["viop_dte_pressure"] = np.where((dte.notna()) & (dte <= 5.0), 1.0 / np.maximum(dte.fillna(10.0), 1.0), 0.0)

        ret1 = px.pct_change() * 100.0
        g["stock_ret_5d"] = (px / px.shift(5) - 1.0) * 100.0
        g["stock_vol_20d"] = (ret1.rolling(20, min_periods=10).std() * np.sqrt(252)).clip(0, 150).fillna(30.0)

        # Causal 252-day Z-score of MLB 1D share (for Track 4B 11:30 signal)
        g["z_mlb_1d"] = (
            (g["mlb_net_share_1d"] - g["mlb_net_share_1d"].rolling(252, min_periods=60).mean())
            / g["mlb_net_share_1d"].rolling(252, min_periods=60).std().replace(0, np.nan)
        ).clip(-4, 4)

        # Forward returns (Close->Close, plus Next-Day Open->Close and 11:30->Close for Track 4)
        for h_name, n in HORIZONS.items():
            g[f"fwd_{h_name}"] = (px.shift(-n) / px - 1.0) * 100.0
            g[f"end_{h_name}"] = g["trade_date"].shift(-n)

        # Next-session Open->Close & 11:30->Close (using unadjusted same-day prices so zero split distortion!)
        next_open = g["sess_open"].shift(-1).fillna(g["raw_open"].shift(-1))
        next_1130 = g["price_1130"].shift(-1)
        next_1130_vwap = g["vwap_1130_1135"].shift(-1).fillna(next_1130)
        next_close = g["sess_close"].shift(-1).fillna(g["raw_close"].shift(-1))
        g["next_open_to_close_pct"] = (next_close / next_open - 1.0) * 100.0
        g["next_open_to_1130_pct"] = (next_1130 / next_open - 1.0) * 100.0
        g["next_1130_to_close_pct"] = (next_close / next_1130_vwap - 1.0) * 100.0

        # Causal Z-score of open->11:30 (computed on prior 252 days' open->11:30!)
        o2m_today = (g["price_1130"] / g["sess_open"] - 1.0) * 100.0
        mu_m = o2m_today.rolling(252, min_periods=60).mean()
        sd_m = o2m_today.rolling(252, min_periods=60).std().replace(0, np.nan)
        g["z_next_open_to_1130"] = ((g["next_open_to_1130_pct"] - mu_m) / sd_m).clip(-4, 4)

        parts.append(g)

    df = pd.concat(parts, ignore_index=True)
    m_cols = [
        "trade_date", "xu030_ret_5d", "xu030_vs_sma20", "xu030_vol_20d", "tcmb_repo_rate",
        "xu030_excess_basis", "mlb_macro_unhedged_z", "mlb_macro_hedge_ratio",
        "xu030_eve_return_pct", "next_preopen_ret_pct", "mlb_xu030_eve_net_tl",
        "xu030_fwd_1d", "xu030_fwd_3d", "xu030_fwd_5d", "xu030_fwd_10d",
    ]
    df = df.merge(m[m_cols], on="trade_date", how="left")
    df["stock_rel_ret_5d"] = (df["stock_ret_5d"] - df["xu030_ret_5d"]).clip(-40, 40).fillna(0.0)
    for h_name in HORIZONS:
        df[f"excess_fwd_{h_name}"] = df[f"fwd_{h_name}"] - df[f"xu030_fwd_{h_name}"]
    return df, m


def _metrics(pred: np.ndarray, actual: np.ndarray, deadband: float = DEADBAND_PCT) -> dict[str, Any]:
    mask = np.isfinite(pred) & np.isfinite(actual)
    pred, actual = pred[mask], actual[mask]
    if len(pred) == 0:
        return {"n": 0, "hit": 0.0, "up": 0.0, "dn": 0.0, "edge": 0.0, "dir_ret": 0.0, "sign_acc": 0.0}
    hits = ((pred >= 0) & (actual >= -deadband)) | ((pred < 0) & (actual <= deadband))
    sign_ok = ((pred >= 0) & (actual > 0)) | ((pred < 0) & (actual < 0))
    up = actual >= -deadband
    dn = actual <= deadband
    hit_pct = float(hits.mean() * 100.0)
    up_pct = float(up.mean() * 100.0)
    dn_pct = float(dn.mean() * 100.0)
    dir_ret = float((np.where(pred >= 0, actual, -actual)).mean())
    return {
        "n": len(pred),
        "hit": hit_pct,
        "up": up_pct,
        "dn": dn_pct,
        "edge": hit_pct - max(up_pct, dn_pct),
        "dir_ret": dir_ret,
        "sign_acc": float(sign_ok.mean() * 100.0),
    }


def run_pooled_walkforward(
    df: pd.DataFrame,
    macro: pd.DataFrame,
    horizon: str,
    model_type: str = "ridge",
    start_eval: str = "2024-06-01",
) -> pd.DataFrame:
    """Monthly walk-forward for Track 1 (pooled raw) & Track 2 (decoupled XU030 + pooled excess)."""
    all_dates = sorted(df["trade_date"].unique())
    eval_dates = [d for d in all_dates if d >= pd.Timestamp(start_eval)]
    months = sorted({d.strftime("%Y-%m") for d in eval_dates})

    y_raw_col = f"fwd_{horizon}"
    y_exc_col = f"excess_fwd_{horizon}"
    y_mac_col = f"xu030_fwd_{horizon}"
    end_col = f"end_{horizon}"
    mac_end_col = f"xu030_end_{horizon}"

    out_rows = []
    for ym in months:
        m_dates = [d for d in eval_dates if d.strftime("%Y-%m") == ym]
        first_d = m_dates[0]
        # Strictly zero-leakage training window: outcomes realized strictly BEFORE first_d
        train_cut_start = all_dates[max(0, all_dates.index(first_d) - TRAIN_DAYS - 20)]
        tr = df[
            (df["trade_date"] >= train_cut_start)
            & (df[end_col].notna())
            & (df[end_col] < first_d)
            & df[y_raw_col].notna()
            & df[y_exc_col].notna()
        ]
        te = df[df["trade_date"].isin(m_dates) & df[y_raw_col].notna()].copy()
        if len(tr) < 500 or te.empty:
            continue

        X_tr = tr[CLEAN_FEATURES].fillna(0.0).to_numpy(float)
        X_te = te[CLEAN_FEATURES].fillna(0.0).to_numpy(float)

        # Demeaned raw target (Track 1) and excess target (Track 2A)
        y_tr_raw = tr[y_raw_col].to_numpy(float)
        y_tr_raw = y_tr_raw - y_tr_raw.mean()
        y_tr_exc = tr[y_exc_col].to_numpy(float)
        y_tr_exc = y_tr_exc - y_tr_exc.mean()

        if model_type == "ridge":
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_te_s = sc.transform(X_te)
            m_raw = Ridge(alpha=500.0).fit(X_tr_s, y_tr_raw)
            m_exc = Ridge(alpha=500.0).fit(X_tr_s, y_tr_exc)
            pred_raw = m_raw.predict(X_te_s)
            pred_exc = m_exc.predict(X_te_s)
        else:
            params = dict(
                n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8, min_child_samples=60,
                reg_alpha=5.0, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=4,
            )
            m_raw = lgb.LGBMRegressor(**params).fit(X_tr, y_tr_raw)
            m_exc = lgb.LGBMRegressor(**params).fit(X_tr, y_tr_exc)
            pred_raw = m_raw.predict(X_te)
            pred_exc = m_exc.predict(X_te)

        # Track 2B: Macro XU030 model (trained strictly on XU030 outcomes realized before first_d)
        m_tr = macro[
            (macro["trade_date"] >= train_cut_start)
            & (macro[mac_end_col].notna())
            & (macro[mac_end_col] < first_d)
            & macro[y_mac_col].notna()
        ]
        m_te = macro[macro["trade_date"].isin(m_dates)].copy()
        if len(m_tr) >= 60 and not m_te.empty:
            sc_m = StandardScaler()
            Xm_tr = sc_m.fit_transform(m_tr[MACRO_FEATURES].fillna(0.0).to_numpy(float))
            ym_tr = m_tr[y_mac_col].to_numpy(float)
            ym_tr = ym_tr - ym_tr.mean()
            mod_mac = Ridge(alpha=100.0).fit(Xm_tr, ym_tr)
            m_te["pred_xu030"] = mod_mac.predict(sc_m.transform(m_te[MACRO_FEATURES].fillna(0.0).to_numpy(float)))
            mac_map = dict(zip(m_te["trade_date"], m_te["pred_xu030"]))
        else:
            mac_map = {}

        te["pred_t1"] = pred_raw
        te["pred_exc"] = pred_exc
        te["pred_mac"] = te["trade_date"].map(mac_map).fillna(0.0)
        te["pred_t2"] = te["pred_mac"] + te["pred_exc"]
        out_rows.append(te[[
            "trade_date", "symbol", y_raw_col, y_exc_col, f"xu030_fwd_{horizon}",
            "pred_t1", "pred_exc", "pred_mac", "pred_t2",
            "xu030_eve_return_pct", "next_preopen_ret_pct",
            "next_open_to_close_pct", "next_1130_to_close_pct",
            "z_mlb_1d", "z_next_open_to_1130", "mlb_macro_unhedged_z",
        ]].rename(columns={y_raw_col: "actual", y_exc_col: "actual_exc", f"xu030_fwd_{horizon}": "actual_mac"}))

    return pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()


def eval_with_abstention(res: pd.DataFrame, pred_col: str, actual_col: str, window_label: str) -> None:
    """Evaluate 100%, Top 30%, and Top 15% conviction using strictly causal trailing quantile thresholds."""
    df = res.sort_values(["trade_date", "symbol"]).copy()
    # Daily cross-sectional + trailing 60-day causal conviction threshold
    daily_abs = df.groupby("trade_date")[pred_col].apply(lambda s: s.abs().quantile(0.70)).shift(1).rolling(20, min_periods=5).mean()
    daily_abs85 = df.groupby("trade_date")[pred_col].apply(lambda s: s.abs().quantile(0.85)).shift(1).rolling(20, min_periods=5).mean()
    df["thr30"] = df["trade_date"].map(daily_abs)
    df["thr15"] = df["trade_date"].map(daily_abs85)

    # Restrict to requested window
    if window_label == "90D":
        dates = sorted(df["trade_date"].unique())[-90:]
        sub = df[df["trade_date"].isin(dates)]
    else:
        sub = df[df["trade_date"] >= pd.Timestamp("2025-01-01")]

    m100 = _metrics(sub[pred_col].to_numpy(float), sub[actual_col].to_numpy(float))
    s30 = sub[sub[pred_col].abs() >= sub["thr30"]]
    m30 = _metrics(s30[pred_col].to_numpy(float), s30[actual_col].to_numpy(float))
    s15 = sub[sub[pred_col].abs() >= sub["thr15"]]
    m15 = _metrics(s15[pred_col].to_numpy(float), s15[actual_col].to_numpy(float))

    print(
        f"  [{window_label:6s}] All(100%): hit={m100['hit']:5.2f}% (edge {m100['edge']:+5.2f}, ret={m100['dir_ret']:+5.2f}%) | "
        f"Top30% (n={m30['n']:4d}): hit={m30['hit']:5.2f}% (edge {m30['edge']:+5.2f}, ret={m30['dir_ret']:+5.2f}%) | "
        f"Top15% (n={m15['n']:4d}): hit={m15['hit']:5.2f}% (edge {m15['edge']:+5.2f}, ret={m15['dir_ret']:+5.2f}%)"
    )


def eval_track4(res_1d: pd.DataFrame) -> None:
    """Evaluate Track 4: Pre-Market Evening/Pre-Open Overlay & 11:30 Morning Confirmation across BIST 30."""
    print("\n" + "=" * 105)
    print("TRACK 4: PRE-MARKET (F_XU030 EVENING + PRE-OPEN) & 11:30 MORNING CONFIRMATION (ALL 30 BIST 30 STOCKS)")
    print("=" * 105)

    for w_label, sub in [
        ("2Y 25-26", res_1d[res_1d["trade_date"] >= pd.Timestamp("2025-01-01")].copy()),
        ("Last 90D", res_1d[res_1d["trade_date"].isin(sorted(res_1d["trade_date"].unique())[-90:])].copy()),
    ]:
        print(f"\n--- {w_label} ---")
        # 4A: Pre-Market 1D Fade-the-Evening-Gap vs Follow-the-Gap on Track 1 pooled EOD signal
        # Target = Next-Day Open -> Close (actual tradeable return if trader enters at 09:55 open!)
        sub_oc = sub.dropna(subset=["next_open_to_close_pct", "xu030_eve_return_pct"])
        m_all = _metrics(sub_oc["pred_t1"].to_numpy(float), sub_oc["next_open_to_close_pct"].to_numpy(float))
        opp = sub_oc[
            (sub_oc["xu030_eve_return_pct"].abs() >= 0.35)
            & (((sub_oc["pred_t1"] > 0) & (sub_oc["xu030_eve_return_pct"] < 0)) | ((sub_oc["pred_t1"] < 0) & (sub_oc["xu030_eve_return_pct"] > 0)))
        ]
        m_opp = _metrics(opp["pred_t1"].to_numpy(float), opp["next_open_to_close_pct"].to_numpy(float))
        print(
            f"  4A Pre-Market Open->Close | All EOD calls (n={m_all['n']:5d}): sign={m_all['sign_acc']:5.2f}%, hit={m_all['hit']:5.2f}%, ret={m_all['dir_ret']:+5.2f}% | "
            f"Opposing EveGap>=0.35% (n={m_opp['n']:4d}): sign={m_opp['sign_acc']:5.2f}%, hit={m_opp['hit']:5.2f}%, ret={m_opp['dir_ret']:+5.2f}%"
        )

        # 4B: 11:30 Morning Confirmation (11:30 VWAP -> Closing Auction)
        s11 = sub.dropna(subset=["z_mlb_1d", "z_next_open_to_1130", "next_1130_to_close_pct"]).copy()
        s11["score_base"] = s11["z_mlb_1d"] + s11["z_next_open_to_1130"]
        s11["score_viop"] = s11["z_mlb_1d"] + s11["z_next_open_to_1130"] + 0.35 * s11["mlb_macro_unhedged_z"].fillna(0.0)

        for name, col in [("4B-Base (MLB + 11:30)", "score_base"), ("4B-VIOP (+MLB Macro Unh)", "score_viop")]:
            for q_label, thr in [("Top 30% (|s|>=1.5)", 1.5), ("Top 15% (|s|>=2.2)", 2.2), ("Top 5%  (|s|>=3.0)", 3.0)]:
                sel = s11[s11[col].abs() >= thr]
                m = _metrics(sel[col].to_numpy(float), sel["next_1130_to_close_pct"].to_numpy(float))
                print(
                    f"  {name:<25s} | {q_label} (n={m['n']:4d}, {m['n']/max(len(s11),1)*100:4.1f}% cov): "
                    f"sign={m['sign_acc']:5.2f}%, hit={m['hit']:5.2f}% (edge {m['edge']:+5.2f}), mean ret={m['dir_ret']:+5.2f}%"
                )


def main() -> None:
    db = PostgresManager()
    print("Loading unified BIST 30 Spot + VIOP + Macro + Session Prices panel...")
    panel, macro = load_bist30_panel(db)
    df, m_df = engineer_clean_panel(panel, macro)
    print(f"Panel ready: {len(df):,} stock-days across {df['symbol'].nunique()} BIST 30 stocks ({df['trade_date'].min().date()} -> {df['trade_date'].max().date()})")

    res_1d_lgb = None
    for model_type in ["ridge", "lgb"]:
        print("\n" + "=" * 105)
        print(f"TRACKS 1, 2 & 3 — POOLED BIST 30 ({model_type.upper()}) | 12 CLEAN SPOT+VIOP FEATURES | ZERO LEAKAGE")
        print("=" * 105)
        for h in ["1d", "3d", "5d", "10d"]:
            res = run_pooled_walkforward(df, m_df, h, model_type=model_type)
            if h == "1d" and model_type == "ridge":
                res_1d_lgb = res
            print(f"\n>>> HORIZON {h.upper()} ({model_type.upper()}) <<<")
            print(" Track 1 (Pooled Raw Return -> Per-Stock Call):")
            eval_with_abstention(res, "pred_t1", "actual", "2Y")
            eval_with_abstention(res, "pred_t1", "actual", "90D")
            print(" Track 2A (Pure Stock Alpha vs XU030 -> Relative Outperformance):")
            eval_with_abstention(res, "pred_exc", "actual_exc", "2Y")
            eval_with_abstention(res, "pred_exc", "actual_exc", "90D")
            print(" Track 2 (Combined Market XU030 + Stock Alpha -> Per-Stock Call):")
            eval_with_abstention(res, "pred_t2", "actual", "2Y")
            eval_with_abstention(res, "pred_t2", "actual", "90D")

    if res_1d_lgb is not None:
        eval_track4(res_1d_lgb)


if __name__ == "__main__":
    main()
