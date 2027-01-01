#!/usr/bin/env python3
"""Zero-Leakage Cross-Asset Global & Regional Macro Ablation (TUR ETF, USD/TRY, Brent, Gold, VIX, EEM, DXY, US10Y).

Strict point-in-time timezone discipline:
- BIST closes at 18:10 TRT; US markets close at 23:00-00:00 TRT (5-6h AFTER BIST close).
- For EOD (18:15 TRT) Pooled Swing models (5D, 10D): ALL global/US close series are strictly lagged
  by 1 trading day (T-1 US close) so ZERO future US-session information can leak into day T!
- For Pre-Market (09:50 TRT on T+1) & 11:30 Tactical Engine: day T's US close (23:00 TRT) IS 100%
  known before BIST opens at 09:55 TRT on T+1.

Evaluates over BOTH:
  - Full 2-year holdout (2025-01-01 -> 2026-12-11)
  - Trailing 90 sessions (ending 2026-12-11)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mdk_trading_oracle.core.config import get_settings  # noqa: E402
from mdk_trading_oracle.core.db import PostgresManager  # noqa: E402
from mdk_trading_oracle.data.gold.viop_decision_engine import (  # noqa: E402
    CLEAN_FEATURES,
    DEADBAND_PCT,
    TRAIN_DAYS,
    _load_clean_panel,
)

TICKERS = {
    "tur": "TUR",
    "usdtry": "TRY=X",
    "brent": "BZ=F",
    "gold": "GC=F",
    "vix": "^VIX",
    "eem": "EEM",
    "us10y": "^TNX",
    "dxy": "DX-Y.NYB",
}

OIL_POS_SYMS = {"TUPRS", "PETKM"}
OIL_NEG_SYMS = {"THYAO", "PGSUS"}
GOLD_POS_SYMS = {"TRALT", "TRMET"}
BANK_SYMS = {"AKBNK", "GARAN", "ISCTR", "YKBNK", "VAKBN"}

GLOBAL_MACRO_COLS = [
    "g_tur_ret_5d_lag1",
    "g_eem_ret_5d_lag1",
    "g_usdtry_ret_5d_lag1",
    "g_vix_chg_5d_lag1",
]

SECTOR_MACRO_COLS = [
    "g_sector_brent_5d_lag1",
    "g_sector_gold_5d_lag1",
    "g_sector_bank_em_5d_lag1",
]


def fetch_or_load_global_macro() -> pd.DataFrame:
    """Download (or load cached) 2021-10 -> 2026-12 daily closes for global/regional macro assets."""
    cache_path = get_settings().raw_data_dir / "benchmarks" / "global_macro_yfinance.parquet"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if pd.to_datetime(cached["trade_date"]).max() >= pd.Timestamp("2026-12-11"):
            return cached

    print("Downloading global/regional macro series from Yahoo Finance (2021-10 -> 2026-12)...")
    raw = yf.download(
        list(TICKERS.values()),
        start="2021-10-01",
        end="2026-12-20",
        auto_adjust=True,
        progress=False,
    )
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    out = pd.DataFrame({"trade_date": pd.to_datetime(closes.index).tz_localize(None)})
    for alias, yf_sym in TICKERS.items():
        if yf_sym in closes.columns:
            out[alias] = closes[yf_sym].astype(float).to_numpy()
        else:
            out[alias] = np.nan

    out = out.sort_values("trade_date").reset_index(drop=True)
    for alias in TICKERS:
        out[alias] = out[alias].ffill()
    out.to_parquet(cache_path, index=False)
    print(f"Cached {len(out)} global macro sessions -> {cache_path}")
    return out


def attach_global_macro(df: pd.DataFrame, g_raw: pd.DataFrame) -> pd.DataFrame:
    """Align global macro series onto BIST trade_dates with STRICT T-1 lag for EOD and T for Pre-Market."""
    g = g_raw.sort_values("trade_date").copy()
    g["trade_date"] = pd.to_datetime(g["trade_date"])

    # Compute 1D & 5D returns/changes on global calendar
    for col in ("tur", "eem", "usdtry", "brent", "gold", "dxy"):
        g[f"{col}_ret_1d"] = (g[col] / g[col].shift(1) - 1.0) * 100.0
        g[f"{col}_ret_5d"] = (g[col] / g[col].shift(5) - 1.0) * 100.0
    g["vix_chg_1d"] = g["vix"].diff(1)
    g["vix_chg_5d"] = g["vix"].diff(5)

    # Align to BIST trading calendar via backward merge_asof
    bist_dates = pd.DataFrame({"trade_date": sorted(df["trade_date"].unique())})
    aligned = pd.merge_asof(bist_dates, g, on="trade_date", direction="backward")

    # STRICT EOD LAG (T-1 US close only — 100% known at 18:15 TRT on day T!)
    for col in ("tur_ret_5d", "eem_ret_5d", "usdtry_ret_5d", "brent_ret_5d", "gold_ret_5d", "vix_chg_5d"):
        aligned[f"g_{col}_lag1"] = aligned[col].shift(1).clip(-30.0, 30.0).fillna(0.0)

    # Pre-Market T US close (23:00 TRT on day T — 100% known at 09:50 TRT on day T+1!)
    aligned["pm_tur_ret_1d"] = aligned["tur_ret_1d"].clip(-15.0, 15.0)
    aligned["pm_eem_ret_1d"] = aligned["eem_ret_1d"].clip(-15.0, 15.0)
    aligned["pm_vix_chg_1d"] = aligned["vix_chg_1d"].clip(-15.0, 15.0)
    aligned["pm_tur_z"] = (
        (aligned["pm_tur_ret_1d"] - aligned["pm_tur_ret_1d"].rolling(252, min_periods=60).mean())
        / aligned["pm_tur_ret_1d"].rolling(252, min_periods=60).std().replace(0, np.nan)
    ).clip(-4.0, 4.0)

    keep_cols = [
        "trade_date",
        "g_tur_ret_5d_lag1", "g_eem_ret_5d_lag1", "g_usdtry_ret_5d_lag1",
        "g_brent_ret_5d_lag1", "g_gold_ret_5d_lag1", "g_vix_chg_5d_lag1",
        "pm_tur_ret_1d", "pm_eem_ret_1d", "pm_vix_chg_1d", "pm_tur_z",
    ]
    out = df.merge(aligned[keep_cols], on="trade_date", how="left")

    # Sector-specific economic transmission interactions (strictly T-1 lagged!)
    sym = out["symbol"].astype(str)
    out["g_sector_brent_5d_lag1"] = np.where(
        sym.isin(OIL_POS_SYMS), out["g_brent_ret_5d_lag1"],
        np.where(sym.isin(OIL_NEG_SYMS), -out["g_brent_ret_5d_lag1"], 0.0),
    )
    out["g_sector_gold_5d_lag1"] = np.where(sym.isin(GOLD_POS_SYMS), out["g_gold_ret_5d_lag1"], 0.0)
    out["g_sector_bank_em_5d_lag1"] = np.where(
        sym.isin(BANK_SYMS),
        (out["g_eem_ret_5d_lag1"] - out["g_usdtry_ret_5d_lag1"]).clip(-30.0, 30.0),
        0.0,
    )
    return out


def _metrics(pred: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(pred) & np.isfinite(actual)
    pred, actual = pred[mask], actual[mask]
    if len(pred) == 0:
        return {"n": 0, "hit": 0.0, "edge": 0.0, "ret": 0.0, "sign": 0.0}
    hits = ((pred >= 0) & (actual >= -DEADBAND_PCT)) | ((pred < 0) & (actual <= DEADBAND_PCT))
    sign_ok = ((pred >= 0) & (actual > 0)) | ((pred < 0) & (actual < 0))
    up = float((actual >= -DEADBAND_PCT).mean() * 100.0)
    dn = float((actual <= DEADBAND_PCT).mean() * 100.0)
    hr = float(hits.mean() * 100.0)
    ret = float(np.where(pred >= 0, actual, -actual).mean())
    return {"n": len(pred), "hit": hr, "edge": hr - max(up, dn), "ret": ret, "sign": float(sign_ok.mean() * 100.0)}


def eval_pooled_variant(df: pd.DataFrame, horizon: str, features: list[str]) -> pd.DataFrame:
    """Monthly walk-forward pooled Ridge across all 30 BIST 30 stocks."""
    all_dates = sorted(df["trade_date"].unique())
    eval_dates = [d for d in all_dates if d >= pd.Timestamp("2024-06-01")]
    months = sorted({d.strftime("%Y-%m") for d in eval_dates})
    y_col = f"fwd_{horizon}"
    end_col = f"end_{horizon}"

    parts = []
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
        y_tr = tr[y_col].to_numpy(float)
        y_tr = y_tr - y_tr.mean()
        sc = StandardScaler()
        mod = Ridge(alpha=500.0).fit(sc.fit_transform(X_tr), y_tr)
        te["pred"] = mod.predict(sc.transform(te[features].fillna(0.0).to_numpy(float)))
        parts.append(te[["trade_date", "symbol", "pred", y_col]].rename(columns={y_col: "actual"}))

    res = pd.concat(parts, ignore_index=True).sort_values(["trade_date", "symbol"])
    thr30 = res.groupby("trade_date")["pred"].apply(lambda s: s.abs().quantile(0.70)).shift(1).rolling(20, min_periods=5).mean()
    thr15 = res.groupby("trade_date")["pred"].apply(lambda s: s.abs().quantile(0.85)).shift(1).rolling(20, min_periods=5).mean()
    res["thr30"] = res["trade_date"].map(thr30)
    res["thr15"] = res["trade_date"].map(thr15)
    return res


def print_variant_row(label: str, res: pd.DataFrame, window: str) -> None:
    if window == "90D":
        sub = res[res["trade_date"].isin(sorted(res["trade_date"].unique())[-90:])]
    else:
        sub = res[res["trade_date"] >= pd.Timestamp("2025-01-01")]
    m100 = _metrics(sub["pred"].to_numpy(float), sub["actual"].to_numpy(float))
    s30 = sub[sub["pred"].abs() >= sub["thr30"]]
    m30 = _metrics(s30["pred"].to_numpy(float), s30["actual"].to_numpy(float))
    s15 = sub[sub["pred"].abs() >= sub["thr15"]]
    m15 = _metrics(s15["pred"].to_numpy(float), s15["actual"].to_numpy(float))
    print(
        f"  {label:<24s} [{window:3s}] All: {m100['hit']:5.2f}% ({m100['edge']:+5.2f}) | "
        f"Top30%: {m30['hit']:5.2f}% ({m30['edge']:+5.2f}, ret {m30['ret']:+5.2f}%) | "
        f"Top15%: {m15['hit']:5.2f}% ({m15['edge']:+5.2f}, ret {m15['ret']:+5.2f}%)"
    )


def main() -> None:
    db = PostgresManager()
    g_raw = fetch_or_load_global_macro()
    df_base = _load_clean_panel(db)
    df = attach_global_macro(df_base, g_raw)

    print("\n" + "=" * 108)
    print("TEST 1: EOD POOLED SWING (5D & 10D) — STRICT T-1 LAGGED GLOBAL/REGIONAL MACRO (ZERO LEAKAGE)")
    print("=" * 108)
    variants = [
        ("Base (12 Spot+VIOP)", CLEAN_FEATURES),
        ("+ Global Macro (4)", CLEAN_FEATURES + GLOBAL_MACRO_COLS),
        ("+ Sector Macro (3)", CLEAN_FEATURES + SECTOR_MACRO_COLS),
        ("+ Global + Sector (7)", CLEAN_FEATURES + GLOBAL_MACRO_COLS + SECTOR_MACRO_COLS),
    ]
    for h in ("5d", "10d"):
        print(f"\n>>> HORIZON {h.upper()} <<<")
        for label, cols in variants:
            res = eval_pooled_variant(df, h, cols)
            print_variant_row(label, res, "2Y")
            print_variant_row(label, res, "90D")

    print("\n" + "=" * 108)
    print("TEST 2: 11:30 TACTICAL ENGINE (11:30 -> CLOSE) — ADDING PRE-MARKET TUR ETF (US CLOSE 23:00 TRT)")
    print("=" * 108)
    s11 = df.dropna(subset=["z_mlb_1d", "z_next_open_to_1130", "next_1130_to_close_pct", "pm_tur_z"]).copy()
    s11["s_viop"] = s11["z_mlb_1d"] + s11["z_next_open_to_1130"] + 0.35 * s11["mlb_macro_unhedged_z"].fillna(0.0)
    s11["s_viop_tur_pos"] = s11["s_viop"] + 0.30 * s11["pm_tur_z"]
    s11["s_viop_tur_fade"] = s11["s_viop"] - 0.30 * s11["pm_tur_z"]

    for w_label, sub in [
        ("2Y 25-26", s11[s11["trade_date"] >= pd.Timestamp("2025-01-01")]),
        ("Last 90D", s11[s11["trade_date"].isin(sorted(s11["trade_date"].unique())[-90:])]),
    ]:
        print(f"\n--- {w_label} ---")
        for name, col in [
            ("4B-VIOP (Current)", "s_viop"),
            ("4B-VIOP + TUR Follow", "s_viop_tur_pos"),
            ("4B-VIOP + TUR Fade", "s_viop_tur_fade"),
        ]:
            for tier, thr in [("Top 15% (|s|>=2.2)", 2.2), ("Top 5%  (|s|>=3.0)", 3.0)]:
                sel = sub[sub[col].abs() >= thr]
                m = _metrics(sel[col].to_numpy(float), sel["next_1130_to_close_pct"].to_numpy(float))
                print(
                    f"  {name:<22s} | {tier} (n={m['n']:4d}): sign={m['sign']:5.2f}%, "
                    f"hit={m['hit']:5.2f}% (edge {m['edge']:+5.2f}), ret={m['ret']:+5.2f}%"
                )


if __name__ == "__main__":
    main()
