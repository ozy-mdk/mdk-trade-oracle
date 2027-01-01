"""Point-in-time BIST VIOP (Futures) feature engineering for EOD (18:15 TRT) forecasting models.

Zero-leakage guarantees:
1. Only regular-session VIOP columns (`< 18:30 TRT`) are loaded and used in `add_viop_features`.
   Evening session (`>= 19:00 TRT`) and pre-open (`< 09:55 TRT`) columns are NEVER touched here;
   they are reserved exclusively for the Pre-Market Gap Overlay evaluated before 09:55 TRT.
2. Every rolling transformation (e.g. 20-session Z-score of BofA macro unhedged flow) is strictly
   causal (uses rows `<= t` only).
3. Canonical symbol alignment (`KOZAA -> TRMET`, `KOZAL -> TRALT`) is preserved automatically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mdk_trading_oracle.core.db import PostgresManager

VIOP_BASIS_COLS = [
    "feat_viop_excess_basis_pct",
    "feat_viop_xu030_excess_basis_pct",
    "feat_viop_expiry_pressure",
]

VIOP_FLOW_COLS = [
    "feat_viop_big5_unhedged_share_pct",
    "feat_viop_mlb_macro_unhedged_z",
    "feat_viop_mlb_macro_hedge_ratio",
]

VIOP_CORE_COLS = [
    "feat_viop_excess_basis_pct",
    "feat_viop_xu030_excess_basis_pct",
    "feat_viop_big5_unhedged_share_pct",
    "feat_viop_mlb_macro_unhedged_z",
    "feat_viop_mlb_macro_hedge_ratio",
]

VIOP_BUNDLES: dict[str, list[str]] = {
    "viop_basis": VIOP_BASIS_COLS,
    "viop_flow": VIOP_FLOW_COLS,
    "viop_core": VIOP_CORE_COLS,
}

CANONICAL_ALIAS = {"KOZAA": "TRMET", "KOZAL": "TRALT"}


def load_viop_tables(db: PostgresManager) -> dict[str, pd.DataFrame]:
    """Load strictly regular-session (<= 18:15 TRT) VIOP Silver tables for EOD feature engineering."""
    daily = db.query_df("""
        SELECT
            trade_date,
            underlying_symbol,
            days_to_expiry,
            roll_ratio,
            excess_basis_pct,
            viop_to_spot_turnover_ratio,
            big5_unhedged_directional_flow_tl,
            spot_big5_net_flow_tl,
            big5_net_notional_tl,
            mlb_net_notional_tl
        FROM silver_viop_daily_summary
        WHERE NOT is_index_future
        ORDER BY underlying_symbol, trade_date
    """)
    macro = db.query_df("""
        SELECT
            trade_date,
            xu030_excess_basis_pct,
            xu030_days_to_expiry,
            xu030_roll_ratio,
            mlb_macro_unhedged_flow_tl,
            mlb_macro_hedge_ratio
        FROM silver_viop_xu030_macro_daily
        ORDER BY trade_date
    """)
    return {"daily": daily, "macro": macro}


def add_viop_features(
    df: pd.DataFrame,
    symbol: str,
    viop_tables: dict[str, pd.DataFrame],
    bundle: str = "viop_core",
) -> tuple[pd.DataFrame, list[str]]:
    """Append lean, strictly point-in-time EOD VIOP features to a stock time-series DataFrame.

    Returns `(enriched_df, added_column_names)`.
    """
    if bundle not in VIOP_BUNDLES:
        raise ValueError(f"Unknown VIOP bundle '{bundle}'. Must be one of {list(VIOP_BUNDLES)}")
    wanted_cols = list(VIOP_BUNDLES[bundle])

    out = df.copy()
    dates = pd.to_datetime(out["trade_date"])
    canon_sym = CANONICAL_ALIAS.get(symbol.upper(), symbol.upper())

    # 1. Stock-level regular-session VIOP metrics
    v_daily = viop_tables["daily"]
    sub = v_daily[v_daily["underlying_symbol"] == canon_sym].copy()
    if not sub.empty:
        sub["trade_date"] = pd.to_datetime(sub["trade_date"])
        sub = sub.sort_values("trade_date").drop_duplicates("trade_date", keep="last").set_index("trade_date")
        sub = sub.reindex(dates)
    else:
        sub = pd.DataFrame(index=dates)

    # 2. XU030 macro regular-session VIOP metrics (causal 20-session Z-score computed strictly on macro series <= t)
    v_macro = viop_tables["macro"].copy()
    if not v_macro.empty:
        v_macro["trade_date"] = pd.to_datetime(v_macro["trade_date"])
        v_macro = v_macro.sort_values("trade_date").drop_duplicates("trade_date", keep="last").set_index("trade_date")
        u_flow = v_macro["mlb_macro_unhedged_flow_tl"].astype(float)
        roll_mean = u_flow.rolling(20, min_periods=5).mean()
        roll_std = u_flow.rolling(20, min_periods=5).std().replace(0.0, np.nan)
        v_macro["mlb_macro_unhedged_z"] = ((u_flow - roll_mean) / roll_std).clip(-4.0, 4.0).fillna(0.0)
        mac = v_macro.reindex(dates, method="ffill")
    else:
        mac = pd.DataFrame(index=dates)

    # Compute candidate features (all strictly <= t)
    computed: dict[str, np.ndarray] = {}

    if "feat_viop_excess_basis_pct" in wanted_cols:
        eb = sub["excess_basis_pct"].astype(float) if "excess_basis_pct" in sub.columns else pd.Series(0.0, index=dates)
        computed["feat_viop_excess_basis_pct"] = eb.clip(-40.0, 40.0).fillna(0.0).to_numpy(dtype=float)

    if "feat_viop_xu030_excess_basis_pct" in wanted_cols:
        xeb = mac["xu030_excess_basis_pct"].astype(float) if "xu030_excess_basis_pct" in mac.columns else pd.Series(0.0, index=dates)
        computed["feat_viop_xu030_excess_basis_pct"] = xeb.clip(-40.0, 40.0).fillna(0.0).to_numpy(dtype=float)

    if "feat_viop_expiry_pressure" in wanted_cols:
        dte = sub["days_to_expiry"].astype(float) if "days_to_expiry" in sub.columns else pd.Series(np.nan, index=dates)
        pressure = np.where((dte.notna()) & (dte <= 5.0), 1.0 / np.maximum(dte.fillna(10.0), 1.0), 0.0)
        computed["feat_viop_expiry_pressure"] = pressure.astype(float)

    if "feat_viop_big5_unhedged_share_pct" in wanted_cols:
        if "big5_unhedged_directional_flow_tl" in sub.columns and "total_turnover_tl" in out.columns:
            unhedged = sub["big5_unhedged_directional_flow_tl"].astype(float).to_numpy(dtype=float)
            turnover = out["total_turnover_tl"].astype(float).to_numpy(dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                share = np.where(turnover > 0, (unhedged / turnover) * 100.0, 0.0)
            share = np.clip(np.nan_to_num(share, nan=0.0, posinf=0.0, neginf=0.0), -30.0, 30.0)
        else:
            share = np.zeros(len(out), dtype=float)
        computed["feat_viop_big5_unhedged_share_pct"] = share

    if "feat_viop_mlb_macro_unhedged_z" in wanted_cols:
        z = mac["mlb_macro_unhedged_z"].astype(float) if "mlb_macro_unhedged_z" in mac.columns else pd.Series(0.0, index=dates)
        computed["feat_viop_mlb_macro_unhedged_z"] = z.fillna(0.0).to_numpy(dtype=float)

    if "feat_viop_mlb_macro_hedge_ratio" in wanted_cols:
        hr = mac["mlb_macro_hedge_ratio"].astype(float) if "mlb_macro_hedge_ratio" in mac.columns else pd.Series(0.0, index=dates)
        computed["feat_viop_mlb_macro_hedge_ratio"] = hr.clip(0.0, 1.0).fillna(0.0).to_numpy(dtype=float)

    for col in wanted_cols:
        out[col] = computed[col]

    return out, wanted_cols
