"""Zero-leakage tests for point-in-time EOD VIOP features."""

import numpy as np
import pandas as pd

from mdk_trading_oracle.data.silver.viop_features import (
    VIOP_CORE_COLS,
    add_viop_features,
)


def _make_synthetic_frames(n: int = 80):
    dates = pd.bdate_range("2026-01-02", periods=n)
    rng = np.random.default_rng(42)
    stock_df = pd.DataFrame({
        "trade_date": dates,
        "close_price": 100.0 + np.cumsum(rng.normal(0, 1, n)),
        "total_turnover_tl": rng.uniform(5e8, 2e9, n),
    })
    viop_daily = pd.DataFrame({
        "trade_date": dates,
        "underlying_symbol": "THYAO",
        "days_to_expiry": np.tile(np.arange(20, 0, -1), (n // 20) + 1)[:n],
        "roll_ratio": rng.uniform(0, 0.3, n),
        "excess_basis_pct": rng.normal(0, 5, n),
        "viop_to_spot_turnover_ratio": rng.uniform(0.2, 0.6, n),
        "big5_unhedged_directional_flow_tl": rng.normal(0, 2e8, n),
        "spot_big5_net_flow_tl": rng.normal(0, 2e8, n),
        "big5_net_notional_tl": rng.normal(0, 1e8, n),
        "mlb_net_notional_tl": rng.normal(0, 1e7, n),
    })
    viop_macro = pd.DataFrame({
        "trade_date": dates,
        "xu030_excess_basis_pct": rng.normal(-3, 4, n),
        "xu030_days_to_expiry": np.tile(np.arange(20, 0, -1), (n // 20) + 1)[:n],
        "xu030_roll_ratio": rng.uniform(0, 0.2, n),
        "mlb_macro_unhedged_flow_tl": rng.normal(0, 1e9, n),
        "mlb_macro_hedge_ratio": rng.uniform(0, 1, n),
    })
    return stock_df, {"daily": viop_daily, "macro": viop_macro}


def test_viop_features_strictly_causal_under_future_scrambling():
    stock_df, viop_tables = _make_synthetic_frames(80)
    cutoff = 50

    base_out, cols = add_viop_features(stock_df, "THYAO", viop_tables, bundle="viop_core")
    assert cols == VIOP_CORE_COLS

    # Scramble all rows strictly AFTER cutoff
    rng = np.random.default_rng(999)
    s2 = stock_df.copy()
    s2.loc[cutoff + 1 :, "total_turnover_tl"] = rng.uniform(1e7, 9e9, len(s2) - cutoff - 1)

    d2 = viop_tables["daily"].copy()
    d2.loc[cutoff + 1 :, "excess_basis_pct"] = rng.normal(25, 10, len(d2) - cutoff - 1)
    d2.loc[cutoff + 1 :, "big5_unhedged_directional_flow_tl"] = rng.normal(5e9, 1e9, len(d2) - cutoff - 1)

    m2 = viop_tables["macro"].copy()
    m2.loc[cutoff + 1 :, "xu030_excess_basis_pct"] = rng.normal(-25, 10, len(m2) - cutoff - 1)
    m2.loc[cutoff + 1 :, "mlb_macro_unhedged_flow_tl"] = rng.normal(-9e9, 2e9, len(m2) - cutoff - 1)
    m2.loc[cutoff + 1 :, "mlb_macro_hedge_ratio"] = 0.99

    scr_out, _ = add_viop_features(s2, "THYAO", {"daily": d2, "macro": m2}, bundle="viop_core")

    for col in cols:
        np.testing.assert_allclose(
            base_out.loc[:cutoff, col].to_numpy(),
            scr_out.loc[:cutoff, col].to_numpy(),
            atol=1e-9,
            err_msg=f"Future leakage detected in {col}",
        )


def test_viop_features_exclude_evening_and_preopen_columns():
    stock_df, viop_tables = _make_synthetic_frames(40)
    for bundle in ("viop_basis", "viop_flow", "viop_core"):
        out, cols = add_viop_features(stock_df, "THYAO", viop_tables, bundle=bundle)
        for c in cols:
            assert "eve" not in c and "preopen" not in c
            assert c in out.columns
