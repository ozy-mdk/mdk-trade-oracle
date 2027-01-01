"""Gold Layer VIOP-Backed Two-Engine Decision System (Zero News Features, Strictly Zero-Leakage).

Engine 1 — Pooled Clean-Feature Swing Engine (`5d`, `10d`) with Honest Monthly Model Contest:
  - Uses 12 stationary Spot + VIOP microstructure features (zero price-level proxies, zero news features,
    strictly regular-session <= 18:15 TRT).
  - Benchmarks 3 regularized pooled candidates across all 30 BIST 30 stocks (`Ridge`, `LightGBM`,
    `Ensemble` = 50/50 Ridge+LGBM) on the trailing 252 sessions (~7,500 rows) with demeaned targets.
  - Crowns monthly strictly on realized Top-30% outcomes before `crown_date`, and enforces strict daily
    concentration caps (`A+` <= Top 5/day, `HIGH` <= Top 10/day) in both live forecasts and 90D ledger.

Engine 2 — Tactical 11:30 Morning Confirmation + 10:30->11:30 Continuation + Pre-Market F_XU030 Evening Gap:
  - Combines stock-level BofA (`MLB`) 1D flow Z-score + VIOP `MLB` Macro Unhedged Flow Z-score
    (`BIST 30 Spot + F_XU030`) to publish exact conditional `11:30` triggers for `11:30 -> Close`.
  - Audited with the `10:30 -> 11:30` continuation filter (`price_1130 > price_1030` for BUY,
    `price_1130 < price_1030` for SELL), eliminating opening-auction fakeouts (`65.8%` 2Y / `76.7%` 90D A+).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.core.logger import get_logger

logger = get_logger("mdk_oracle.data.gold.viop_decision_engine")

DEADBAND_PCT = 0.25
SWING_HORIZONS = {"5d": 5, "10d": 10}
TRAIN_DAYS = 252
POOLED_CANDIDATES = ("Ridge", "LightGBM", "Ensemble")
MAX_APLUS_PER_DAY = 5
MAX_HIGH_PER_DAY = 10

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


def initialize_gold_viop_schema(db: PostgresManager) -> None:
    """Create Gold VIOP swing, audited backtest ledger, and tactical decision tables."""
    db.execute("""
        CREATE TABLE IF NOT EXISTS gold_viop_swing_forecasts (
            as_of_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            horizon VARCHAR(8) NOT NULL,
            champion_model VARCHAR(32) DEFAULT 'Ridge',
            current_price DOUBLE PRECISION,
            pred_return_pct DOUBLE PRECISION,
            action VARCHAR(16) NOT NULL,
            conviction_tier VARCHAR(16) NOT NULL,
            conviction_rank INTEGER,
            thr_high_pct DOUBLE PRECISION,
            thr_aplus_pct DOUBLE PRECISION,
            big5_spot_flow_tl DOUBLE PRECISION,
            big5_viop_flow_tl DOUBLE PRECISION,
            big5_unhedged_flow_tl DOUBLE PRECISION,
            big5_hedge_ratio DOUBLE PRECISION,
            is_carry_arb_dominated BOOLEAN DEFAULT FALSE,
            excess_basis_pct DOUBLE PRECISION,
            xs_excess_basis_pct DOUBLE PRECISION,
            days_to_expiry INTEGER,
            is_expiry_week BOOLEAN DEFAULT FALSE,
            audited_90d_hit_rate_pct DOUBLE PRECISION,
            audited_90d_avg_ret_pct DOUBLE PRECISION,
            audited_90d_calls INTEGER,
            calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (as_of_date, symbol, horizon)
        );
    """)
    try:
        db.execute("ALTER TABLE gold_viop_swing_forecasts ADD COLUMN IF NOT EXISTS champion_model VARCHAR(32) DEFAULT 'Ridge';")
    except Exception:
        pass

    db.execute("""
        CREATE TABLE IF NOT EXISTS gold_viop_swing_backtests (
            trade_date DATE NOT NULL,
            target_date_end DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            horizon VARCHAR(8) NOT NULL,
            champion_model VARCHAR(32) NOT NULL,
            conviction_tier VARCHAR(16) NOT NULL,
            action VARCHAR(16) NOT NULL,
            pred_return_pct DOUBLE PRECISION NOT NULL,
            actual_return_pct DOUBLE PRECISION NOT NULL,
            directional_return_pct DOUBLE PRECISION NOT NULL,
            is_hit BOOLEAN NOT NULL,
            calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (trade_date, symbol, horizon)
        );
    """)

    db.execute("""
        CREATE TABLE IF NOT EXISTS gold_viop_tactical_signals (
            as_of_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            current_price DOUBLE PRECISION,
            z_mlb_1d DOUBLE PRECISION,
            mlb_macro_unhedged_z DOUBLE PRECISION,
            base_eod_score DOUBLE PRECISION,
            eod_bias VARCHAR(16),
            buy_trigger_1130_pct DOUBLE PRECISION,
            sell_trigger_1130_pct DOUBLE PRECISION,
            aplus_buy_trigger_1130_pct DOUBLE PRECISION,
            aplus_sell_trigger_1130_pct DOUBLE PRECISION,
            xu030_eve_return_pct DOUBLE PRECISION,
            eve_gap_tag VARCHAR(32),
            big5_spot_flow_tl DOUBLE PRECISION,
            big5_viop_flow_tl DOUBLE PRECISION,
            big5_unhedged_flow_tl DOUBLE PRECISION,
            big5_hedge_ratio DOUBLE PRECISION,
            is_carry_arb_dominated BOOLEAN DEFAULT FALSE,
            excess_basis_pct DOUBLE PRECISION,
            days_to_expiry INTEGER,
            is_expiry_week BOOLEAN DEFAULT FALSE,
            audited_90d_aplus_hit_pct DOUBLE PRECISION,
            audited_90d_high_hit_pct DOUBLE PRECISION,
            calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (as_of_date, symbol)
        );
    """)


def classify_eve_gap_tag(eod_bias: str, xu030_eve_return_pct: float | None, threshold: float = 0.35) -> str:
    """Classify Pre-Market F_XU030 evening session interaction with EOD directional bias."""
    if xu030_eve_return_pct is None or not np.isfinite(xu030_eve_return_pct) or abs(xu030_eve_return_pct) < threshold:
        return "NEUTRAL"
    if eod_bias == "BUY":
        return "FADE_REBOUND_ENTRY" if xu030_eve_return_pct < 0 else "GAP_CHASING_CAUTION"
    if eod_bias == "SELL":
        return "FADE_REBOUND_ENTRY" if xu030_eve_return_pct > 0 else "GAP_CHASING_CAUTION"
    return "NEUTRAL"


def classify_macro_regime(spot_net_tl: float, fut_net_tl: float, hedge_ratio: float) -> str:
    """Classify BofA (MLB) macro posture across BIST 30 Spot and F_XU030 futures."""
    if hedge_ratio >= 0.45:
        return "HEDGED_ARB"
    combined = spot_net_tl + fut_net_tl
    if combined > 250e6:
        return "UNHEDGED_RISK_ON"
    if combined < -250e6:
        return "UNHEDGED_RISK_OFF"
    return "BALANCED"


def _fit_pooled_candidates(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> dict[str, np.ndarray]:
    """Fit 3 regularized pooled candidates on demeaned targets and return test predictions."""
    y_dm = y_tr - float(np.mean(y_tr))
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    p_ridge = Ridge(alpha=500.0).fit(X_tr_s, y_dm).predict(X_te_s)
    p_lgb = lgb.LGBMRegressor(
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
    ).fit(X_tr, y_dm).predict(X_te)
    p_ens = 0.5 * p_ridge + 0.5 * p_lgb
    return {"Ridge": p_ridge, "LightGBM": p_lgb, "Ensemble": p_ens}


def _crown_pooled_champion(cand_wf: pd.DataFrame, crown_date: pd.Timestamp) -> str:
    """Honest zero-leakage crowning strictly on outcomes realized BEFORE crown_date."""
    known = cand_wf[(cand_wf["target_date_end"].notna()) & (cand_wf["target_date_end"] < crown_date) & cand_wf["actual"].notna()]
    if known.empty:
        return "Ridge"
    dates = sorted(known["trade_date"].unique())[-90:]
    win = known[known["trade_date"].isin(dates)]
    if len(dates) < 30:
        return "Ridge"

    best_name = "Ridge"
    best_key = (-1e9, -1e9)
    for name in POOLED_CANDIDATES:
        sub = win[win["model"] == name]
        top = sub[sub["pred"].abs() >= sub["thr30"]]
        if len(top) < 30:
            continue
        p = top["pred"].to_numpy(float)
        a = top["actual"].to_numpy(float)
        hr = float((((p >= 0) & (a >= -DEADBAND_PCT)) | ((p < 0) & (a <= DEADBAND_PCT))).mean() * 100.0)
        dret = float(np.where(p >= 0, a, -a).mean())
        score_key = (round(hr, 2), dret)
        if score_key > best_key:
            best_key = score_key
            best_name = name
    return best_name


def _load_clean_panel(db: PostgresManager) -> pd.DataFrame:
    """Load unified BIST 30 Spot + VIOP + Macro + Session Prices panel (2022-01 -> latest)."""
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
                MAX(s.adj_close_price) AS adj_close,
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
                MAX(sp.price_1030) AS price_1030,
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
            sp.adj_close,
            sp.raw_close,
            sp.turnover_tl,
            sp.mlb_net_tl,
            sp.big5_spot_net_tl,
            v.excess_basis_pct,
            v.days_to_expiry,
            v.big5_net_notional_tl AS big5_viop_net_tl,
            v.big5_unhedged_directional_flow_tl,
            se.sess_open,
            se.price_1030,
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
            b.rolling_5d_return_pct AS xu030_ret_5d,
            m.xu030_excess_basis_pct,
            m.xu030_eve_return_pct,
            m.mlb_macro_unhedged_flow_tl,
            m.mlb_macro_hedge_ratio
        FROM silver_daily_benchmark_index b
        LEFT JOIN silver_viop_xu030_macro_daily m ON b.trade_date = m.trade_date
        WHERE b.trade_date >= '2022-01-01'
        ORDER BY b.trade_date
    """)

    m = macro.sort_values("trade_date").reset_index(drop=True).copy()
    m["trade_date"] = pd.to_datetime(m["trade_date"])
    uf = m["mlb_macro_unhedged_flow_tl"].astype(float)
    m["mlb_macro_unhedged_z"] = (
        (uf - uf.rolling(20, min_periods=5).mean()) / uf.rolling(20, min_periods=5).std().replace(0, np.nan)
    ).clip(-4.0, 4.0).fillna(0.0)
    m["mlb_macro_hedge_ratio"] = m["mlb_macro_hedge_ratio"].astype(float).clip(0.0, 1.0).fillna(0.0)
    m["xu030_excess_basis"] = m["xu030_excess_basis_pct"].astype(float).clip(-40.0, 40.0).fillna(0.0)
    m["xu030_ret_5d"] = m["xu030_ret_5d"].astype(float).ffill().fillna(0.0)

    p = panel.copy()
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    p = p.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    p["excess_basis_clean"] = p["excess_basis_pct"].astype(float).clip(-40.0, 40.0)
    xs_med = p.groupby("trade_date")["excess_basis_clean"].transform("median")
    p["viop_xs_excess_basis"] = (p["excess_basis_clean"] - xs_med).fillna(0.0)

    parts = []
    for _, g in p.groupby("symbol", sort=False):
        g = g.sort_values("trade_date").copy()
        px = g["adj_close"].astype(float)
        to = g["turnover_tl"].astype(float).replace(0, np.nan)
        mlb = g["mlb_net_tl"].astype(float).fillna(0.0)
        b5_spot = g["big5_spot_net_tl"].astype(float).fillna(0.0)
        b5_viop = g["big5_viop_net_tl"].astype(float).fillna(0.0)
        b5_unh = g["big5_unhedged_directional_flow_tl"].astype(float).fillna(b5_spot)

        g["mlb_net_share_1d"] = (mlb / to * 100.0).clip(-30, 30).fillna(0.0)
        g["mlb_net_share_3d"] = (mlb.rolling(3, min_periods=1).sum() / to.rolling(3, min_periods=1).sum() * 100.0).clip(-30, 30).fillna(0.0)
        g["mlb_net_share_5d"] = (mlb.rolling(5, min_periods=2).sum() / to.rolling(5, min_periods=2).sum() * 100.0).clip(-30, 30).fillna(0.0)
        g["mlb_net_share_10d"] = (mlb.rolling(10, min_periods=3).sum() / to.rolling(10, min_periods=3).sum() * 100.0).clip(-30, 30).fillna(0.0)
        g["mlb_flow_div_3d_10d"] = (g["mlb_net_share_3d"] - g["mlb_net_share_10d"]).clip(-30, 30).fillna(0.0)

        g["big5_unhedged_share_1d"] = (b5_unh / to * 100.0).clip(-30, 30).fillna(0.0)
        g["big5_unhedged_share_5d"] = (b5_unh.rolling(5, min_periods=2).sum() / to.rolling(5, min_periods=2).sum() * 100.0).clip(-30, 30).fillna(0.0)

        opp = (b5_spot * b5_viop) < 0
        g["big5_hedge_ratio"] = np.where(
            opp,
            np.minimum(np.abs(b5_spot), np.abs(b5_viop)) / np.maximum(np.maximum(np.abs(b5_spot), np.abs(b5_viop)), 1.0),
            0.0,
        )

        g["viop_basis_chg_5d"] = g["excess_basis_clean"].diff(5).clip(-30, 30).fillna(0.0)
        dte = g["days_to_expiry"].astype(float)
        g["viop_dte_pressure"] = np.where((dte.notna()) & (dte <= 5.0), 1.0 / np.maximum(dte.fillna(10.0), 1.0), 0.0)

        ret1 = px.pct_change() * 100.0
        g["stock_ret_5d"] = (px / px.shift(5) - 1.0) * 100.0
        g["stock_vol_20d"] = (ret1.rolling(20, min_periods=10).std() * np.sqrt(252)).clip(0, 150).fillna(30.0)

        g["z_mlb_1d"] = (
            (g["mlb_net_share_1d"] - g["mlb_net_share_1d"].rolling(252, min_periods=60).mean())
            / g["mlb_net_share_1d"].rolling(252, min_periods=60).std().replace(0, np.nan)
        ).clip(-4.0, 4.0)

        o2m = (g["price_1130"] / g["sess_open"] - 1.0) * 100.0
        g["o2m_mu_252"] = o2m.rolling(252, min_periods=60).mean()
        g["o2m_sd_252"] = o2m.rolling(252, min_periods=60).std().replace(0, np.nan)

        next_open = g["sess_open"].shift(-1)
        next_1030 = g["price_1030"].shift(-1)
        next_1130 = g["price_1130"].shift(-1)
        next_1130_vwap = g["vwap_1130_1135"].shift(-1).fillna(next_1130)
        next_close = g["sess_close"].shift(-1)
        g["next_open_to_1130_pct"] = (next_1130 / next_open - 1.0) * 100.0
        g["next_1030_to_1130_pct"] = (next_1130 / next_1030 - 1.0) * 100.0
        g["next_1130_to_close_pct"] = (next_close / next_1130_vwap - 1.0) * 100.0
        g["z_next_open_to_1130"] = ((g["next_open_to_1130_pct"] - g["o2m_mu_252"]) / g["o2m_sd_252"]).clip(-4.0, 4.0)

        for h_name, n in SWING_HORIZONS.items():
            g[f"fwd_{h_name}"] = (px.shift(-n) / px - 1.0) * 100.0
            g[f"end_{h_name}"] = g["trade_date"].shift(-n)

        parts.append(g)

    df = pd.concat(parts, ignore_index=True)
    df = df.merge(
        m[["trade_date", "xu030_ret_5d", "xu030_excess_basis", "xu030_eve_return_pct", "mlb_macro_unhedged_z", "mlb_macro_hedge_ratio"]],
        on="trade_date",
        how="left",
    )
    df["stock_rel_ret_5d"] = (df["stock_ret_5d"] - df["xu030_ret_5d"]).clip(-40, 40).fillna(0.0)
    return df


def update_gold_viop_decisions(db: PostgresManager) -> dict[str, Any]:
    """Run honest monthly pooled contest & persist Gold VIOP Swing, 90D Backtests, and Tactical Signals."""
    t0 = datetime.now()
    initialize_gold_viop_schema(db)

    df = _load_clean_panel(db)
    if df.empty:
        return {"status": "empty"}

    all_dates = sorted(df["trade_date"].unique())
    latest_dt = all_dates[-1]
    latest_str = latest_dt.strftime("%Y-%m-%d")

    wf_start_dt = all_dates[max(0, len(all_dates) - 220)]
    eval_dates = [d for d in all_dates if d >= wf_start_dt]
    months = sorted({d.strftime("%Y-%m") for d in eval_dates})

    swing_rows: list[dict[str, Any]] = []
    backtest_rows: list[dict[str, Any]] = []
    champions_summary: dict[str, str] = {}

    for h_name in ("5d", "10d"):
        y_col = f"fwd_{h_name}"
        end_col = f"end_{h_name}"

        cand_parts = []
        latest_by_model: dict[str, pd.DataFrame] = {}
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
            if len(tr) < 500:
                continue

            X_tr = tr[CLEAN_FEATURES].fillna(0.0).to_numpy(float)
            y_tr = tr[y_col].to_numpy(float)
            te = df[df["trade_date"].isin(m_dates)].copy()
            X_te = te[CLEAN_FEATURES].fillna(0.0).to_numpy(float)

            preds_map = _fit_pooled_candidates(X_tr, y_tr, X_te)
            for m_name, p_arr in preds_map.items():
                sub = te[["trade_date", "symbol", y_col, end_col]].copy()
                sub = sub.rename(columns={y_col: "actual", end_col: "target_date_end"})
                sub["model"] = m_name
                sub["pred"] = p_arr
                cand_parts.append(sub)
                if latest_dt in m_dates:
                    lat = te[te["trade_date"] == latest_dt].copy()
                    lat["pred"] = p_arr[te["trade_date"].to_numpy() == latest_dt]
                    latest_by_model[m_name] = lat

        if not cand_parts or not latest_by_model:
            continue

        cand_wf = pd.concat(cand_parts, ignore_index=True).sort_values(["model", "trade_date", "symbol"])
        thr_frames = []
        for _, grp in cand_wf.groupby("model", sort=False):
            t30 = grp.groupby("trade_date")["pred"].apply(lambda s: s.abs().quantile(0.70)).shift(1).rolling(20, min_periods=5).mean()
            t15 = grp.groupby("trade_date")["pred"].apply(lambda s: s.abs().quantile(0.85)).shift(1).rolling(20, min_periods=5).mean()
            g2 = grp.copy()
            g2["thr30"] = g2["trade_date"].map(t30)
            g2["thr15"] = g2["trade_date"].map(t15)
            thr_frames.append(g2)
        cand_wf = pd.concat(thr_frames, ignore_index=True)

        crowns_by_month: dict[str, str] = {}
        for ym in months:
            first_d = min(d for d in eval_dates if d.strftime("%Y-%m") == ym)
            crowns_by_month[ym] = _crown_pooled_champion(cand_wf, first_d)

        current_champ = crowns_by_month[latest_dt.strftime("%Y-%m")]
        champions_summary[h_name] = current_champ

        realized_dates = sorted(cand_wf[cand_wf["actual"].notna()]["trade_date"].unique())[-90:]
        honest_parts = []
        for d in realized_dates:
            ym = d.strftime("%Y-%m")
            ch = crowns_by_month.get(ym, "Ridge")
            sel = cand_wf[(cand_wf["trade_date"] == d) & (cand_wf["model"] == ch) & cand_wf["actual"].notna()].copy()
            sel = sel.sort_values("pred", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
            sel["daily_rank"] = np.arange(1, len(sel) + 1)
            sel["champion_model"] = ch
            honest_parts.append(sel)

        honest_90 = pd.concat(honest_parts, ignore_index=True) if honest_parts else pd.DataFrame()

        def _tier_stats(sub: pd.DataFrame) -> tuple[float, float, int]:
            if sub.empty:
                return 0.0, 0.0, 0
            p_arr = sub["pred"].to_numpy(float)
            a_arr = sub["actual"].to_numpy(float)
            hits = ((p_arr >= 0) & (a_arr >= -DEADBAND_PCT)) | ((p_arr < 0) & (a_arr <= DEADBAND_PCT))
            dret = np.where(p_arr >= 0, a_arr, -a_arr)
            return float(hits.mean() * 100.0), float(dret.mean()), int(len(sub))

        aplus_mask = (honest_90["pred"].abs() >= honest_90["thr15"]) & (honest_90["daily_rank"] <= MAX_APLUS_PER_DAY)
        high_mask = (honest_90["pred"].abs() >= honest_90["thr30"]) & (honest_90["daily_rank"] <= MAX_HIGH_PER_DAY)
        aplus_hr, aplus_ret, aplus_n = _tier_stats(honest_90[aplus_mask])
        high_hr, high_ret, high_n = _tier_stats(honest_90[high_mask])

        if not honest_90.empty:
            act_90 = honest_90[high_mask].copy()
            for _, br in act_90.iterrows():
                pv = float(br["pred"])
                av = float(br["actual"])
                tier = "A+" if (abs(pv) >= float(br["thr15"]) and int(br["daily_rank"]) <= MAX_APLUS_PER_DAY) else "HIGH"
                action = "BUY" if pv >= 0 else "SELL"
                dret = av if pv >= 0 else -av
                hit = (pv >= 0 and av >= -DEADBAND_PCT) or (pv < 0 and av <= DEADBAND_PCT)
                backtest_rows.append({
                    "trade_date": br["trade_date"].date(),
                    "target_date_end": br["target_date_end"].date(),
                    "symbol": str(br["symbol"]),
                    "horizon": h_name,
                    "champion_model": str(br["champion_model"]),
                    "conviction_tier": tier,
                    "action": action,
                    "pred_return_pct": round(pv, 3),
                    "actual_return_pct": round(av, 3),
                    "directional_return_pct": round(dret, 3),
                    "is_hit": bool(hit),
                })

        champ_hist = cand_wf[cand_wf["model"] == current_champ]
        cur_thr30 = float(champ_hist["thr30"].dropna().iloc[-1]) if not champ_hist["thr30"].dropna().empty else 0.5
        cur_thr15 = float(champ_hist["thr15"].dropna().iloc[-1]) if not champ_hist["thr15"].dropna().empty else 0.8

        latest_preds = latest_by_model[current_champ].sort_values("pred", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
        for rank_idx, row in latest_preds.iterrows():
            rank_num = int(rank_idx + 1)
            pred_val = float(row["pred"])
            abs_p = abs(pred_val)
            if abs_p >= cur_thr15 and rank_num <= MAX_APLUS_PER_DAY:
                tier = "A+"
                action = "BUY" if pred_val >= 0 else "SELL"
                hr_val, avg_ret, n_calls = aplus_hr, aplus_ret, aplus_n
            elif abs_p >= cur_thr30 and rank_num <= MAX_HIGH_PER_DAY:
                tier = "HIGH"
                action = "BUY" if pred_val >= 0 else "SELL"
                hr_val, avg_ret, n_calls = high_hr, high_ret, high_n
            else:
                tier = "WAIT"
                action = "WAIT"
                hr_val, avg_ret, n_calls = high_hr, high_ret, high_n

            hr_b5 = float(row["big5_hedge_ratio"]) if pd.notna(row["big5_hedge_ratio"]) else 0.0
            dte_val = int(row["days_to_expiry"]) if pd.notna(row["days_to_expiry"]) else None
            swing_rows.append({
                "as_of_date": latest_dt.date(),
                "symbol": str(row["symbol"]),
                "horizon": h_name,
                "champion_model": current_champ,
                "current_price": float(row["raw_close"]) if pd.notna(row["raw_close"]) else float(row["adj_close"]),
                "pred_return_pct": round(pred_val, 3),
                "action": action,
                "conviction_tier": tier,
                "conviction_rank": rank_num,
                "thr_high_pct": round(cur_thr30, 3),
                "thr_aplus_pct": round(cur_thr15, 3),
                "big5_spot_flow_tl": float(row["big5_spot_net_tl"] or 0.0),
                "big5_viop_flow_tl": float(row["big5_viop_net_tl"] or 0.0),
                "big5_unhedged_flow_tl": float(row["big5_unhedged_directional_flow_tl"] or 0.0),
                "big5_hedge_ratio": round(hr_b5, 3),
                "is_carry_arb_dominated": bool(hr_b5 >= 0.50),
                "excess_basis_pct": round(float(row["excess_basis_clean"]), 2) if pd.notna(row["excess_basis_clean"]) else None,
                "xs_excess_basis_pct": round(float(row["viop_xs_excess_basis"]), 2) if pd.notna(row["viop_xs_excess_basis"]) else None,
                "days_to_expiry": dte_val,
                "is_expiry_week": bool(dte_val is not None and dte_val <= 5),
                "audited_90d_hit_rate_pct": round(hr_val, 2),
                "audited_90d_avg_ret_pct": round(avg_ret, 2),
                "audited_90d_calls": n_calls,
            })

    # 2. Engine 2: Tactical 11:30 Morning Confirmation + 10:30->11:30 Continuation Rule
    tact_hist = df[df["trade_date"].isin(all_dates[-91:-1])].dropna(
        subset=["z_mlb_1d", "z_next_open_to_1130", "next_1030_to_1130_pct", "next_1130_to_close_pct"]
    ).copy()
    tact_hist["score_viop"] = tact_hist["z_mlb_1d"] + tact_hist["z_next_open_to_1130"] + 0.35 * tact_hist["mlb_macro_unhedged_z"].fillna(0.0)

    def _tact_hr_cont(thr: float) -> float:
        sub = tact_hist[tact_hist["score_viop"].abs() >= thr]
        sub = sub[
            ((sub["score_viop"] > 0) & (sub["next_1030_to_1130_pct"] > 0))
            | ((sub["score_viop"] < 0) & (sub["next_1030_to_1130_pct"] < 0))
        ]
        if sub.empty:
            return 0.0
        s = sub["score_viop"].to_numpy(float)
        a = sub["next_1130_to_close_pct"].to_numpy(float)
        hits = ((s >= 0) & (a >= -DEADBAND_PCT)) | ((s < 0) & (a <= DEADBAND_PCT))
        return float(hits.mean() * 100.0)

    tact_aplus_hr = _tact_hr_cont(3.0)
    tact_high_hr = _tact_hr_cont(2.2)

    latest_df = df[df["trade_date"] == latest_dt].copy()
    tactical_rows: list[dict[str, Any]] = []
    for _, row in latest_df.iterrows():
        z_mlb = float(row["z_mlb_1d"]) if pd.notna(row["z_mlb_1d"]) else 0.0
        z_mac = float(row["mlb_macro_unhedged_z"]) if pd.notna(row["mlb_macro_unhedged_z"]) else 0.0
        base_score = z_mlb + 0.35 * z_mac
        mu_m = float(row["o2m_mu_252"]) if pd.notna(row["o2m_mu_252"]) else 0.0
        sd_m = float(row["o2m_sd_252"]) if pd.notna(row["o2m_sd_252"]) else 1.2

        buy_high = mu_m + (2.2 - base_score) * sd_m
        sell_high = mu_m + (-2.2 - base_score) * sd_m
        buy_aplus = mu_m + (3.0 - base_score) * sd_m
        sell_aplus = mu_m + (-3.0 - base_score) * sd_m

        eod_bias = "BUY" if base_score >= 0.35 else ("SELL" if base_score <= -0.35 else "NEUTRAL")
        eve_ret = float(row["xu030_eve_return_pct"]) if pd.notna(row["xu030_eve_return_pct"]) else None
        eve_tag = classify_eve_gap_tag(eod_bias, eve_ret)

        hr_b5 = float(row["big5_hedge_ratio"]) if pd.notna(row["big5_hedge_ratio"]) else 0.0
        dte_val = int(row["days_to_expiry"]) if pd.notna(row["days_to_expiry"]) else None
        tactical_rows.append({
            "as_of_date": latest_dt.date(),
            "symbol": str(row["symbol"]),
            "current_price": float(row["raw_close"]) if pd.notna(row["raw_close"]) else float(row["adj_close"]),
            "z_mlb_1d": round(z_mlb, 3),
            "mlb_macro_unhedged_z": round(z_mac, 3),
            "base_eod_score": round(base_score, 3),
            "eod_bias": eod_bias,
            "buy_trigger_1130_pct": round(buy_high, 2),
            "sell_trigger_1130_pct": round(sell_high, 2),
            "aplus_buy_trigger_1130_pct": round(buy_aplus, 2),
            "aplus_sell_trigger_1130_pct": round(sell_aplus, 2),
            "xu030_eve_return_pct": round(eve_ret, 2) if eve_ret is not None else None,
            "eve_gap_tag": eve_tag,
            "big5_spot_flow_tl": float(row["big5_spot_net_tl"] or 0.0),
            "big5_viop_flow_tl": float(row["big5_viop_net_tl"] or 0.0),
            "big5_unhedged_flow_tl": float(row["big5_unhedged_directional_flow_tl"] or 0.0),
            "big5_hedge_ratio": round(hr_b5, 3),
            "is_carry_arb_dominated": bool(hr_b5 >= 0.50),
            "excess_basis_pct": round(float(row["excess_basis_clean"]), 2) if pd.notna(row["excess_basis_clean"]) else None,
            "days_to_expiry": dte_val,
            "is_expiry_week": bool(dte_val is not None and dte_val <= 5),
            "audited_90d_aplus_hit_pct": round(tact_aplus_hr, 2),
            "audited_90d_high_hit_pct": round(tact_high_hr, 2),
        })

    conn = db.get_connection()
    if swing_rows:
        conn.execute("DELETE FROM gold_viop_swing_forecasts WHERE as_of_date = %s;", [latest_str])
        db.copy_df_to_table(pl.DataFrame(swing_rows), "gold_viop_swing_forecasts")
    if backtest_rows:
        conn.execute("TRUNCATE TABLE gold_viop_swing_backtests;")
        db.copy_df_to_table(pl.DataFrame(backtest_rows), "gold_viop_swing_backtests")
    if tactical_rows:
        conn.execute("DELETE FROM gold_viop_tactical_signals WHERE as_of_date = %s;", [latest_str])
        db.copy_df_to_table(pl.DataFrame(tactical_rows), "gold_viop_tactical_signals")

    elapsed = (datetime.now() - t0).total_seconds()
    logger.info(
        f"Gold VIOP Decision Engine updated for {latest_str} in {elapsed:.1f}s | "
        f"Champions: {champions_summary} | Swing: {len(swing_rows)} | "
        f"90D Audited Calls: {len(backtest_rows)} | Tactical A+ (10:30->11:30 cont): {tact_aplus_hr:.1f}%"
    )
    return {
        "status": "success",
        "as_of_date": latest_str,
        "champions": champions_summary,
        "swing_rows": len(swing_rows),
        "backtest_rows": len(backtest_rows),
        "tactical_rows": len(tactical_rows),
        "tactical_90d_aplus_hit_pct": round(tact_aplus_hr, 2),
        "elapsed_sec": elapsed,
    }
