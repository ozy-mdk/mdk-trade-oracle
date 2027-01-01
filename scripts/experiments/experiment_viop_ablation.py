#!/usr/bin/env python3
"""Phase 2 Zero-Leakage VIOP Feature Ablation & Pre-Market Evening Gap Evaluation.

Experiment A (EOD 18:15 TRT, strictly zero-leakage honest monthly re-crowning):
  Focus stocks: ASELS, GARAN, AKBNK, YKBNK, ISCTR, THYAO
  Horizons: 1d, 3d, 5d, 10d, 15d, 30d
  Variants compared on the exact same honest 90-session track (monthly crown on target_date_end < crown_date):
    - baseline   (current config/tournament_policy.yaml default_policy per horizon)
    - viop_basis (baseline + excess_basis_pct, xu030_excess_basis_pct, expiry_pressure)
    - viop_flow  (baseline + big5_unhedged_share_pct, mlb_macro_unhedged_z, mlb_macro_hedge_ratio)
    - viop_core  (baseline + 5 orthogonal basis + flow features)

Experiment B (Pre-Market 09:55 TRT Evening Gap Overlay for 1D):
  Evaluates F_XU030 evening return (18:10 -> 23:00 TRT) & evening MLB net flow as a pre-market
  gap predictor and decision gate on the 90-session honest 1D ledger (gold_tertip_walk_forward_backtests).
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.data.gold.tertip_multi_horizon_crowning import (
    CANDIDATE_HISTORY_SESSIONS,
    CROWN_EVAL_SESSIONS,
    HORIZON_DAYS,
    candidate_configs,
)
from mdk_trading_oracle.data.silver.event_regime_features import (
    apply_feature_set,
    load_event_tables,
    tournament_policy,
)
from mdk_trading_oracle.data.silver.tertip_ml_forecaster import (
    DEADBAND_PCT,
    _check_hit,
    extract_3pillar_time_series,
    get_feature_cols_for_mode,
)
from mdk_trading_oracle.data.silver.tertip_multi_horizon_forecaster import (
    engineer_multi_horizon_features,
    evaluate_horizon_walk_forward,
)
from mdk_trading_oracle.data.silver.viop_features import (
    add_viop_features,
    load_viop_tables,
)
from mdk_trading_oracle.models.horizon_crowning import crown_single
from mdk_trading_oracle.models.t1_forecast import (
    T1Config,
    forecast_t1,
    prepare_feature_frame,
    t1_labels,
)

FOCUS_STOCKS = ["ASELS", "GARAN", "AKBNK", "YKBNK", "ISCTR", "THYAO"]
HORIZONS = ["1d", "3d", "5d", "10d", "15d", "30d"]
VARIANTS = ["baseline", "viop_basis", "viop_flow", "viop_core"]
TRACK_SESSIONS = 90


def _score_honest_track(cand_df: pd.DataFrame, horizon: str, configs: list[Any]) -> dict[str, Any]:
    """Run honest monthly re-crowning on cand_df and score the trailing TRACK_SESSIONS realized origins."""
    if cand_df.empty:
        return {"n": 0, "hit_rate": 0.0, "up_rate": 0.0, "down_rate": 0.0, "mae": 0.0}

    dates = sorted(cand_df["trade_date"].unique())
    eval_dates = dates[-TRACK_SESSIONS:]
    months = sorted({d[:7] for d in eval_dates})

    crowns_by_month: dict[str, str] = {}
    for ym in months:
        first_day = min(d for d in eval_dates if d[:7] == ym)
        res = crown_single(cand_df, first_day, horizon, configs=configs, eval_sessions=CROWN_EVAL_SESSIONS)
        if res is not None:
            crowns_by_month[ym] = res["config"].key

    picked_rows = []
    for d in eval_dates:
        ck = crowns_by_month.get(d[:7])
        if not ck:
            continue
        row = cand_df[(cand_df["trade_date"] == d) & (cand_df["config_key"] == ck)]
        if not row.empty:
            picked_rows.append(row.iloc[0])

    if not picked_rows:
        return {"n": 0, "hit_rate": 0.0, "up_rate": 0.0, "down_rate": 0.0, "mae": 0.0}

    trk = pd.DataFrame(picked_rows)
    act = trk["actual_return_pct"].to_numpy(float)
    pred = trk["pred_return_pct"].to_numpy(float)
    hits = trk["is_hit"].to_numpy(bool)
    # Constant baselines evaluated with the same +-DEADBAND_PCT deadband
    up_hits = (act >= -DEADBAND_PCT)
    down_hits = (act <= DEADBAND_PCT)
    return {
        "n": len(trk),
        "hit_rate": float(hits.mean() * 100.0),
        "up_rate": float(up_hits.mean() * 100.0),
        "down_rate": float(down_hits.mean() * 100.0),
        "mae": float(np.abs(pred - act).mean()),
    }


def _eval_stock_worker(symbol: str) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["POLARS_MAX_THREADS"] = "1"

    db = PostgresManager()
    ev = load_event_tables(db)
    viop_tables = load_viop_tables(db)
    pol_default = tournament_policy().get("default_policy", {})
    all_configs = candidate_configs()

    raw_df = extract_3pillar_time_series(db, symbol)
    raw_df = raw_df.sort_values("trade_date").reset_index(drop=True)
    swing_base, _ = engineer_multi_horizon_features(raw_df.copy(), feature_mode="FIFO_PLUS_YTD")

    dates = pd.to_datetime(raw_df["trade_date"]).dt.strftime("%Y-%m-%d").tolist()
    n_total = len(raw_df)
    start_idx = max(0, n_total - CANDIDATE_HISTORY_SESSIONS)

    results: dict[str, dict[str, dict[str, Any]]] = {h: {} for h in HORIZONS}

    for h in HORIZONS:
        base_fs = pol_default.get(h, {}).get("feature_set", "production")
        excl_lb = pol_default.get(h, {}).get("exclude_lookback")
        configs = [c for c in all_configs if c.lookback != excl_lb] if excl_lb else all_configs

        for variant in VARIANTS:
            if h == "1d":
                src, extra, drop = apply_feature_set(raw_df.copy(), symbol, base_fs, ev)
                if variant != "baseline":
                    src, viop_cols = add_viop_features(src, symbol, viop_tables, bundle=variant)
                    extra = list(extra) + viop_cols
                mode_cols = {
                    m: [col for col in get_feature_cols_for_mode(m) if col not in drop] + extra
                    for m in {c.feature_mode for c in configs}
                }
                frame = prepare_feature_frame(src, sorted({col for cols in mode_cols.values() for col in cols}))
                labels = t1_labels(frame)
                t1_start = max(65, n_total - 210)
                t1_end = n_total - 2
                rows = []
                for c in configs:
                    cfg = T1Config(c.model, c.lookback, c.feature_mode, label=c.key)
                    f_cols = mode_cols[c.feature_mode]
                    for idx in range(t1_start, t1_end + 1):
                        act = float(labels.iloc[idx])
                        if not np.isfinite(act):
                            continue
                        fc = forecast_t1(frame, idx, cfg, f_cols, labels)
                        if fc is None:
                            continue
                        pred = float(fc["model_return_pct"])
                        rows.append({
                            "horizon": h,
                            "trade_date": dates[idx],
                            "target_date_end": dates[idx + 1],
                            "config_key": c.key,
                            "actual_return_pct": act,
                            "pred_return_pct": pred,
                            "is_hit": bool(_check_hit(pred, act)),
                            "err_pct": abs(pred - act),
                        })
                cand_df = pd.DataFrame(rows)
            else:
                frame = apply_feature_set(swing_base.copy(), symbol, base_fs, ev)[0]
                if variant != "baseline":
                    frame, _ = add_viop_features(frame, symbol, viop_tables, bundle=variant)
                n_days = HORIZON_DAYS[h]
                last_idx = n_total - n_days - 1
                n_eval = last_idx - start_idx + 1
                rows = []
                for c in configs:
                    res = evaluate_horizon_walk_forward(
                        frame.copy(), h, c.model, train_lookback_sessions=c.lookback,
                        n_eval_sessions=n_eval, feature_mode=c.feature_mode,
                    )
                    for r in res["ledger"]:
                        rows.append({
                            "horizon": h,
                            "trade_date": r["trade_date"],
                            "target_date_end": str(r["target_date_end"])[:10],
                            "config_key": c.key,
                            "actual_return_pct": float(r["actual_return_pct"]),
                            "pred_return_pct": float(r["pred_return_pct"]),
                            "is_hit": bool(r["is_hit"]),
                            "err_pct": float(r["err_pct"]),
                        })
                cand_df = pd.DataFrame(rows)

            results[h][variant] = _score_honest_track(cand_df, h, configs)

    return {"symbol": symbol, "results": results}


def run_evening_gap_study() -> None:
    """Experiment B: Evaluate F_XU030 evening session (19:00-23:00 TRT) as a Pre-Market 1D Gap Overlay."""
    db = PostgresManager()
    print("\n" + "=" * 95)
    print("EXPERIMENT B: PRE-MARKET F_XU030 EVENING SESSION (19:00-23:00 TRT) GAP OVERLAY FOR 1D")
    print("=" * 95)

    # 1. Full-history correlation: evening return at day T -> next-day (T+1) XU030 & BIST30 Spot open gap & close return
    df_xu = db.query_df("""
        WITH xu AS (
            SELECT
                m.trade_date,
                m.xu030_eve_return_pct,
                m.mlb_xu030_eve_net_tl,
                b.close_price AS spot_close_t,
                LEAD(b.open_price) OVER (ORDER BY m.trade_date) AS spot_open_t1,
                LEAD(b.close_price) OVER (ORDER BY m.trade_date) AS spot_close_t1
            FROM silver_viop_xu030_macro_daily m
            JOIN silver_daily_benchmark_index b ON m.trade_date = b.trade_date
            WHERE m.xu030_eve_return_pct IS NOT NULL
        )
        SELECT
            trade_date,
            xu030_eve_return_pct,
            mlb_xu030_eve_net_tl,
            (spot_open_t1 - spot_close_t) / NULLIF(spot_close_t, 0.0) * 100.0 AS next_open_gap_pct,
            (spot_close_t1 - spot_close_t) / NULLIF(spot_close_t, 0.0) * 100.0 AS next_close_ret_pct
        FROM xu
        WHERE spot_open_t1 IS NOT NULL AND spot_close_t1 IS NOT NULL
        ORDER BY trade_date
    """)
    for label, sub in [("Full 2022-2026", df_xu), ("Recent 2025-2026", df_xu[df_xu["trade_date"] >= pd.Timestamp("2025-01-01").date()])]:
        corr_gap = sub["xu030_eve_return_pct"].corr(sub["next_open_gap_pct"])
        corr_cls = sub["xu030_eve_return_pct"].corr(sub["next_close_ret_pct"])
        sig = sub[sub["xu030_eve_return_pct"].abs() >= 0.30]
        gap_acc = ((sig["xu030_eve_return_pct"] > 0) == (sig["next_open_gap_pct"] > 0)).mean() * 100.0
        cls_acc = ((sig["xu030_eve_return_pct"] > 0) == (sig["next_close_ret_pct"] > 0)).mean() * 100.0
        print(
            f"[{label:16s}] n={len(sub):4d} | corr(eve, T+1 open gap)={corr_gap:+.3f} | "
            f"corr(eve, T+1 close)={corr_cls:+.3f} | |eve|>=0.30% (n={len(sig):3d}): "
            f"open-gap sign={gap_acc:.1f}%, close sign={cls_acc:.1f}%"
        )

    # 2. Gate evaluation on live 90-session honest 1D ledger (gold_tertip_walk_forward_backtests)
    df_bt = db.query_df("""
        WITH ordered AS (
            SELECT
                b.symbol,
                b.trade_date AS target_date,
                LAG(b.trade_date) OVER (PARTITION BY b.symbol ORDER BY b.trade_date) AS origin_date,
                b.ml_pred_return_pct,
                b.actual_return_pct,
                b.ml_is_hit
            FROM gold_tertip_walk_forward_backtests b
        )
        SELECT
            o.symbol,
            o.origin_date,
            o.target_date,
            o.ml_pred_return_pct,
            o.actual_return_pct,
            o.ml_is_hit,
            m.xu030_eve_return_pct,
            m.mlb_xu030_eve_net_tl
        FROM ordered o
        JOIN silver_viop_xu030_macro_daily m ON o.origin_date = m.trade_date
        WHERE m.xu030_eve_return_pct IS NOT NULL
    """)
    if not df_bt.empty:
        base_hr = df_bt["ml_is_hit"].mean() * 100.0
        print(f"\nLive 90-session BIST 30 1D Ledger (n={len(df_bt)} calls): Baseline Hit Rate = {base_hr:.2f}%")
        for thr in [0.20, 0.35, 0.50]:
            sig = df_bt[df_bt["xu030_eve_return_pct"].abs() >= thr]
            agree = sig[((sig["ml_pred_return_pct"] >= 0) & (sig["xu030_eve_return_pct"] > 0)) | ((sig["ml_pred_return_pct"] < 0) & (sig["xu030_eve_return_pct"] < 0))]
            conflict = sig[((sig["ml_pred_return_pct"] >= 0) & (sig["xu030_eve_return_pct"] < 0)) | ((sig["ml_pred_return_pct"] < 0) & (sig["xu030_eve_return_pct"] > 0))]
            gated = df_bt[~df_bt.index.isin(conflict.index)]
            print(
                f"  |eve| >= {thr:.2f}% -> Agree (n={len(agree):4d}): {agree['ml_is_hit'].mean()*100:5.2f}% | "
                f"Conflict (n={len(conflict):4d}): {conflict['ml_is_hit'].mean()*100:5.2f}% | "
                f"Skip-Conflict Gated (n={len(gated):4d}): {gated['ml_is_hit'].mean()*100:5.2f}% ({gated['ml_is_hit'].mean()*100 - base_hr:+.2f} pp)"
            )


def main() -> None:
    print("Running Phase 2 Zero-Leakage VIOP Ablation on 6 Focus Stocks x 6 Horizons x 4 Variants...")
    stock_res: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_eval_stock_worker, sym): sym for sym in FOCUS_STOCKS}
        for fut in as_completed(futs):
            out = fut.result()
            stock_res[out["symbol"]] = out["results"]
            print(f"  Completed {out['symbol']}")

    print("\n" + "=" * 95)
    print("EXPERIMENT A: 6-FOCUS-STOCK HONEST MONTHLY RE-CROWNING SCORECARD (90-SESSION TRACK)")
    print("=" * 95)
    print(f"{'Horizon':<8} {'Variant':<12} {'Hit%':>7} {'dHit':>7} {'ConstMax':>9} {'Edge':>8} {'MAE%':>7} {'BeatBoth':>9}")
    print("-" * 95)
    for h in HORIZONS:
        base_hr = np.mean([stock_res[s][h]["baseline"]["hit_rate"] for s in FOCUS_STOCKS])
        for v in VARIANTS:
            hrs = [stock_res[s][h][v]["hit_rate"] for s in FOCUS_STOCKS]
            maes = [stock_res[s][h][v]["mae"] for s in FOCUS_STOCKS]
            ups = [stock_res[s][h][v]["up_rate"] for s in FOCUS_STOCKS]
            dns = [stock_res[s][h][v]["down_rate"] for s in FOCUS_STOCKS]
            beat_both = sum(
                1 for s in FOCUS_STOCKS
                if stock_res[s][h][v]["hit_rate"] > max(stock_res[s][h][v]["up_rate"], stock_res[s][h][v]["down_rate"])
            )
            hr = float(np.mean(hrs))
            cmax = float(max(np.mean(ups), np.mean(dns)))
            edge = hr - cmax
            d_hr = hr - base_hr
            mae = float(np.mean(maes))
            print(f"{h:<8} {v:<12} {hr:6.2f}% {d_hr:+6.2f} {cmax:8.2f}% {edge:+7.2f} {mae:6.2f}% {beat_both:>5}/6")
        print("-" * 95)

    run_evening_gap_study()


if __name__ == "__main__":
    main()
