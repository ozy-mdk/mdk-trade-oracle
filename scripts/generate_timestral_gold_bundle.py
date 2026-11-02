#!/usr/bin/env python
"""Generate the offline Timestral-209M + Policy C Gold Bundle for every stock with a research frame.

Builds `~/data/mdk_oracle/gold_cache/timestral_gold_bundle.json` containing:
- Live T+1 and 3D-30D forecasts (with BIST ±10% circuit-breaker bounded quantile ranges and SNR fusion)
- 90-session audited walk-forward backtest ledgers per stock and horizon
- Automatic PostgreSQL Gold sync payload (`sync_cached_timestral_gold_to_db`)

The API syncs the published bundle to Gold whenever that file changes, so a build writes a candidate file first:
    PYTHONPATH=. .venv/bin/python scripts/generate_timestral_gold_bundle.py              # build candidate, compare
    PYTHONPATH=. .venv/bin/python scripts/generate_timestral_gold_bundle.py --publish    # publish the candidate
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mdk_trading_oracle.core.config import get_settings  # noqa: E402
from mdk_trading_oracle.core.db import PostgresManager  # noqa: E402
from mdk_trading_oracle.data.bronze.news import ensure_news_tables, load_trading_dates  # noqa: E402
from mdk_trading_oracle.data.gold.tertip_forecasts import _direction as t1_dir  # noqa: E402
from mdk_trading_oracle.data.gold.tertip_forecasts import _stance as t1_stance  # noqa: E402
from mdk_trading_oracle.data.gold.tertip_multi_horizon_crowning import _direction as mh_dir  # noqa: E402
from mdk_trading_oracle.data.gold.tertip_multi_horizon_crowning import constant_call_hit_rates  # noqa: E402
from mdk_trading_oracle.data.silver.tertip_ml_forecaster import (  # noqa: E402
    DEADBAND_PCT,
    get_feature_cols_for_mode,
)
from mdk_trading_oracle.data.silver.tertip_multi_horizon_forecaster import (  # noqa: E402
    engineer_multi_horizon_features,
    generate_live_horizon_forecast,
)
from mdk_trading_oracle.models.horizon_crowning import (  # noqa: E402
    LOOKBACKS,
    candidate_configs,
    crown,
    crown_single,
    month_starts,
)
from mdk_trading_oracle.models.news_layer import (  # noqa: E402
    add_selection,
    load_layer_config,
    load_stock_selection_config,
    predict_live,
    raw_stock_signals,
    select_monthly,
    stock_selection_score,
    walk_forward,
)
from mdk_trading_oracle.models.t1_forecast import T1Config, forecast_t1, prepare_feature_frame, t1_labels  # noqa: E402
from mdk_trading_oracle.models.timestral_forecaster import (  # noqa: E402
    GOLD_BUNDLE_PATH,
    HORIZON_DAYS,
    HORIZONS_ALL,
    blend_policy_c_with_timestral,
    check_horizon_hit,
    compute_timestral_horizon_table,
    enrich_risk_profile_with_timestral,
    format_hybrid_champion_name,
    horizon_deadband,
)
from scripts.experiments.experiment_sector_impact_vectors import SECTOR_OF, sector_frames  # noqa: E402
from scripts.experiments.experiment_timestral_news_covariates import build_covariates, load_frame  # noqa: E402
from scripts.experiments.tournament_variants import (  # noqa: E402
    EVENT_COLS,
    MEAN_REVERSION,
    NEWS_VECTOR_SETS,
    REGIME_COLS,
    add_news_vectors,
    build_news_vector_cache,
    production_candidates,
    regime,
)

FRAMES_DIR = Path.home() / "data" / "mdk_oracle" / "experiments" / "feature_importance" / "frames"
STOCKS = sorted(p.stem for p in FRAMES_DIR.glob("*.parquet"))
VARIANTS_DIR = Path.home() / "data" / "mdk_oracle" / "experiments" / "tournament_variants"
EVENT_DIR = Path.home() / "data" / "mdk_oracle" / "00_raw_data" / "event_calendar"
LB_LABEL_OF = {lb: lbl for lbl, lb in LOOKBACKS}
CANDIDATE_PATH = GOLD_BUNDLE_PATH.with_name("timestral_gold_bundle.candidate.json")
LAYER_ROWS_PATH = GOLD_BUNDLE_PATH.with_name("layer_base_rows.parquet")
LAYER_HISTORY_SESSIONS = 300
SELECTION_CAP_MEDIANS = 2.0
FOCUS_GROUP = {"ASELS", "AKBNK", "ISCTR", "GARAN", "YKBNK", "THYAO"}


def with_layer_label(model_label: str) -> str:
    """Gold model columns hold 32 characters."""
    return f"{model_label}+News"


def _add_local_event_features(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    """Add event calendar columns offline from `00_raw_data/event_calendar/`."""
    out = df.copy()
    dates = pd.to_datetime(out["trade_date"]).dt.strftime("%Y-%m-%d").tolist()
    n = len(dates)
    mpc_file = EVENT_DIR / "tcmb_mpc_meetings.csv"
    div_file = EVENT_DIR / "bist_dividends_yfinance.csv"
    mpc_dates = sorted(pd.read_csv(mpc_file)["meeting_date"].astype(str).str[:10].tolist()) if mpc_file.exists() else []
    div_df = pd.read_csv(div_file) if div_file.exists() else pd.DataFrame(columns=["symbol", "ex_date", "gross_dividend_tl"])
    sym_div = div_df[div_df["symbol"] == sym].sort_values("ex_date") if not div_df.empty else pd.DataFrame()
    div_dates = sym_div["ex_date"].astype(str).str[:10].tolist() if not sym_div.empty else []
    div_amts = sym_div["gross_dividend_tl"].to_numpy(float) if not sym_div.empty else np.zeros(0)

    to_next_mpc = np.full(n, 30.0)
    since_last_mpc = np.full(n, 30.0)
    next_sess_mpc = np.zeros(n)
    to_next_div = np.full(n, 60.0)
    div_yield = np.zeros(n)
    close_px = out["close_price"].to_numpy(float)

    for i, d in enumerate(dates):
        future_mpc = [m for m in mpc_dates if m > d]
        past_mpc = [m for m in mpc_dates if m <= d]
        if future_mpc:
            days_f = max(1, int((pd.Timestamp(future_mpc[0]) - pd.Timestamp(d)).days * 5 / 7))
            to_next_mpc[i] = float(min(30, days_f))
            if days_f <= 1:
                next_sess_mpc[i] = 1.0
        if past_mpc:
            days_p = max(0, int((pd.Timestamp(d) - pd.Timestamp(past_mpc[-1])).days * 5 / 7))
            since_last_mpc[i] = float(min(30, days_p))
        for j, dd in enumerate(div_dates):
            if dd > d:
                days_d = max(1, int((pd.Timestamp(dd) - pd.Timestamp(d)).days * 5 / 7))
                if days_d <= 60:
                    to_next_div[i] = float(days_d)
                    if close_px[i] > 0:
                        div_yield[i] = float(div_amts[j] / close_px[i] * 100.0)
                break

    out["feat_evt_mpc_sessions_to_next"] = to_next_mpc
    out["feat_evt_mpc_sessions_since_last"] = since_last_mpc
    out["feat_evt_mpc_next_session"] = next_sess_mpc
    out["feat_evt_mpc_last_change_bps"] = 0.0
    out["feat_evt_div_sessions_to_next"] = to_next_div
    out["feat_evt_div_yield_next_pct"] = div_yield
    out["feat_evt_rebal_sessions_to_next"] = 60.0
    out["feat_evt_rebal_entering"] = 0.0
    out["feat_evt_rebal_leaving"] = 0.0
    return out


def _apply_local_feature_set(df: pd.DataFrame, sym: str, fs: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    if fs in NEWS_VECTOR_SETS:
        out, added = add_news_vectors(df, sym, fs)
        return out, added, []
    if fs == "events":
        return _add_local_event_features(df, sym), list(EVENT_COLS), []
    if fs == "regime_no_sma50":
        out = regime(df)
        drop = ["feat_price_vs_sma50_pct", "feat_price_vs_sma50_pct_x_down"]
        out = out.drop(columns=[c for c in drop if c in out.columns])
        extra = [c for c in REGIME_COLS + [f"{c}_x_down" for c in MEAN_REVERSION if f"{c}_x_down" in out.columns] if c not in drop]
        return out, extra, drop
    return df.copy(), [], []


def load_crown_feature_sets(sym: str) -> dict[str, str]:
    sets = get_settings().load_yaml("agents.yaml").get("crown_feature_sets", {}) or {}
    return sets.get("focus" if sym in FOCUS_GROUP else "other", {}) or {}


def _crown_policy_c_for_symbol(sym: str, dates: list[str]) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Return `(latest_crowns_by_horizon, full_90_session_policy_c_track)` for `sym`."""
    c_ev = pd.read_parquet(VARIANTS_DIR / f"candidates_events_{sym}.parquet")
    c_reg = pd.read_parquet(VARIANTS_DIR / f"candidates_regime_no_sma50_{sym}.parquet")
    pr_path = VARIANTS_DIR / f"candidates_production_{sym}.parquet"
    c_pr = pd.read_parquet(pr_path) if pr_path.exists() else production_candidates(sym)

    # A stock uses a news feature set once its tournament candidates exist.
    news_sets = {h: fs for h, fs in load_crown_feature_sets(sym).items() if (VARIANTS_DIR / f"candidates_{fs}_{sym}.parquet").exists()}
    c_news = {h: pd.read_parquet(VARIANTS_DIR / f"candidates_{fs}_{sym}.parquet") for h, fs in news_sets.items()}
    c_5 = c_news.get("5d", c_reg)
    c_10 = c_news.get("10d", c_reg)
    c_15 = c_news.get("15d", c_pr)
    c_30 = c_news.get("30d", c_pr)

    pool = pd.concat([
        c_ev[c_ev["horizon"].isin(["1d", "3d"])],
        c_5[c_5["horizon"] == "5d"],
        c_10[c_10["horizon"] == "10d"],
        c_15[(c_15["horizon"] == "15d") & (~c_15["config_key"].str.contains("/63/"))],
        c_30[c_30["horizon"] == "30d"],
    ], ignore_index=True)

    cfgs_all = candidate_configs()
    cfg_by_key = {c.key: c for c in cfgs_all}
    months = [m for m in month_starts(pd.Series(dates), dates[0]) if m >= dates[max(0, len(dates) - LAYER_HISTORY_SESSIONS)]]

    track_parts = []
    latest_crowns: dict[str, dict[str, Any]] = {}
    for i, m in enumerate(months):
        end = months[i + 1] if i + 1 < len(months) else "9999-12-31"
        # Crown 1D on events
        c1 = crown_single(c_ev, m, "1d", configs=cfgs_all, eval_sessions=90)
        # Crown 3D-15D family-first on pool, and 30D on production
        # For each horizon in pool, pick best candidate in crowned family
        champs_ev = crown(c_ev[c_ev["horizon"] != "1d"], m, configs=cfgs_all, eval_sessions=90) or {}
        champs_5 = crown(c_5[c_5["horizon"] != "1d"], m, configs=cfgs_all, eval_sessions=90) or {}
        champs_10 = crown(c_10[c_10["horizon"] != "1d"], m, configs=cfgs_all, eval_sessions=90) or {}
        cfgs_no63 = [c for c in cfgs_all if c.lookback != 63]
        champs_no63 = crown(c_15[c_15["horizon"] != "1d"], m, configs=cfgs_no63, eval_sessions=90) or {}
        champs_30 = crown(c_30[c_30["horizon"] != "1d"], m, configs=cfgs_all, eval_sessions=90) or {}

        chosen: dict[str, dict[str, Any]] = {}
        if c1:
            chosen["1d"] = {**c1, "feature_set": "events", "crown_date": m}
        if "3d" in champs_ev:
            chosen["3d"] = {**champs_ev["3d"], "feature_set": "events", "crown_date": m}
        if "5d" in champs_5:
            chosen["5d"] = {**champs_5["5d"], "feature_set": news_sets.get("5d", "regime_no_sma50"), "crown_date": m}
        if "10d" in champs_10:
            chosen["10d"] = {**champs_10["10d"], "feature_set": news_sets.get("10d", "regime_no_sma50"), "crown_date": m}
        if "15d" in champs_no63:
            chosen["15d"] = {**champs_no63["15d"], "feature_set": news_sets.get("15d", "production"), "crown_date": m}
        if "30d" in champs_30:
            chosen["30d"] = {**champs_30["30d"], "feature_set": news_sets.get("30d", "production"), "crown_date": m}

        for h, ch in chosen.items():
            latest_crowns[h] = ch
            ckey = ch["config"].key
            sel = pool[(pool["horizon"] == h) & (pool["config_key"] == ckey) & (pool["trade_date"] >= m) & (pool["trade_date"] < end)]
            if not sel.empty:
                c_obj = cfg_by_key[ckey]
                track_parts.append(
                    sel.assign(
                        crown_date=m,
                        model=c_obj.model,
                        lookback=c_obj.lookback,
                        lookback_label=c_obj.lookback_label,
                        feature_mode=c_obj.feature_mode,
                        feature_set=ch["feature_set"],
                    )
                )

    full_track = pd.concat(track_parts, ignore_index=True)
    return latest_crowns, full_track


def _gate_mode(modes: Any, sym: str, h: str) -> str | None:
    if isinstance(modes, dict):
        group = modes["focus" if sym in FOCUS_GROUP else "other"]
        return group.get(h, group.get("default"))
    return modes


def _blend(polc_pred: float, ts_row: dict[str, Any], sym: str, h: str, gate_mode: Any) -> tuple[float, float]:
    p_sized, p_raw = blend_policy_c_with_timestral(
        polc_pred,
        ts_row["pred_med"],
        ts_row["q25"],
        ts_row["q75"],
        h,
        bist30_med=ts_row.get("bist30_med"),
        bist30_ret_1d=ts_row.get("bist30_ret_1d"),
        days_since_neg_shock=ts_row.get("days_since_neg_shock"),
        days_since_pos_shock=ts_row.get("days_since_pos_shock"),
        bist30_vs_sma50=ts_row.get("bist30_vs_sma50"),
        bist30_ret_20d=ts_row.get("bist30_ret_20d"),
        ts_row=ts_row,
        gate_mode=_gate_mode(gate_mode, sym, h),
    )
    return float(p_sized), float(p_raw)


def _prepare_symbol(sym: str, gate_mode: Any) -> dict[str, Any]:
    df = pd.read_parquet(FRAMES_DIR / f"{sym}.parquet").sort_values("trade_date").reset_index(drop=True)
    dates = [str(d)[:10] for d in df["trade_date"].tolist()]
    latest_crowns, polc_track = _crown_policy_c_for_symbol(sym, dates)
    # The layer trains on these rows, so Timestral must cover all of them; a raw Policy C value has a different scale.
    ts_df = compute_timestral_horizon_table(sym, df, horizons=HORIZONS_ALL, min_origin_idx=len(df) - LAYER_HISTORY_SESSIONS)
    ts_map = {(str(r["horizon"]), str(r["trade_date"])[:10]): r for r in ts_df.to_dict("records")}
    base_rows = []
    for r in polc_track.itertuples(index=False):
        td = str(r.trade_date)[:10]
        ts_row = ts_map.get((r.horizon, td))
        pred = _blend(float(r.pred), ts_row, sym, r.horizon, gate_mode)[0] if ts_row is not None else float(r.pred)
        base_rows.append({"symbol": sym, "horizon": r.horizon, "trade_date": td, "target_date_end": str(r.target_date_end)[:10], "pred": pred, "actual": float(r.actual), "has_timestral": ts_row is not None})
    missing = sum(1 for r in polc_track.itertuples(index=False) if (r.horizon, str(r.trade_date)[:10]) not in ts_map)
    if missing:
        print(f"[{sym}] {missing} track rows have no Timestral forecast", flush=True)
    return {"df": df, "dates": dates, "latest_crowns": latest_crowns, "polc_track": polc_track, "ts_map": ts_map, "base_rows": base_rows}


def _build_selection(prepared: dict[str, dict[str, Any]]) -> tuple[dict[tuple[str, str, str], float], dict[tuple[str, str, str], float], dict[str, float]]:
    """Per (stock, horizon, session): the selection score and the amount it adds. Per horizon: the size cap."""
    weights = get_settings().load_yaml("agents.yaml").get("stock_selection_weights", {})
    signals = pd.concat(
        [raw_stock_signals(ctx["df"]).assign(symbol=sym, trade_date=ctx["dates"]) for sym, ctx in prepared.items()], ignore_index=True
    )
    db = PostgresManager()
    frames = sector_frames(db, load_trading_dates(db), verbose=False)
    for name, column in (("domestic_ewm5", "sector_domestic_ewm5"), ("intl_surprise", "sector_intl_surprise")):
        long = frames[name].rename_axis("trade_date").reset_index().melt("trade_date", var_name="sector", value_name=column)
        signals = signals.assign(sector=signals["symbol"].map(SECTOR_OF)).merge(long, on=["trade_date", "sector"], how="left").drop(columns="sector")
    extras = get_settings().load_yaml("agents.yaml").get("sector_news_selection", {})
    rows = pd.DataFrame([r for ctx in prepared.values() for r in ctx["base_rows"]])
    scores: dict[tuple[str, str, str], float] = {}
    adds: dict[tuple[str, str, str], float] = {}
    caps: dict[str, float] = {}
    for h, spec in load_stock_selection_config().items():
        score = stock_selection_score(signals, spec)
        scale = float(rows.loc[rows["horizon"] == h, "pred"].abs().median())
        caps[h] = SELECTION_CAP_MEDIANS * scale
        for sym, td, value in zip(signals["symbol"], signals["trade_date"], score):
            scores[(sym, h, td)] = float(value)
            group = "focus" if sym in FOCUS_GROUP else "other"
            adds[(sym, h, td)] = float(weights.get(group, {}).get(h, 0.0)) * scale * float(value)
        if h in extras:
            extra = stock_selection_score(signals, {extras[h]["signal"]: int(extras[h]["sign"])})
            for sym, td, value in zip(signals["symbol"], signals["trade_date"], extra):
                if sym not in FOCUS_GROUP:
                    adds[(sym, h, td)] += float(extras[h]["weight"]) * scale * float(value)
    return scores, adds, caps


def _build_layer(prepared: dict[str, dict[str, Any]], cfg: dict[str, Any], scores: dict[tuple[str, str, str], float]) -> tuple[dict[tuple[str, str, str], tuple[float, bool]], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Walk the news layer forward. Returns per-row predictions, per-horizon training rows, and each stock's vectors."""
    if not cfg.get("enabled"):
        return {}, {}, {}
    db = PostgresManager()
    ensure_news_tables(db)
    trading_dates = load_trading_dates(db)
    events = pd.read_csv(Path(__file__).parents[1] / "config" / "political_events.csv", dtype=str, keep_default_na=False)
    vectors = {
        sym: build_covariates(db, trading_dates, sym, load_frame(sym), events).drop(columns="__zeros__").rename_axis("trade_date").reset_index().assign(symbol=sym)
        for sym in prepared
    }
    rows = pd.DataFrame([r for ctx in prepared.values() for r in ctx["base_rows"]]).merge(pd.concat(vectors.values(), ignore_index=True), on=["symbol", "trade_date"], how="left")
    layer_preds: dict[tuple[str, str, str], tuple[float, bool]] = {}
    training: dict[Any, pd.DataFrame] = {}
    rows = rows[rows["has_timestral"]].assign(group=lambda x: x["symbol"].isin(FOCUS_GROUP))
    rows["selection_score"] = [scores.get((s, h, d), 0.0) for s, h, d in zip(rows["symbol"], rows["horizon"], rows["trade_date"])]
    rows.to_parquet(LAYER_ROWS_PATH, index=False)  # Research on better layers starts from the production base.
    for h, spec in cfg.get("horizons", {}).items():
        # Stocks with very different forecasts do not share a layer, because it would learn the mix.
        # A signal can apply to all stocks with one shared effect, when it helps both groups.
        h_rows = rows[rows["horizon"] == h]
        if spec.get("shared_across_stocks"):
            training[(True, h)] = training[(False, h)] = h_rows
            weight = float(get_settings().load_yaml("agents.yaml").get("stock_selection_weights", {}).get(f"{h}_on_layer", 0.0))
            walked = walk_forward(h_rows, list(spec["columns"]), float(cfg["penalty"]), spec.get("shape"), horizon_deadband(h), weight)
            for r in walked.itertuples(index=False):
                layer_preds[(r.symbol, h, r.trade_date)] = (float(r.layer_pred), bool(r.layer_active))
            continue
        for group, g_rows in h_rows.groupby("group"):
            training[(bool(group), h)] = g_rows
            walked = walk_forward(g_rows, list(spec["columns"]), float(cfg["penalty"]), spec.get("shape"), horizon_deadband(h))
            # `size` keeps direction, so it needs no selection. The focus stocks do better with `direction` always on.
            if spec.get("shape") == "direction" and not group:
                chosen = select_monthly(walked, check_horizon_hit)
            else:
                chosen = walked.assign(final_pred=walked["layer_pred"], use_layer=walked["layer_active"])
            for r in chosen.itertuples(index=False):
                layer_preds[(r.symbol, h, r.trade_date)] = (float(r.final_pred), bool(r.use_layer))
    return layer_preds, training, {s: v.set_index("trade_date") for s, v in vectors.items()}


def _report_layer(prepared: dict[str, dict[str, Any]], layer_preds: dict[tuple[str, str, str], tuple[float, bool]]) -> None:
    """Grade the layer on the production base, on the displayed 90 sessions and on rows realized before them."""
    rows = pd.DataFrame([r for ctx in prepared.values() for r in ctx["base_rows"]])
    rows = rows.assign(
        layer=[layer_preds.get((s, h, d), (p, False))[0] for s, h, d, p in zip(rows["symbol"], rows["horizon"], rows["trade_date"], rows["pred"])],
        active=[layer_preds.get((s, h, d), (p, False))[1] for s, h, d, p in zip(rows["symbol"], rows["horizon"], rows["trade_date"], rows["pred"])],
    )
    rows["base_hit"] = [check_horizon_hit(p, a, h) for p, a, h in zip(rows["pred"], rows["actual"], rows["horizon"])]
    rows["layer_hit"] = [check_horizon_hit(p, a, h) for p, a, h in zip(rows["layer"], rows["actual"], rows["horizon"])]
    print(f"{'horizon':<8}{'split':<10}{'n':>6}{'active':>8}{'base':>8}{'layer':>8}{'gain':>8}{'UP':>7}{'DOWN':>7}{'wins/losses':>14}")
    for h in HORIZONS_ALL:
        g = rows[rows["horizon"] == h].sort_values("trade_date")
        last = g.groupby("symbol").tail(90)
        start = last.groupby("symbol")["trade_date"].min()
        pre = g[g["target_date_end"] < g["symbol"].map(start)]
        for name, part in (("LAST-90", last), ("PRE-90", pre)):
            if part.empty:
                continue
            up, down = constant_call_hit_rates(part["actual"].to_numpy(float), HORIZON_DAYS[h])
            wins = int((part["layer_hit"] & ~part["base_hit"]).sum())
            losses = int((part["base_hit"] & ~part["layer_hit"]).sum())
            print(
                f"{h:<8}{name:<10}{len(part):>6}{part['active'].mean() * 100:>7.0f}%{part['base_hit'].mean() * 100:>8.1f}{part['layer_hit'].mean() * 100:>8.1f}"
                f"{(part['layer_hit'].mean() - part['base_hit'].mean()) * 100:>+8.2f}{up:>7.1f}{down:>7.1f}{f'{wins}/{losses}':>14}",
                flush=True,
            )


def build_bundle() -> None:
    GOLD_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {"symbols": {}}
    layer_cfg = load_layer_config()
    gate_mode = layer_cfg.get("base_gate_mode") if layer_cfg.get("enabled") else None
    layer_spec = layer_cfg.get("horizons", {}) if layer_cfg.get("enabled") else {}
    build_news_vector_cache(STOCKS)
    prepared = {sym: _prepare_symbol(sym, gate_mode) for sym in STOCKS}
    selection_scores, selection_adds, selection_caps = _build_selection(prepared)
    # 1D applies selection on the layer's estimate; the other horizons build it into the base forecast.
    for ctx in prepared.values():
        for r in ctx["base_rows"]:
            r["pred"] = add_selection(r["pred"], selection_adds.get((r["symbol"], r["horizon"], r["trade_date"]), 0.0), selection_caps.get(r["horizon"], 0.0))
    layer_preds, layer_training, layer_vectors = _build_layer(prepared, layer_cfg, selection_scores)
    _report_layer(prepared, layer_preds)

    for sym in STOCKS:
        ctx = prepared[sym]
        df = ctx["df"]
        dates = ctx["dates"]
        next_date = dict(zip(dates[:-1], dates[1:]))
        price_by_date = dict(zip(dates, df["close_price"].to_numpy(float)))
        as_of_date = dates[-1]
        current_price = round(float(df["close_price"].iloc[-1]), 2)

        latest_crowns, polc_track, ts_map = ctx["latest_crowns"], ctx["polc_track"], ctx["ts_map"]

        feat_all, _ = engineer_multi_horizon_features(df.copy(), feature_mode="FIFO_PLUS_YTD")

        horizons_out: dict[str, Any] = {}
        t1_daily_fc: dict[str, Any] | None = None
        t1_bt_rows: list[dict[str, Any]] = []

        for h in HORIZONS_ALL:
            n_days = HORIZON_DAYS[h]
            ch = latest_crowns[h]
            c_obj = ch["config"]
            fs = ch["feature_set"]
            crown_date = ch["crown_date"]

            h_track = polc_track[polc_track["horizon"] == h].sort_values("trade_date").iloc[-90:]
            ledger: list[dict[str, Any]] = []
            for r in h_track.itertuples(index=False):
                td = str(r.trade_date)[:10]
                t_end = str(r.target_date_end)[:10]
                curr_px = round(float(price_by_date.get(td, current_price)), 2)
                act_ret = round(float(r.actual), 2)
                polc_pred = float(r.pred)
                ts_row = ts_map.get((h, td))
                if ts_row is not None:
                    p_sized, _ = _blend(polc_pred, ts_row, sym, h, gate_mode)
                    p_selected = add_selection(float(p_sized), selection_adds.get((sym, h, td), 0.0), selection_caps.get(h, 0.0))
                    pred_ret = round(p_selected, 2)
                    hit_val = check_horizon_hit(p_selected, act_ret, h)
                else:
                    pred_ret = round(polc_pred, 2)
                    hit_val = bool(r.is_hit)
                base_pred = pred_ret
                base_hit = hit_val
                champ_name = format_hybrid_champion_name(r.model, h)
                layered = layer_preds.get((sym, h, td))
                if layered is not None and layered[1]:
                    pred_ret = round(layered[0], 2)
                    hit_val = check_horizon_hit(layered[0], act_ret, h)
                    champ_name = with_layer_label(champ_name)
                err_val = round(abs(pred_ret - act_ret), 2)
                dir_fn = (lambda x: "BUY" if x > DEADBAND_PCT else ("SELL" if x < -DEADBAND_PCT else "NEUTRAL")) if h == "1d" else (lambda x: mh_dir(x, n_days))

                ledger.append({
                    "trade_date": td,
                    "target_date_start": next_date.get(td, td),
                    "target_date_end": t_end,
                    "current_price": curr_px,
                    "actual_avg_price": round(curr_px * (1.0 + act_ret / 100.0), 2),
                    "actual_return_pct": act_ret,
                    "pred_avg_price": round(curr_px * (1.0 + pred_ret / 100.0), 2),
                    "pred_return_pct": pred_ret,
                    "base_pred_return_pct": base_pred,
                    "base_is_hit": base_hit,
                    "pred_direction": dir_fn(pred_ret),
                    "actual_direction": dir_fn(act_ret),
                    "err_pct": err_val,
                    "is_hit": hit_val,
                    "is_pending": False,
                    "champion_model": champ_name,
                    "feature_mode": r.feature_mode,
                    "crown_date": r.crown_date,
                    "actual_training_sessions": int(r.lookback),
                    "target_lookback_sessions": int(r.lookback),
                    "actual_training_months": round(int(r.lookback) / 21.0, 1),
                    "data_sufficiency_status": "FULL",
                })
                if h == "1d":
                    t1_bt_rows.append({
                        "symbol": sym,
                        "trade_date": t_end,
                        "ml_pred_price": round(curr_px * (1.0 + pred_ret / 100.0), 2),
                        "ml_pred_return_pct": pred_ret,
                        "ml_direction": t1_dir(pred_ret),
                        "ml_err_pct": err_val,
                        "ml_is_hit": hit_val,
                        "winner": "TERTIP_ML_CHALLENGER" if hit_val else "PROPHET_BASE",
                        "ml_champion_type": champ_name,
                    })

            # Compute live forecast at `as_of_date`
            ts_live = ts_map.get((h, as_of_date))
            if h == "1d":
                src, extra, drop = _apply_local_feature_set(df, sym, fs)
                f_cols = [c for c in get_feature_cols_for_mode(c_obj.feature_mode) if c not in drop] + extra
                frame = prepare_feature_frame(src, f_cols)
                fc_1d = forecast_t1(frame, len(frame) - 1, T1Config(c_obj.model, c_obj.lookback, c_obj.feature_mode), f_cols, t1_labels(frame))
                polc_live_ret = float(fc_1d["model_return_pct"]) if fc_1d else 0.0
                live_base: dict[str, Any] = {
                    "actual_training_sessions": int(fc_1d["n_train"]) if fc_1d else c_obj.lookback,
                    "data_sufficiency_status": fc_1d["data_sufficiency_status"] if fc_1d else "FULL",
                    "risk_profile": {},
                }
            else:
                live_frame = _apply_local_feature_set(feat_all, sym, fs)[0]
                live_base = generate_live_horizon_forecast(
                    live_frame.copy(), h, champion_model=c_obj.model, train_lookback_sessions=c_obj.lookback, feature_mode=c_obj.feature_mode
                )
                polc_live_ret = float(live_base.get("expected_return_pct", 0.0))

            if ts_live is not None:
                p_sized_live, _ = _blend(polc_live_ret, ts_live, sym, h, gate_mode)
                p_sized_live = add_selection(p_sized_live, selection_adds.get((sym, h, as_of_date), 0.0), selection_caps.get(h, 0.0))
                layer_rows = layer_training.get((sym in FOCUS_GROUP, h))
                in_month = [v for k, v in layer_preds.items() if k[0] == sym and k[1] == h and k[2][:7] == as_of_date[:7]]
                if layer_rows is not None and as_of_date in layer_vectors[sym].index and in_month and in_month[-1][1]:
                    live_row = layer_vectors[sym].loc[[as_of_date]].assign(pred=p_sized_live, selection_score=selection_scores.get((sym, h, as_of_date), 0.0))
                    p_sized_live = float(predict_live(layer_rows, live_row, list(layer_spec[h]["columns"]), float(layer_cfg["penalty"]), as_of_date, layer_spec[h].get("shape"), horizon_deadband(h), float(get_settings().load_yaml("agents.yaml").get("stock_selection_weights", {}).get(f"{h}_on_layer", 0.0)))[0])
                pred_live = round(float(p_sized_live), 2)
                p_low = round(current_price * (1.0 + float(ts_live["q05"]) / 100.0), 2)
                p_high = round(current_price * (1.0 + float(ts_live["q95"]) / 100.0), 2)
                rp = enrich_risk_profile_with_timestral(
                    live_base.get("risk_profile"), ts_live, polc_live_ret, current_price, horizon_days=n_days, target_return_pct=pred_live
                )
            else:
                pred_live = round(polc_live_ret, 2)
                p_low = round(current_price * 0.96, 2)
                p_high = round(current_price * 1.04, 2)
                rp = live_base.get("risk_profile") or {}

            t_price = round(current_price * (1.0 + pred_live / 100.0), 2)
            db_h = horizon_deadband(h)
            swing_stance = "BULLISH" if pred_live > db_h else ("BEARISH" if pred_live < -db_h else "NEUTRAL")
            stance_1d, playbook_1d = t1_stance(pred_live)
            crowned_model_label = format_hybrid_champion_name(c_obj.model, h)
            if any(v[1] for k, v in layer_preds.items() if k[0] == sym and k[1] == h and k[2][:7] == as_of_date[:7]):
                crowned_model_label = with_layer_label(crowned_model_label)

            hits = sum(1 for row in ledger if row["is_hit"])
            total = len(ledger)
            hit_rate = round(hits / max(1, total) * 100.0, 1)
            mae = round(float(np.mean([row["err_pct"] for row in ledger])), 2) if ledger else 0.0
            up_r, down_r = constant_call_hit_rates(np.array([row["actual_return_pct"] for row in ledger]), n_days)

            horizons_out[h] = {
                "meta": {
                    "horizon": h,
                    "horizon_days": n_days,
                    "crowned_model": crowned_model_label,
                    "crowned_horizon": c_obj.lookback_label,
                    "crowned_on": crown_date,
                    "hits": hits,
                    "total_evals": total,
                    "hit_rate_pct": hit_rate,
                    "mae_pct": mae,
                    "training_lookback_sessions": c_obj.lookback,
                    "feature_mode": c_obj.feature_mode,
                    "always_up_hit_rate_pct": up_r,
                    "always_down_hit_rate_pct": down_r,
                    "news_layer_signal": layer_spec.get(h, {}).get("signal"),
                    "base_hit_rate_pct": round(sum(1 for row in ledger if row["base_is_hit"]) / max(1, total) * 100.0, 1),
                },
                "live_forecast": {
                    "target_price": t_price,
                    "expected_return_pct": pred_live,
                    "price_low": p_low,
                    "price_high": p_high,
                    "stance": swing_stance,
                    "conviction": stance_1d if h == "1d" else (live_base.get("conviction") or swing_stance),
                    "playbook": playbook_1d.replace(" ", "_") if h == "1d" else (live_base.get("playbook") or "MOMENTUM_EXPANSION"),
                    "actual_training_sessions": int(live_base.get("actual_training_sessions", c_obj.lookback)),
                    "data_sufficiency_status": live_base.get("data_sufficiency_status", "FULL"),
                    "risk_profile": rp,
                },
                "backtest_ledger": ledger,
            }

            if h == "1d":
                t1_daily_fc = {
                    "symbol": sym,
                    "as_of_date": as_of_date,
                    "current_price": current_price,
                    "target_price": t_price,
                    "expected_return_pct": pred_live,
                    "price_low": p_low,
                    "price_high": p_high,
                    "stance": stance_1d,
                    "conviction": stance_1d,
                    "playbook": playbook_1d,
                    "ml_champion_type": crowned_model_label,
                    "champion_dir_hits": hits,
                    "champion_dir_hit_rate_pct": hit_rate,
                    "champion_mae_pct": mae,
                    "prophet_target_price": current_price,
                    "prophet_expected_return_pct": 0.0,
                    "training_lookback_sessions": c_obj.lookback,
                    "crowned_horizon": c_obj.lookback_label,
                    "actual_training_sessions": int(live_base.get("actual_training_sessions", c_obj.lookback)),
                    "data_sufficiency_status": "FULL",
                    "feature_mode": c_obj.feature_mode,
                    "risk_profile": json.dumps(rp),
                    "crowned_on": crown_date,
                }

        bundle["symbols"][sym] = {
            "as_of_date": as_of_date,
            "current_price": current_price,
            "horizons": horizons_out,
            "t1_daily_forecast": t1_daily_fc,
            "t1_backtest_rows": t1_bt_rows,
        }
        print(
            f"[{sym}] ({as_of_date}, ₺{current_price:.2f}) -> "
            + " | ".join(
                f"{h.upper()}: {horizons_out[h]['live_forecast']['expected_return_pct']:+.2f}% "
                f"({horizons_out[h]['meta']['crowned_model']}, {horizons_out[h]['meta']['hit_rate_pct']:.1f}% hit, MAE {horizons_out[h]['meta']['mae_pct']:.2f}%)"
                for h in HORIZONS_ALL
            ),
            flush=True,
        )

    CANDIDATE_PATH.write_text(json.dumps(bundle, indent=2))
    print(f"\nSaved candidate bundle to {CANDIDATE_PATH}", flush=True)


def _hit_table(path: Path) -> dict[str, dict[str, Any]]:
    bundle = json.loads(path.read_text())
    out: dict[str, dict[str, Any]] = {}
    for h in HORIZONS_ALL:
        rows = [r for s in bundle["symbols"].values() for r in s["horizons"].get(h, {}).get("backtest_ledger", [])]
        up, down = constant_call_hit_rates(np.array([r["actual_return_pct"] for r in rows]), HORIZON_DAYS[h])
        out[h] = {
            "n": len(rows),
            "hit": float(np.mean([r["is_hit"] for r in rows]) * 100.0),
            "base": float(np.mean([r.get("base_is_hit", r["is_hit"]) for r in rows]) * 100.0),
            "mae": float(np.mean([r["err_pct"] for r in rows])),
            "up": float(up),
            "down": float(down),
            "range": (min(r["trade_date"] for r in rows), max(r["trade_date"] for r in rows)),
        }
    return out


def compare_with_published() -> None:
    new = _hit_table(CANDIDATE_PATH)
    old = _hit_table(GOLD_BUNDLE_PATH)
    print("Published covers the stocks in the current bundle; candidate covers all stocks in it.")
    print(f"{'horizon':<8}{'n':>5}{'published':>11}{'no layer':>10}{'candidate':>11}{'always-UP':>11}{'always-DOWN':>13}{'MAE old':>9}{'MAE new':>9}")
    for h in HORIZONS_ALL:
        n, o = new[h], old[h]
        print(f"{h:<8}{n['n']:>5}{o['hit']:>11.1f}{n['base']:>10.1f}{n['hit']:>11.1f}{n['up']:>11.1f}{n['down']:>13.1f}{o['mae']:>9.2f}{n['mae']:>9.2f}   {n['range'][0]} to {n['range'][1]}")


def publish_candidate() -> None:
    """Replace the published bundle in one step; the API syncs it to Gold on its next forecast request."""
    bundle = json.loads(CANDIDATE_PATH.read_text())
    # These stock groups and horizons score better in what is already live, and sync leaves omitted horizons alone.
    for group, horizon in load_layer_config().get("keep_live", []):
        for sym, sym_data in bundle["symbols"].items():
            if (sym in FOCUS_GROUP) == (group == "focus"):
                sym_data["horizons"].pop(horizon, None)
    too_long = {r["champion_model"] for s in bundle["symbols"].values() for d in s["horizons"].values() for r in d["backtest_ledger"] if len(r["champion_model"]) > 32}
    if too_long:
        raise ValueError(f"Model labels exceed the 32-character gold column, so the sync would fail: {sorted(too_long)}")
    db = PostgresManager()
    ensure_news_tables(db)
    rows = [
        (sym, h, r["trade_date"], data["meta"]["news_layer_signal"], r["actual_return_pct"], r["base_pred_return_pct"], r["pred_return_pct"], bool(r["base_is_hit"]), bool(r["is_hit"]))
        for sym, sym_data in bundle["symbols"].items()
        for h, data in sym_data["horizons"].items()
        if data["meta"].get("news_layer_signal")
        for r in data["backtest_ledger"]
    ]
    conn = db.get_connection()
    with conn.cursor() as cur:
        cur.execute("TRUNCATE gold_agentic_layer_audit")
        cur.executemany(
            """
            INSERT INTO gold_agentic_layer_audit (symbol, horizon, trade_date, signal, actual_return_pct, base_return_pct, layer_return_pct, hit_base, hit_layer)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            rows,
        )
    GOLD_BUNDLE_PATH.write_text(json.dumps(bundle, indent=2))
    CANDIDATE_PATH.unlink()
    print(f"Published {GOLD_BUNDLE_PATH}; {len(rows)} layer audit rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--publish", action="store_true", help="Publish the existing candidate instead of building one")
    args = ap.parse_args()
    if args.publish:
        publish_candidate()
    else:
        build_bundle()
        compare_with_published()
