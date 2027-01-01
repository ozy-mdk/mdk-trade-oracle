"""FastAPI Backend Serving Layer for MDK Trading Oracle & React Frontend.

Provides ultra-low latency REST endpoints and WebSocket streams for:
- TradingView Lightweight Charts (1m, 5m, 1d OHLCV Candlesticks + Synthetic XU030)
- Market Summary & 5 Core Trader KPIs (Turnover, Net Flow, Realized PnL, Open Lots, Bias Badge)
- Institutional FIFO Tertip Inventory, Open Lots & Realized PnL Ledgers
- Live Gold Predictive Forecasts, Credible Intervals & Playbook Signals
"""

import math
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.core.logger import get_logger
from mdk_trading_oracle.data.silver.tertip_analytics import (
    INSTITUTIONAL_BUNDLES,
    get_bist30_ytd_pnl_overview,
    get_stock_ytd_pnl_analytics,
    get_tertip_horizons_analysis,
    get_tertip_timeseries_chart,
)
from mdk_trading_oracle.data.silver.tertip_ml_forecaster import get_tertip_ml_forecast

logger = get_logger("mdk_oracle.api")


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return default


def _safe_opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return None


def _safe_opt_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else int(f)
    except (ValueError, TypeError):
        return None

app = FastAPI(
    title="MDK Trading Oracle API",
    description="High-performance financial market data & institutional order flow analytics",
    version="1.0.0",
)

# Enable CORS for React frontend (Vite on localhost:5173, 3000, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = PostgresManager()


# ── Response Schemas ──────────────────────────────────────────────────────────

class CandleBar(BaseModel):
    time: int  # Unix timestamp in seconds for TradingView Lightweight Charts
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover_tl: float
    trade_count: int
    bofa_net_flow_tl: float


class InstrumentItem(BaseModel):
    symbol: str
    name: str
    sector: str
    index_name: str


class BrokerItem(BaseModel):
    broker_id: str
    broker_name: str
    category: str
    is_primary_target: bool


class DateRangeResponse(BaseModel):
    min_date: str
    max_date: str
    latest_date: str


class MarketSummaryResponse(BaseModel):
    symbol: str
    broker_id: str
    trade_date: str
    close_price: float
    daily_return_pct: float
    total_turnover_tl: float
    broker_buy_turnover_tl: float
    broker_sell_turnover_tl: float
    broker_net_flow_tl: float
    broker_share_pct: float
    matched_volume: float
    intraday_realized_pnl_tl: float
    carry_fifo_realized_pnl_tl: float
    daily_realized_pnl_tl: float
    cumulative_realized_pnl_tl: float
    open_stock_quantity: float
    fifo_avg_cost: float
    market_value_tl: float
    unrealized_pnl_tl: float
    bias_badge: str


class TertipPosition(BaseModel):
    symbol: str
    symbol_name: str
    sector: str
    open_stock_quantity: float
    fifo_avg_cost: float
    market_close_price: float
    market_value_tl: float
    unrealized_pnl_tl: float
    unrealized_pnl_pct: float
    daily_realized_pnl_tl: float
    cumulative_realized_pnl_tl: float
    position_side: str


class TertipPortfolioResponse(BaseModel):
    broker_id: str
    trade_date: str
    total_market_value_tl: float
    total_unrealized_pnl_tl: float
    total_daily_realized_pnl_tl: float
    total_cumulative_realized_pnl_tl: float
    positions: List[TertipPosition]


class TertipLotItem(BaseModel):
    lot_id: str
    symbol: str
    direction: str
    open_date: str
    remaining_quantity: float
    unit_cost: float
    remaining_value_tl: float
    days_held: int


class TertipHistoryPoint(BaseModel):
    trade_date: str
    daily_realized_pnl_tl: float
    intraday_pnl_tl: float
    carry_pnl_tl: float
    net_flow_tl: float
    mtm_valuation_tl: float
    cumulative_realized_pnl_tl: float


class TertipDiagnostic(BaseModel):
    diagnostic_badge: str
    badge_color: str
    conviction_pct: int
    headline: str
    rationale: str


class HorizonRealization12M(BaseModel):
    active_stance: str
    total_occurrences: int
    realized_count: int
    opposite_count: int
    neutral_count: int
    realized_pct: float
    opposite_pct: float
    neutral_pct: float
    next_day_buy_count: int = 0
    next_day_sell_count: int = 0
    next_day_buy_pct: float = 0.0
    next_day_sell_pct: float = 0.0
    avg_next_day_flow_tl: float = 0.0
    price_up_count: int = 0
    price_down_count: int = 0
    price_up_pct: float = 0.0


class TertipHorizonItem(BaseModel):
    code: str
    label: str
    lookback_days: int
    cum_net_flow_tl: float
    cum_net_shares: float
    ewma_inventory_qty: float
    ewma_unit_cost: float
    cost_spread_pct: float
    saturation_pct: float
    stance: str
    description: str
    realization_12m: Optional[HorizonRealization12M] = None


class TertipHorizonsResponse(BaseModel):
    symbol: str
    broker_id: str
    trade_date: str
    market_close_price: float
    day_net_flow_tl: float
    day_buy_turnover_tl: float
    day_sell_turnover_tl: float
    open_stock_quantity: float
    market_value_tl: float
    fifo_avg_cost: float
    unrealized_pnl_tl: float
    unrealized_pnl_pct: float
    matched_volume_pct: float
    global_saturation_pct: float
    ribbon_status: str
    diagnostic: TertipDiagnostic
    horizons: List[TertipHorizonItem]
    fifo_realization_12m: Optional[HorizonRealization12M] = None
    confluence_realization_12m: Optional[HorizonRealization12M] = None


class PillarMatrixItem(BaseModel):
    pillar: str
    name: str
    desc: str
    stance: str
    realized_pct: float
    opposite_pct: float
    expected_action: str
    expected_flow_tl: float
    turnover_share_pct: float
    price_up_pct: float


class WalkForwardLedgerItem(BaseModel):
    date: str
    actual_price: float
    actual_return_pct: float
    ml_pred_price: float
    ml_pred_return_pct: float = 0.0
    ml_direction: str = "FLAT"
    ml_err_pct: float
    ml_is_hit: bool
    confluence_pred_price: Optional[float] = None
    confluence_pred_return_pct: Optional[float] = 0.0
    confluence_direction: Optional[str] = "FLAT"
    confluence_err_pct: Optional[float] = None
    confluence_is_hit: Optional[bool] = None
    convex_weight_ml: Optional[float] = None
    convex_weight_prophet: Optional[float] = None
    prophet_pred_price: float
    prophet_pred_return_pct: float = 0.0
    prophet_direction: str = "FLAT"
    prophet_err_pct: float
    prophet_is_hit: bool
    winner: str
    is_shock_day: Optional[bool] = False
    shock_type: Optional[str] = "NONE"
    days_since_pos_shock: Optional[int] = None
    days_since_neg_shock: Optional[int] = None
    bist30_ret_pct: Optional[float] = 0.0
    mlb_action: str
    mlb_flow_tl: float
    mlb_buy_tl: Optional[float] = 0.0
    mlb_sell_tl: Optional[float] = 0.0
    mlb_pnl_tl: Optional[float] = 0.0
    big5_action: str
    big5_flow_tl: float
    big5_buy_tl: Optional[float] = 0.0
    big5_sell_tl: Optional[float] = 0.0
    big5_pnl_tl: Optional[float] = 0.0
    kamu_action: str
    kamu_flow_tl: float
    kamu_buy_tl: Optional[float] = 0.0
    kamu_sell_tl: Optional[float] = 0.0
    kamu_pnl_tl: Optional[float] = 0.0
    actual_training_sessions: Optional[int] = None
    actual_training_months: Optional[float] = None
    data_sufficiency_status: Optional[str] = "FULL"


class TournamentSummary(BaseModel):
    champion: str
    champion_label: str
    ml_champion_type: Optional[str] = "XGBoost"
    crowned_horizon: Optional[str] = "12m"
    training_lookback_sessions: Optional[int] = 252
    selection_window_sessions: Optional[int] = 30
    sessions_skipped_insufficient: Optional[int] = 0
    sessions_with_partial_history: Optional[int] = 0
    sessions_with_full_history: Optional[int] = 0
    data_sufficiency_pct: Optional[float] = 100.0
    actual_training_sessions: Optional[int] = None
    actual_training_months: Optional[float] = None
    data_sufficiency_status: Optional[str] = "FULL"
    convex_weight_ml: Optional[float] = None
    convex_weight_prophet: Optional[float] = None
    champion_dir_hits: Optional[int] = None
    champion_dir_hit_rate_pct: Optional[float] = None
    runner_up_dir_hit_rate_pct: Optional[float] = None
    champion_mae_pct: Optional[float] = None
    champion_hit_mae_pct: Optional[float] = None
    champion_miss_mae_pct: Optional[float] = None
    champion_tournament_loss: Optional[float] = None
    champion_30d_hits: Optional[int] = None
    champion_30d_hit_rate_pct: Optional[float] = None
    champion_30d_mae_pct: Optional[float] = None
    champion_30d_hit_mae_pct: Optional[float] = None
    champion_30d_miss_mae_pct: Optional[float] = None
    champion_30d_big_move_hits: Optional[int] = None
    champion_30d_big_move_total: Optional[int] = None
    champion_30d_big_move_hit_rate_pct: Optional[float] = None
    champion_30d_big_move_signalled: Optional[int] = None
    champion_30d_big_move_missed: Optional[int] = None
    champion_30d_big_move_false_alarms: Optional[int] = None
    champion_30d_sig_move_hits: Optional[int] = None
    champion_30d_sig_move_total: Optional[int] = None
    champion_30d_sig_move_hit_rate_pct: Optional[float] = None
    champion_30d_quiet_false_alarms: Optional[int] = None
    champion_30d_penalty_loss: Optional[float] = None
    champion_penalty_loss: Optional[float] = None
    champion_full_hits: Optional[int] = None
    champion_full_hit_rate_pct: Optional[float] = None
    champion_full_mae_pct: Optional[float] = None
    champion_full_hit_mae_pct: Optional[float] = None
    champion_full_miss_mae_pct: Optional[float] = None
    champion_full_big_move_hits: Optional[int] = None
    champion_full_big_move_total: Optional[int] = None
    champion_full_big_move_hit_rate_pct: Optional[float] = None
    champion_full_penalty_loss: Optional[float] = None
    confluence_30d_hits: Optional[int] = None
    confluence_30d_hit_rate_pct: Optional[float] = None
    confluence_30d_mae_pct: Optional[float] = None
    confluence_30d_penalty_loss: Optional[float] = None
    ml_dir_hits: Optional[int] = None
    ml_dir_hit_rate_pct: Optional[float] = None
    ml_hit_rate_pct: float
    ml_hit_mae_pct: Optional[float] = None
    ml_miss_mae_pct: Optional[float] = None
    ml_30d_sig_move_hits: Optional[int] = None
    ml_30d_sig_move_total: Optional[int] = None
    ml_30d_sig_move_hit_rate_pct: Optional[float] = None
    ml_30d_quiet_false_alarms: Optional[int] = None
    ml_30d_big_move_hits: Optional[int] = None
    ml_30d_big_move_total: Optional[int] = None
    ml_30d_big_move_hit_rate_pct: Optional[float] = None
    ml_penalty_loss_30d: Optional[float] = None
    ml_tournament_loss_30d: Optional[float] = None
    ml_full_hits: Optional[int] = None
    ml_full_hit_rate_pct: Optional[float] = None
    ml_full_big_move_hits: Optional[int] = None
    ml_full_big_move_total: Optional[int] = None
    ml_full_big_move_hit_rate_pct: Optional[float] = None
    prophet_dir_hits: Optional[int] = None
    prophet_dir_hit_rate_pct: Optional[float] = None
    prophet_hit_rate_pct: float
    prophet_hit_mae_pct: Optional[float] = None
    prophet_miss_mae_pct: Optional[float] = None
    prophet_30d_sig_move_hits: Optional[int] = None
    prophet_30d_sig_move_total: Optional[int] = None
    prophet_30d_sig_move_hit_rate_pct: Optional[float] = None
    prophet_30d_quiet_false_alarms: Optional[int] = None
    prophet_30d_big_move_hits: Optional[int] = None
    prophet_30d_big_move_total: Optional[int] = None
    prophet_30d_big_move_hit_rate_pct: Optional[float] = None
    prophet_penalty_loss_30d: Optional[float] = None
    prophet_tournament_loss_30d: Optional[float] = None
    prophet_full_hits: Optional[int] = None
    prophet_full_hit_rate_pct: Optional[float] = None
    prophet_full_big_move_hits: Optional[int] = None
    prophet_full_big_move_total: Optional[int] = None
    prophet_full_big_move_hit_rate_pct: Optional[float] = None
    ridge_30d_hit_rate_pct: Optional[float] = None
    ridge_dir_hits: Optional[int] = None
    ridge_dir_hit_rate_pct: Optional[float] = None
    ridge_hit_rate_pct: Optional[float] = None
    ridge_mae_pct: Optional[float] = None
    ridge_hit_mae_pct: Optional[float] = None
    ridge_miss_mae_pct: Optional[float] = None
    ridge_30d_sig_move_hits: Optional[int] = None
    ridge_30d_sig_move_total: Optional[int] = None
    ridge_30d_sig_move_hit_rate_pct: Optional[float] = None
    ridge_30d_quiet_false_alarms: Optional[int] = None
    ridge_30d_big_move_hits: Optional[int] = None
    ridge_30d_big_move_total: Optional[int] = None
    ridge_30d_big_move_hit_rate_pct: Optional[float] = None
    ridge_penalty_loss_30d: Optional[float] = None
    ridge_tournament_loss_30d: Optional[float] = None
    xgboost_30d_hit_rate_pct: Optional[float] = None
    xgboost_dir_hits: Optional[int] = None
    xgboost_dir_hit_rate_pct: Optional[float] = None
    xgboost_hit_rate_pct: Optional[float] = None
    xgboost_mae_pct: Optional[float] = None
    xgboost_hit_mae_pct: Optional[float] = None
    xgboost_miss_mae_pct: Optional[float] = None
    xgboost_30d_sig_move_hits: Optional[int] = None
    xgboost_30d_sig_move_total: Optional[int] = None
    xgboost_30d_sig_move_hit_rate_pct: Optional[float] = None
    xgboost_30d_quiet_false_alarms: Optional[int] = None
    xgboost_30d_big_move_hits: Optional[int] = None
    xgboost_30d_big_move_total: Optional[int] = None
    xgboost_30d_big_move_hit_rate_pct: Optional[float] = None
    xgboost_penalty_loss_30d: Optional[float] = None
    xgboost_tournament_loss_30d: Optional[float] = None
    lightgbm_30d_hit_rate_pct: Optional[float] = None
    lightgbm_dir_hits: Optional[int] = None
    lightgbm_dir_hit_rate_pct: Optional[float] = None
    lightgbm_hit_rate_pct: Optional[float] = None
    lightgbm_mae_pct: Optional[float] = None
    lightgbm_hit_mae_pct: Optional[float] = None
    lightgbm_miss_mae_pct: Optional[float] = None
    lightgbm_30d_sig_move_hits: Optional[int] = None
    lightgbm_30d_sig_move_total: Optional[int] = None
    lightgbm_30d_sig_move_hit_rate_pct: Optional[float] = None
    lightgbm_30d_quiet_false_alarms: Optional[int] = None
    lightgbm_30d_big_move_hits: Optional[int] = None
    lightgbm_30d_big_move_total: Optional[int] = None
    lightgbm_30d_big_move_hit_rate_pct: Optional[float] = None
    lightgbm_penalty_loss_30d: Optional[float] = None
    lightgbm_tournament_loss_30d: Optional[float] = None
    huber_30d_hit_rate_pct: Optional[float] = None
    huber_dir_hits: Optional[int] = None
    huber_dir_hit_rate_pct: Optional[float] = None
    huber_hit_rate_pct: Optional[float] = None
    huber_mae_pct: Optional[float] = None
    huber_hit_mae_pct: Optional[float] = None
    huber_miss_mae_pct: Optional[float] = None
    huber_30d_sig_move_hits: Optional[int] = None
    huber_30d_sig_move_total: Optional[int] = None
    huber_30d_sig_move_hit_rate_pct: Optional[float] = None
    huber_30d_quiet_false_alarms: Optional[int] = None
    huber_30d_big_move_hits: Optional[int] = None
    huber_30d_big_move_total: Optional[int] = None
    huber_30d_big_move_hit_rate_pct: Optional[float] = None
    huber_penalty_loss_30d: Optional[float] = None
    huber_tournament_loss_30d: Optional[float] = None
    bayesian_ridge_30d_hit_rate_pct: Optional[float] = None
    bayesian_ridge_dir_hits: Optional[int] = None
    bayesian_ridge_dir_hit_rate_pct: Optional[float] = None
    bayesian_ridge_hit_rate_pct: Optional[float] = None
    bayesian_ridge_mae_pct: Optional[float] = None
    bayesian_ridge_hit_mae_pct: Optional[float] = None
    bayesian_ridge_miss_mae_pct: Optional[float] = None
    bayesian_ridge_30d_sig_move_hits: Optional[int] = None
    bayesian_ridge_30d_sig_move_total: Optional[int] = None
    bayesian_ridge_30d_sig_move_hit_rate_pct: Optional[float] = None
    bayesian_ridge_30d_quiet_false_alarms: Optional[int] = None
    bayesian_ridge_30d_big_move_hits: Optional[int] = None
    bayesian_ridge_30d_big_move_total: Optional[int] = None
    bayesian_ridge_30d_big_move_hit_rate_pct: Optional[float] = None
    bayesian_ridge_penalty_loss_30d: Optional[float] = None
    bayesian_ridge_tournament_loss_30d: Optional[float] = None
    ml_mae_pct: float
    prophet_mae_pct: float
    ml_error_wins: Optional[int] = None
    prophet_error_wins: Optional[int] = None
    ml_wins: int
    prophet_wins: int
    total_sessions: int


class PillarExecutionDetail(BaseModel):
    buy_tl: float = 0.0
    sell_tl: float = 0.0
    net_flow_tl: float = 0.0
    daily_pnl_tl: float = 0.0
    unrealized_pnl_tl: float = 0.0


class PillarExecutionPillar(BaseModel):
    today: PillarExecutionDetail
    yesterday: PillarExecutionDetail


class PillarExecutionTodayYesterday(BaseModel):
    today_date: str
    yesterday_date: str
    mlb: PillarExecutionPillar
    big5: PillarExecutionPillar
    kamu: PillarExecutionPillar


class Bist30Trend(BaseModel):
    today_pct: float = 0.0
    yesterday_pct: float = 0.0
    day_before_pct: float = 0.0


class RiskProfile(BaseModel):
    """GJR-GARCH-t filtered historical simulation risk profile (closing-price basis)."""

    horizon_days: int
    coverage_pct: float
    price_low: float
    price_high: float
    median_price: float
    target_price: float
    risk_center_return_pct: float
    center_shrinkage: float
    return_low_pct: float
    return_high_pct: float
    median_return_pct: float
    p_up_pct: float
    p_down_pct: float
    p_flat_pct: float
    position_side: str
    stop_price: Optional[float] = None
    p_target_before_stop_pct: Optional[float] = None
    p_stop_before_target_pct: Optional[float] = None
    expected_shortfall_95_pct: float
    sigma_next_session_pct: float
    sigma_horizon_pct: float
    band_scale: float
    vol_method: str
    garch_persistence: float
    student_t_nu: Optional[float] = None
    direction_edge_pct: Optional[float] = None
    conviction: Optional[str] = None
    model_expected_return_pct: Optional[float] = None
    sizing_confidence: Optional[float] = None


class TertipMlForecastResponse(BaseModel):
    symbol: str
    champion: Optional[str] = None
    champion_label: Optional[str] = None
    as_of_date: str
    latest_close_price: float
    target_price: float
    expected_return_pct: float
    champion_target_price: Optional[float] = None
    champion_expected_return_pct: Optional[float] = None
    confluence_target_price: Optional[float] = None
    confluence_expected_return_pct: Optional[float] = None
    convex_weight_ml: Optional[float] = None
    convex_weight_prophet: Optional[float] = None
    ml_target_price: Optional[float] = None
    ml_expected_return_pct: Optional[float] = None
    ml_stance: Optional[str] = None
    ml_stance_badge: Optional[str] = None
    ml_stance_color: Optional[str] = None
    price_low: float
    price_high: float
    stance: str
    stance_badge: str
    stance_color: str
    prophet_target_price: float
    prophet_expected_return_pct: float
    prophet_stance: Optional[str] = None
    prophet_stance_badge: Optional[str] = None
    prophet_stance_color: Optional[str] = None
    days_since_last_positive_shock: int = 0
    days_since_last_negative_shock: int = 0
    bist30_trend: Optional[Bist30Trend] = None
    playbook_headline: str
    playbook_rationale: str
    tournament_summary: TournamentSummary
    pillar_matrix: List[PillarMatrixItem]
    pillar_execution: Optional[PillarExecutionTodayYesterday] = None
    walk_forward_ledger: List[WalkForwardLedgerItem]
    features_mode: Optional[str] = "lean"
    active_features_count: Optional[int] = 17
    train_lookback_sessions: Optional[int] = 252
    actual_training_sessions: Optional[int] = None
    actual_training_months: Optional[float] = None
    target_training_months: Optional[float] = None
    actual_window_desc: Optional[str] = None
    data_sufficiency_status: Optional[str] = "FULL"
    active_features: Optional[List[str]] = None
    excluded_features: Optional[List[str]] = None
    risk_profile: Optional[RiskProfile] = None
    calculated_at: str


class OpportunityItem(BaseModel):
    symbol: str
    company_name: str
    sector: str
    as_of_date: str
    current_price: float
    target_price: float
    expected_return_pct: float
    price_low: float
    price_high: float
    stance: str
    conviction: Optional[str] = None
    playbook: Optional[str] = None
    ml_champion_type: Optional[str] = None
    champion_dir_hits: Optional[int] = None
    champion_dir_hit_rate_pct: Optional[float] = None
    champion_mae_pct: Optional[float] = None
    crowned_horizon: Optional[str] = None
    training_lookback_sessions: Optional[int] = None
    actual_training_sessions: Optional[int] = None
    actual_window_desc: Optional[str] = None
    data_sufficiency_status: Optional[str] = "FULL"
    mlb_net_flow_tl: float = 0.0
    mlb_turnover_tl: float = 0.0
    tier: str
    action_type: str
    horizon: str = "1d"
    hits_30d: Optional[int] = None
    total_30d: Optional[int] = None
    hit_rate_30d_pct: Optional[float] = None
    hits_60d: Optional[int] = None
    total_60d: Optional[int] = None
    hit_rate_60d_pct: Optional[float] = None


class OpportunityActionsResponse(BaseModel):
    as_of_date: str
    total_constituents: int
    bullish_count: int
    bearish_count: int
    neutral_count: int
    avg_expected_return_pct: float
    high_conviction_count: int
    significant_moves_count: int
    top_longs: List[OpportunityItem]
    top_shorts: List[OpportunityItem]
    opportunities: List[OpportunityItem]
    horizon: str = "1d"


class MultiHorizonBacktestItem(BaseModel):
    trade_date: str
    target_date_start: str
    target_date_end: str
    current_price: float
    actual_avg_price: float
    actual_return_pct: float
    pred_avg_price: float
    pred_return_pct: float
    pred_direction: str
    actual_direction: str
    err_pct: float
    is_hit: bool
    is_pending: bool = False
    champion_model: Optional[str] = None
    feature_mode: Optional[str] = None
    crown_date: Optional[str] = None
    actual_training_sessions: Optional[int] = None
    target_lookback_sessions: Optional[int] = None
    actual_training_months: Optional[float] = None
    data_sufficiency_status: Optional[str] = "FULL"


class MultiHorizonMeta(BaseModel):
    horizon: str
    horizon_days: int
    crowned_model: str
    crowned_horizon: str
    crowned_on: Optional[str] = None  # first trading day of the month the champion was chosen (past data only)
    always_up_hit_rate_pct: Optional[float] = None  # constant-call baselines on the same sessions (the bar to beat)
    always_down_hit_rate_pct: Optional[float] = None
    training_lookback_sessions: int
    hit_rate_pct: float
    hits: int
    total_evals: int
    eval_sessions_requested: int = 90
    sessions_skipped_insufficient: int = 0
    sessions_with_partial_history: int = 0
    sessions_with_full_history: int = 0
    min_training_sessions_used: int = 0
    max_training_sessions_used: int = 0
    data_sufficiency_pct: float = 100.0
    target_lookback_months: Optional[int] = None
    target_lookback_sessions: Optional[int] = None
    min_required_train_sessions: Optional[int] = None
    mae_pct: float
    hit_mae_pct: float
    miss_mae_pct: float
    loss: float


class MultiHorizonLiveForecast(BaseModel):
    horizon: str
    horizon_days: int
    as_of_date: str
    current_price: float
    target_price: float
    expected_return_pct: float
    price_low: float
    price_high: float
    stance: str
    conviction: str
    playbook: str
    champion_model: str
    crowned_on: Optional[str] = None
    training_lookback_sessions: int
    actual_training_sessions: int = 126
    actual_training_months: float = 6.0
    target_training_months: float = 6.0
    actual_window_desc: str = ""
    data_sufficiency_status: str = "FULL"
    model_expected_return_pct: Optional[float] = None
    sizing_confidence: Optional[float] = None
    risk_profile: Optional[RiskProfile] = None


class MultiHorizonItem(BaseModel):
    meta: MultiHorizonMeta
    live_forecast: MultiHorizonLiveForecast
    backtest_ledger: List[MultiHorizonBacktestItem] = []


class MultiHorizonForecastResponse(BaseModel):
    status: str
    symbol: str
    company_name: Optional[str] = None
    sector: Optional[str] = None
    as_of_date: str
    current_price: float
    calculated_at: str
    horizons: Dict[str, MultiHorizonItem]


class TertipTimeseriesPoint(BaseModel):
    time: int
    trade_date: str
    close_price: float
    fifo_avg_cost: float
    ewma_cost_5d: float = 0.0
    ewma_cost_10d: float = 0.0
    ewma_cost_21d: float = 0.0
    ewma_cost_63d: float
    ewma_cost_126d: float
    ewma_cost_252d: float = 0.0
    open_quantity: float
    ewma_qty_5d: float
    ewma_qty_10d: float
    ewma_qty_21d: float
    ewma_qty_63d: float
    ewma_qty_126d: float
    ewma_qty_252d: float
    net_flow_tl: float
    unrealized_pnl_tl: float







class ShockDayItem(BaseModel):
    trade_date: str
    time: int
    close_price: float
    daily_return_pct: float
    total_turnover_tl: float = Field(0.0, description="Total aggregate trading value (turnover TL) of entire BIST 30 basket")
    bofa_net_flow_tl: float = Field(0.0, description="Total Bank of America net flow across entire BIST 30 basket")
    turnover_change_pct: float = Field(0.0, description="Day-over-day percentage change in BIST 30 aggregate turnover")
    shock_type: str
    is_positive_shock: bool
    is_negative_shock: bool
    shock_magnitude_pct: float


# ── Metadata Endpoints ────────────────────────────────────────────────────────

@app.get("/api/v1/health")
def health_check() -> Dict[str, Any]:
    """Verify API service and database connectivity."""
    try:
        res = db.execute("SELECT 1;").fetchone()
        db_status = "connected" if res and res[0] == 1 else "degraded"
    except Exception as e:
        db_status = f"error: {e}"

    return {
        "status": "healthy",
        "database": db_status,
        "engine": "PostgreSQL 16 + TimescaleDB",
        "hardware": "Apple Silicon M5 Mac Pro",
        "server_time": datetime.now().isoformat(),
    }


@app.get("/api/v1/meta/instruments", response_model=List[InstrumentItem])
def get_instruments() -> List[InstrumentItem]:
    """Return all tracked tradeable instruments plus synthetic XU030."""
    query = """
        SELECT symbol, name, sector, index_name 
        FROM bronze_instruments 
        ORDER BY index_name ASC, symbol ASC;
    """
    rows = db.execute(query).fetchall()
    instruments = [
        InstrumentItem(
            symbol=r[0],
            name=r[1] or r[0],
            sector=r[2] or "Unassigned",
            index_name=r[3] or "BIST",
        )
        for r in rows
    ]
    # Prepend synthetic BIST 30 Benchmark Index if not in list
    if not any(i.symbol == "XU030" for i in instruments):
        instruments.insert(
            0,
            InstrumentItem(
                symbol="XU030",
                name="BIST 30 Index (Basket Total)",
                sector="Benchmark Index",
                index_name="BENCHMARK",
            ),
        )
    return instruments


@app.get("/api/v1/meta/brokers", response_model=List[BrokerItem])
def get_brokers() -> List[BrokerItem]:
    """Return brokerage dimension entities with primary institutional targets first."""
    query = """
        SELECT broker_id, broker_name, category, is_primary_target 
        FROM bronze_brokers 
        ORDER BY 
            CASE WHEN broker_id = 'MLB' THEN 0 
                 WHEN broker_id = 'YKR' THEN 1
                 WHEN broker_id = 'IYM' THEN 2
                 WHEN broker_id = 'AKM' THEN 3
                 WHEN broker_id = 'GRM' THEN 4
                 WHEN broker_id = 'ZRY' THEN 5
                 WHEN broker_id = 'VKY' THEN 6
                 WHEN broker_id = 'HLY' THEN 7
                 WHEN is_primary_target = TRUE THEN 8
                 ELSE 9 END ASC,
            broker_id ASC;
    """
    rows = db.execute(query).fetchall()
    brokers = [
        BrokerItem(
            broker_id=r[0],
            broker_name=r[1] or r[0],
            category=r[2] or "Broker",
            is_primary_target=bool(r[3]),
        )
        for r in rows
    ]
    # Insert bundles directly after MLB
    big5_item = BrokerItem(
        broker_id="BIG5",
        broker_name="BIG FIVE (YKR, IYM, AKM, GRM)",
        category="Institutional Bundle",
        is_primary_target=True,
    )
    kamu_item = BrokerItem(
        broker_id="KAMU",
        broker_name="KAMU (ZRY, VKY, HLY)",
        category="Institutional Bundle",
        is_primary_target=True,
    )
    mlb_idx = next((i for i, b in enumerate(brokers) if b.broker_id == "MLB"), -1)
    if mlb_idx >= 0:
        brokers.insert(mlb_idx + 1, big5_item)
        brokers.insert(mlb_idx + 2, kamu_item)
    else:
        brokers.insert(0, big5_item)
        brokers.insert(1, kamu_item)
    return brokers


@app.get("/api/v1/meta/date-range", response_model=DateRangeResponse)
def get_date_range(
    symbol: Optional[str] = Query(None, description="Optional equity symbol to filter by"),
) -> DateRangeResponse:
    """Return earliest and latest trade dates available in the lakehouse."""
    if symbol:
        sym = symbol.upper()
        if sym == "XU030":
            row = db.execute(
                "SELECT MIN(trade_date), MAX(trade_date) FROM silver_daily_benchmark_index;"
            ).fetchone()
            if not row or not row[0]:
                row = db.execute(
                    "SELECT MIN(trade_date), MAX(trade_date) FROM bronze_bist_index_benchmarks WHERE index_code = 'XU030';"
                ).fetchone()
        else:
            row = db.execute(
                "SELECT MIN(trade_date), MAX(trade_date) FROM silver_daily_stock_summary WHERE symbol = %s;",
                [sym],
            ).fetchone()
    else:
        row = db.execute(
            "SELECT MIN(trade_date), MAX(trade_date) FROM silver_daily_stock_summary;"
        ).fetchone()

    min_date = str(row[0]) if (row and row[0]) else "2022-01-03"
    max_date = str(row[1]) if (row and row[1]) else "2026-09-16"
    return DateRangeResponse(
        min_date=min_date,
        max_date=max_date,
        latest_date=max_date,
    )


# ── Market & Chart Endpoints ──────────────────────────────────────────────────

@app.get("/api/v1/market/candles", response_model=List[CandleBar])
def get_candlesticks(
    symbol: str = Query(..., description="BIST Equity Symbol (e.g. THYAO, AKBNK, XU030)"),
    interval: str = Query("5m", description="Candle interval: 1m, 5m, 1d"),
    broker_id: str = Query("MLB", description="Broker clearing code (e.g. MLB, BIG5, YKR)"),
    from_time: Optional[str] = Query(None, description="Start time ISO string"),
    to_time: Optional[str] = Query(None, description="End time ISO string"),
    limit: int = Query(1500, le=5000, description="Max candle bars to return"),
) -> List[CandleBar]:
    """Sub-10ms candlestick endpoint querying TimescaleDB continuous aggregates.
    
    Supports synthetic XU030 benchmark and individual equities.
    """
    sym = symbol.upper()
    bid = broker_id.upper()
    interval_clean = interval.lower()

    if sym == "XU030" and interval_clean == "1d":
        where_clauses = ["b.index_code = 'XU030'"]
        params: List[Any] = []
        if from_time:
            where_clauses.append("b.trade_date >= %s")
            params.append(from_time[:10])
        if to_time:
            where_clauses.append("b.trade_date <= %s")
            params.append(to_time[:10])
        where_sql = " AND ".join(where_clauses)

        # Broker institutional net flow join across BIST 30 basket
        if bid in INSTITUTIONAL_BUNDLES:
            flow_col = "COALESCE(fl.net_flow_tl, 0.0)"
            broker_join = """
                LEFT JOIN (
                    SELECT bs.trade_date, SUM(bs.net_flow_tl) AS net_flow_tl
                    FROM silver_daily_broker_summary bs
                    JOIN silver_daily_stock_summary ss ON bs.trade_date = ss.trade_date AND bs.symbol = ss.symbol
                    WHERE ss.index_name = 'BIST30' AND bs.broker_id = ANY(%s)
                    GROUP BY bs.trade_date
                ) fl ON b.trade_date = fl.trade_date
            """
            join_params = [list(INSTITUTIONAL_BUNDLES[bid])]
        elif bid != "MLB":
            flow_col = "COALESCE(fl.net_flow_tl, 0.0)"
            broker_join = """
                LEFT JOIN (
                    SELECT bs.trade_date, SUM(bs.net_flow_tl) AS net_flow_tl
                    FROM silver_daily_broker_summary bs
                    JOIN silver_daily_stock_summary ss ON bs.trade_date = ss.trade_date AND bs.symbol = ss.symbol
                    WHERE ss.index_name = 'BIST30' AND bs.broker_id = %s
                    GROUP BY bs.trade_date
                ) fl ON b.trade_date = fl.trade_date
            """
            join_params = [bid]
        else:
            flow_col = "COALESCE(b.bofa_net_flow_tl, 0.0)"
            broker_join = ""
            join_params = []

        query_params = join_params + params

        if from_time:
            query = f"""
                SELECT 
                    b.trade_date AS candle_time,
                    b.open_price AS open,
                    b.high_price AS high,
                    b.low_price AS low,
                    b.close_price AS close,
                    COALESCE(b.volume, 0.0) AS volume,
                    COALESCE(b.total_turnover_tl, b.volume * b.close_price, 0.0) AS turnover_tl,
                    0 AS trade_count,
                    {flow_col} AS bofa_net_flow_tl
                FROM silver_daily_benchmark_index b
                {broker_join}
                WHERE {where_sql}
                ORDER BY b.trade_date ASC LIMIT %s
            """
            params = query_params + [limit]
        else:
            query = f"""
                SELECT * FROM (
                    SELECT 
                        b.trade_date AS candle_time,
                        b.open_price AS open,
                        b.high_price AS high,
                        b.low_price AS low,
                        b.close_price AS close,
                        COALESCE(b.volume, 0.0) AS volume,
                        COALESCE(b.total_turnover_tl, b.volume * b.close_price, 0.0) AS turnover_tl,
                        0 AS trade_count,
                        {flow_col} AS bofa_net_flow_tl
                    FROM silver_daily_benchmark_index b
                    {broker_join}
                    WHERE {where_sql}
                    ORDER BY b.trade_date DESC LIMIT %s
                ) sub
                ORDER BY candle_time ASC
            """
            params = query_params + [limit]

    elif sym == "XU030":
        tbl = "silver_candles_1m" if interval_clean == "1m" else "silver_candles_5m"
        params = []
        where_clauses = ["i.index_name = 'BIST30'"]
        if from_time:
            where_clauses.append("c.candle_time >= %s")
            params.append(from_time)
        if to_time:
            where_clauses.append("c.candle_time <= %s")
            params.append(to_time)
        where_sql = " AND ".join(where_clauses)

        if from_time:
            query = f"""
                SELECT 
                    c.candle_time,
                    SUM(c.open_price * c.total_volume) / NULLIF(SUM(c.total_volume), 0) AS open,
                    SUM(c.high_price * c.total_volume) / NULLIF(SUM(c.total_volume), 0) AS high,
                    SUM(c.low_price * c.total_volume) / NULLIF(SUM(c.total_volume), 0) AS low,
                    SUM(c.close_price * c.total_volume) / NULLIF(SUM(c.total_volume), 0) AS close,
                    SUM(c.total_volume) AS volume,
                    SUM(c.total_turnover_tl) AS turnover_tl,
                    SUM(c.trade_count) AS trade_count,
                    SUM(c.bofa_net_flow_tl) AS bofa_net_flow_tl
                FROM {tbl} c
                JOIN bronze_instruments i ON c.symbol = i.symbol
                WHERE {where_sql}
                GROUP BY c.candle_time
                ORDER BY c.candle_time ASC LIMIT %s
            """
            params.append(limit)
        else:
            query = f"""
                SELECT * FROM (
                    SELECT 
                        c.candle_time,
                        SUM(c.open_price * c.total_volume) / NULLIF(SUM(c.total_volume), 0) AS open,
                        SUM(c.high_price * c.total_volume) / NULLIF(SUM(c.total_volume), 0) AS high,
                        SUM(c.low_price * c.total_volume) / NULLIF(SUM(c.total_volume), 0) AS low,
                        SUM(c.close_price * c.total_volume) / NULLIF(SUM(c.total_volume), 0) AS close,
                        SUM(c.total_volume) AS volume,
                        SUM(c.total_turnover_tl) AS turnover_tl,
                        SUM(c.trade_count) AS trade_count,
                        SUM(c.bofa_net_flow_tl) AS bofa_net_flow_tl
                    FROM {tbl} c
                    JOIN bronze_instruments i ON c.symbol = i.symbol
                    WHERE {where_sql}
                    GROUP BY c.candle_time
                    ORDER BY c.candle_time DESC LIMIT %s
                ) sub
                ORDER BY candle_time ASC
            """
            params.append(limit)

    elif interval_clean == "1d":
        params = [sym]
        where_clauses = ["s.symbol = %s"]
        if from_time:
            where_clauses.append("s.trade_date >= %s")
            params.append(from_time[:10])
        if to_time:
            where_clauses.append("s.trade_date <= %s")
            params.append(to_time[:10])
        where_sql = " AND ".join(where_clauses)

        if bid in INSTITUTIONAL_BUNDLES:
            flow_col = "COALESCE(b.net_flow_tl, 0.0)"
            broker_join = """
                LEFT JOIN (
                    SELECT trade_date, symbol, SUM(net_flow_tl) AS net_flow_tl
                    FROM silver_daily_broker_summary
                    WHERE symbol = %s AND broker_id = ANY(%s)
                    GROUP BY trade_date, symbol
                ) b ON s.trade_date = b.trade_date AND s.symbol = b.symbol
            """
            join_params = [sym, list(INSTITUTIONAL_BUNDLES[bid])]
        elif bid != "MLB":
            flow_col = "COALESCE(b.net_flow_tl, 0.0)"
            broker_join = """
                LEFT JOIN (
                    SELECT trade_date, symbol, net_flow_tl
                    FROM silver_daily_broker_summary
                    WHERE symbol = %s AND broker_id = %s
                ) b ON s.trade_date = b.trade_date AND s.symbol = b.symbol
            """
            join_params = [sym, bid]
        else:
            flow_col = "COALESCE(s.bofa_net_flow_tl, 0.0)"
            broker_join = ""
            join_params = []

        query_params = join_params + params

        if from_time:
            query = f"""
                SELECT 
                    s.trade_date AS candle_time,
                    s.open_price AS open,
                    s.high_price AS high,
                    s.low_price AS low,
                    s.close_price AS close,
                    s.total_volume AS volume,
                    s.total_turnover_tl AS turnover_tl,
                    s.total_trades AS trade_count,
                    {flow_col} AS bofa_net_flow_tl
                FROM silver_daily_stock_summary s
                {broker_join}
                WHERE {where_sql}
                ORDER BY s.trade_date ASC LIMIT %s
            """
            params = query_params + [limit]
        else:
            query = f"""
                SELECT * FROM (
                    SELECT 
                        s.trade_date AS candle_time,
                        s.open_price AS open,
                        s.high_price AS high,
                        s.low_price AS low,
                        s.close_price AS close,
                        s.total_volume AS volume,
                        s.total_turnover_tl AS turnover_tl,
                        s.total_trades AS trade_count,
                        {flow_col} AS bofa_net_flow_tl
                    FROM silver_daily_stock_summary s
                    {broker_join}
                    WHERE {where_sql}
                    ORDER BY s.trade_date DESC LIMIT %s
                ) sub
                ORDER BY candle_time ASC
            """
            params = query_params + [limit]

    else:
        tbl = "silver_candles_1m" if interval_clean == "1m" else "silver_candles_5m"
        params = [sym]
        where_clauses = ["symbol = %s"]
        if from_time:
            where_clauses.append("candle_time >= %s")
            params.append(from_time)
        if to_time:
            where_clauses.append("candle_time <= %s")
            params.append(to_time)
        where_sql = " AND ".join(where_clauses)

        if from_time:
            query = f"""
                SELECT 
                    candle_time,
                    open_price AS open,
                    high_price AS high,
                    low_price AS low,
                    close_price AS close,
                    total_volume AS volume,
                    total_turnover_tl AS turnover_tl,
                    trade_count,
                    COALESCE(bofa_net_flow_tl, 0.0) AS bofa_net_flow_tl
                FROM {tbl}
                WHERE {where_sql}
                ORDER BY candle_time ASC LIMIT %s
            """
            params.append(limit)
        else:
            query = f"""
                SELECT * FROM (
                    SELECT 
                        candle_time,
                        open_price AS open,
                        high_price AS high,
                        low_price AS low,
                        close_price AS close,
                        total_volume AS volume,
                        total_turnover_tl AS turnover_tl,
                        trade_count,
                        COALESCE(bofa_net_flow_tl, 0.0) AS bofa_net_flow_tl
                    FROM {tbl}
                    WHERE {where_sql}
                    ORDER BY candle_time DESC LIMIT %s
                ) sub
                ORDER BY candle_time ASC
            """
            params.append(limit)

    try:
        rows = db.execute(query, params).fetchall()
    except Exception as e:
        logger.error(f"Error executing candle query for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    bars: List[CandleBar] = []
    for r in rows:
        dt = r[0]
        if hasattr(dt, "timestamp"):
            epoch_sec = int(dt.replace(tzinfo=timezone.utc).timestamp()) if getattr(dt, "tzinfo", None) is None else int(dt.timestamp())
        elif isinstance(dt, date):
            epoch_sec = int(datetime.combine(dt, datetime.min.time(), tzinfo=timezone.utc).timestamp())
        else:
            d_obj = date.fromisoformat(str(dt)[:10])
            epoch_sec = int(datetime.combine(d_obj, datetime.min.time(), tzinfo=timezone.utc).timestamp())

        bars.append(
            CandleBar(
                time=epoch_sec,
                open=float(r[1] or 0.0),
                high=float(r[2] or 0.0),
                low=float(r[3] or 0.0),
                close=float(r[4] or 0.0),
                volume=float(r[5] or 0.0),
                turnover_tl=float(r[6] or 0.0),
                trade_count=int(r[7] or 0),
                bofa_net_flow_tl=float(r[8] or 0.0),
            )
        )

    return bars


@app.get("/api/v1/market/summary", response_model=MarketSummaryResponse)
def get_market_summary(
    symbol: str = Query("THYAO", description="Stock symbol"),
    broker_id: str = Query("MLB", description="Broker clearing code (MLB = BofA)"),
    trade_date: Optional[str] = Query(None, description="Trade date YYYY-MM-DD"),
) -> MarketSummaryResponse:
    """Return 5 core trader KPIs and institutional order flow metrics."""
    sym = symbol.upper()
    bid = broker_id.upper()

    if sym == "XU030":
        if not trade_date:
            d_row = db.execute("SELECT MAX(trade_date) FROM silver_daily_benchmark_index;").fetchone()
            trade_date = str(d_row[0]) if (d_row and d_row[0]) else "2026-09-16"

        bench_q = """
            SELECT close_price, COALESCE(basket_return_pct, daily_return_pct) * 100.0, total_turnover_tl, bofa_net_flow_tl
            FROM silver_daily_benchmark_index
            WHERE trade_date = %s;
        """
        bench_r = db.execute(bench_q, [trade_date]).fetchone()

        close_p = float(bench_r[0] or 0.0) if bench_r else 0.0
        daily_ret = float(bench_r[1] or 0.0) if bench_r else 0.0
        turnover = float(bench_r[2] or 0.0) if bench_r else 0.0

        if bid in INSTITUTIONAL_BUNDLES:
            b_list = list(INSTITUTIONAL_BUNDLES[bid])
            flow_q = """
                SELECT 
                    COALESCE(SUM(b.buy_turnover_tl), 0.0) AS buy_tl,
                    COALESCE(SUM(b.sell_turnover_tl), 0.0) AS sell_tl,
                    COALESCE(SUM(b.net_flow_tl), 0.0) AS net_flow
                FROM silver_daily_broker_summary b
                JOIN silver_daily_stock_summary s ON b.trade_date = s.trade_date AND b.symbol = s.symbol
                WHERE s.index_name = 'BIST30' AND b.trade_date = %s AND b.broker_id = ANY(%s);
            """
            flow_r = db.execute(flow_q, [trade_date, b_list]).fetchone()

            fifo_q = """
                SELECT 
                    COALESCE(SUM(matched_volume), 0.0),
                    COALESCE(SUM(intraday_realized_pnl_tl), 0.0),
                    COALESCE(SUM(carry_fifo_realized_pnl_tl), 0.0),
                    COALESCE(SUM(daily_realized_pnl_tl), 0.0),
                    COALESCE(SUM(cumulative_realized_pnl_tl), 0.0),
                    COALESCE(SUM(open_stock_quantity), 0.0),
                    COALESCE(SUM(market_value_tl), 0.0),
                    COALESCE(SUM(unrealized_pnl_tl), 0.0)
                FROM silver_broker_fifo_daily f
                JOIN silver_daily_stock_summary s ON f.trade_date = s.trade_date AND f.symbol = s.symbol
                WHERE s.index_name = 'BIST30' AND f.trade_date = %s AND f.broker_id = ANY(%s);
            """
            fifo_r = db.execute(fifo_q, [trade_date, b_list]).fetchone()
        else:
            flow_q = """
                SELECT 
                    COALESCE(SUM(b.buy_turnover_tl), 0.0) AS buy_tl,
                    COALESCE(SUM(b.sell_turnover_tl), 0.0) AS sell_tl,
                    COALESCE(SUM(b.net_flow_tl), 0.0) AS net_flow
                FROM silver_daily_broker_summary b
                JOIN silver_daily_stock_summary s ON b.trade_date = s.trade_date AND b.symbol = s.symbol
                WHERE s.index_name = 'BIST30' AND b.trade_date = %s AND b.broker_id = %s;
            """
            flow_r = db.execute(flow_q, [trade_date, bid]).fetchone()

            fifo_q = """
                SELECT 
                    COALESCE(SUM(matched_volume), 0.0),
                    COALESCE(SUM(intraday_realized_pnl_tl), 0.0),
                    COALESCE(SUM(carry_fifo_realized_pnl_tl), 0.0),
                    COALESCE(SUM(daily_realized_pnl_tl), 0.0),
                    COALESCE(SUM(cumulative_realized_pnl_tl), 0.0),
                    COALESCE(SUM(open_stock_quantity), 0.0),
                    COALESCE(SUM(market_value_tl), 0.0),
                    COALESCE(SUM(unrealized_pnl_tl), 0.0)
                FROM silver_broker_fifo_daily f
                JOIN silver_daily_stock_summary s ON f.trade_date = s.trade_date AND f.symbol = s.symbol
                WHERE s.index_name = 'BIST30' AND f.trade_date = %s AND f.broker_id = %s;
            """
            fifo_r = db.execute(fifo_q, [trade_date, bid]).fetchone()

        b_buy = float(flow_r[0] or 0.0) if flow_r else 0.0
        b_sell = float(flow_r[1] or 0.0) if flow_r else 0.0
        net_flow = float(flow_r[2] or 0.0) if flow_r else (float(bench_r[3] or 0.0) if (bench_r and bid == "MLB") else 0.0)

        share_pct = ((b_buy + b_sell) / turnover * 100.0) if turnover > 0 else 0.0

        matched_vol = float(fifo_r[0] or 0.0) if fifo_r else 0.0
        intra_pnl = float(fifo_r[1] or 0.0) if fifo_r else 0.0
        carry_pnl = float(fifo_r[2] or 0.0) if fifo_r else 0.0
        daily_pnl = float(fifo_r[3] or 0.0) if fifo_r else 0.0
        cum_pnl = float(fifo_r[4] or 0.0) if fifo_r else 0.0
        open_qty = float(fifo_r[5] or 0.0) if fifo_r else 0.0
        mkt_val = float(fifo_r[6] or 0.0) if fifo_r else 0.0
        unreal_pnl = float(fifo_r[7] or 0.0) if fifo_r else 0.0
        avg_cost = 0.0

        if net_flow >= 100_000_000:
            bias_badge = "AGGRESSIVE_BUYER"
        elif net_flow >= 25_000_000:
            bias_badge = "MODERATE_BUYER"
        elif net_flow <= -100_000_000:
            bias_badge = "AGGRESSIVE_SELLER"
        elif net_flow <= -25_000_000:
            bias_badge = "MODERATE_SELLER"
        else:
            bias_badge = "NEUTRAL"

        return MarketSummaryResponse(
            symbol="XU030",
            broker_id=bid,
            trade_date=trade_date,
            close_price=round(close_p, 2),
            daily_return_pct=round(daily_ret, 2),
            total_turnover_tl=round(turnover, 2),
            broker_buy_turnover_tl=round(b_buy, 2),
            broker_sell_turnover_tl=round(b_sell, 2),
            broker_net_flow_tl=round(net_flow, 2),
            broker_share_pct=round(share_pct, 2),
            matched_volume=round(matched_vol, 2),
            intraday_realized_pnl_tl=round(intra_pnl, 2),
            carry_fifo_realized_pnl_tl=round(carry_pnl, 2),
            daily_realized_pnl_tl=round(daily_pnl, 2),
            cumulative_realized_pnl_tl=round(cum_pnl, 2),
            open_stock_quantity=round(open_qty, 2),
            fifo_avg_cost=0.0,
            market_value_tl=round(mkt_val, 2),
            unrealized_pnl_tl=round(unreal_pnl, 2),
            bias_badge=bias_badge,
        )

    # Determine latest available trade date if not specified
    if not trade_date:
        date_row = db.execute(
            "SELECT MAX(trade_date) FROM silver_daily_stock_summary WHERE symbol = %s;",
            [sym],
        ).fetchone()
        if not date_row or not date_row[0]:
            trade_date = "2026-09-16"
        else:
            trade_date = str(date_row[0])

    stock_q = """
        SELECT 
            close_price, 
            daily_return_pct, 
            total_turnover_tl, 
            bofa_buy_turnover_tl, 
            bofa_sell_turnover_tl, 
            bofa_net_flow_tl, 
            bofa_stock_turnover_share
        FROM silver_daily_stock_summary
        WHERE symbol = %s AND trade_date = %s;
    """
    stock_r = db.execute(stock_q, [sym, trade_date]).fetchone()

    if bid in INSTITUTIONAL_BUNDLES:
        fifo_q = """
            SELECT 
                SUM(buy_turnover_tl) AS buy_turnover_tl,
                SUM(sell_turnover_tl) AS sell_turnover_tl,
                SUM(matched_volume) AS matched_volume,
                SUM(intraday_realized_pnl_tl) AS intraday_realized_pnl_tl,
                SUM(carry_fifo_realized_pnl_tl) AS carry_fifo_realized_pnl_tl,
                SUM(daily_realized_pnl_tl) AS daily_realized_pnl_tl,
                SUM(cumulative_realized_pnl_tl) AS cumulative_realized_pnl_tl,
                SUM(open_stock_quantity) AS open_stock_quantity,
                SUM(open_fifo_cost_tl) / NULLIF(SUM(open_stock_quantity), 0) AS fifo_avg_cost,
                SUM(market_value_tl) AS market_value_tl,
                SUM(unrealized_pnl_tl) AS unrealized_pnl_tl
            FROM silver_broker_fifo_daily
            WHERE symbol = %s AND broker_id = ANY(%s) AND trade_date = %s;
        """
        fifo_r = db.execute(fifo_q, [sym, list(INSTITUTIONAL_BUNDLES[bid]), trade_date]).fetchone()
    else:
        fifo_q = """
            SELECT 
                buy_turnover_tl,
                sell_turnover_tl,
                matched_volume,
                intraday_realized_pnl_tl,
                carry_fifo_realized_pnl_tl,
                daily_realized_pnl_tl,
                cumulative_realized_pnl_tl,
                open_stock_quantity,
                fifo_avg_cost,
                market_value_tl,
                unrealized_pnl_tl
            FROM silver_broker_fifo_daily
            WHERE symbol = %s AND broker_id = %s AND trade_date = %s;
        """
        fifo_r = db.execute(fifo_q, [sym, bid, trade_date]).fetchone()

    close_p = float(stock_r[0] or 0.0) if stock_r else 0.0
    daily_ret = float(stock_r[1] or 0.0) * 100.0 if stock_r else 0.0
    turnover = float(stock_r[2] or 0.0) if stock_r else 0.0

    if fifo_r:
        b_buy = float(fifo_r[0] or 0.0)
        b_sell = float(fifo_r[1] or 0.0)
        net_flow = b_buy - b_sell
        matched_vol = float(fifo_r[2] or 0.0)
        intra_pnl = float(fifo_r[3] or 0.0)
        carry_pnl = float(fifo_r[4] or 0.0)
        daily_pnl = float(fifo_r[5] or 0.0)
        cum_pnl = float(fifo_r[6] or 0.0)
        open_qty = float(fifo_r[7] or 0.0)
        avg_cost = float(fifo_r[8] or 0.0)
        mtm_val = float(fifo_r[9] or 0.0)
        unreal_pnl = float(fifo_r[10] or 0.0)
    elif stock_r and bid == "MLB":
        b_buy = float(stock_r[3] or 0.0)
        b_sell = float(stock_r[4] or 0.0)
        net_flow = float(stock_r[5] or 0.0)
        matched_vol = 0.0
        intra_pnl = 0.0
        carry_pnl = 0.0
        daily_pnl = 0.0
        cum_pnl = 0.0
        open_qty = 0.0
        avg_cost = 0.0
        mtm_val = 0.0
        unreal_pnl = 0.0
    else:
        b_buy = b_sell = net_flow = matched_vol = intra_pnl = carry_pnl = daily_pnl = cum_pnl = open_qty = avg_cost = mtm_val = unreal_pnl = 0.0

    share_pct = ((b_buy + b_sell) / turnover * 100.0) if turnover > 0 else 0.0

    # Classify Institutional Bias Badge
    if net_flow >= 100_000_000:
        bias_badge = "AGGRESSIVE_BUYER"
    elif net_flow >= 25_000_000:
        bias_badge = "MODERATE_BUYER"
    elif net_flow <= -100_000_000:
        bias_badge = "AGGRESSIVE_SELLER"
    elif net_flow <= -25_000_000:
        bias_badge = "MODERATE_SELLER"
    else:
        bias_badge = "NEUTRAL"

    return MarketSummaryResponse(
        symbol=sym,
        broker_id=bid,
        trade_date=trade_date,
        close_price=round(close_p, 2),
        daily_return_pct=round(daily_ret, 2),
        total_turnover_tl=round(turnover, 2),
        broker_buy_turnover_tl=round(b_buy, 2),
        broker_sell_turnover_tl=round(b_sell, 2),
        broker_net_flow_tl=round(net_flow, 2),
        broker_share_pct=round(share_pct, 2),
        matched_volume=round(matched_vol, 2),
        intraday_realized_pnl_tl=round(intra_pnl, 2),
        carry_fifo_realized_pnl_tl=round(carry_pnl, 2),
        daily_realized_pnl_tl=round(daily_pnl, 2),
        cumulative_realized_pnl_tl=round(cum_pnl, 2),
        open_stock_quantity=round(open_qty, 2),
        fifo_avg_cost=round(avg_cost, 2),
        market_value_tl=round(mtm_val, 2),
        unrealized_pnl_tl=round(unreal_pnl, 2),
        bias_badge=bias_badge,
    )


@app.get("/api/v1/market/shock-days", response_model=List[ShockDayItem])
def get_market_shock_days(
    threshold_pct: float = Query(0.03, ge=0.01, le=0.10, description="Shock return threshold (default 0.03 for 3%)"),
    from_date: Optional[str] = Query(None, description="Start date YYYY-MM-DD"),
    to_date: Optional[str] = Query(None, description="End date YYYY-MM-DD"),
) -> List[ShockDayItem]:
    """Return historical BIST 30 shock days based on total aggregate trading value and basket return magnitude."""
    where_clauses = ["index_code = 'XU030'", "ABS(COALESCE(basket_return_pct, daily_return_pct)) >= ?"]
    params: List[Any] = [threshold_pct]

    if from_date:
        where_clauses.append("trade_date >= ?")
        params.append(from_date[:10])
    if to_date:
        where_clauses.append("trade_date <= ?")
        params.append(to_date[:10])

    where_sql = " AND ".join(where_clauses)
    query = f"""
        SELECT 
            trade_date,
            close_price,
            COALESCE(basket_return_pct, daily_return_pct) AS daily_return_pct,
            COALESCE(total_turnover_tl, 0.0) AS total_turnover_tl,
            COALESCE(bofa_net_flow_tl, 0.0) AS bofa_net_flow_tl,
            COALESCE(turnover_change_pct, 0.0) AS turnover_change_pct,
            CASE 
                WHEN COALESCE(basket_return_pct, daily_return_pct) >= ? THEN 'POSITIVE_SHOCK'
                WHEN COALESCE(basket_return_pct, daily_return_pct) <= -? THEN 'NEGATIVE_SHOCK'
                ELSE 'NONE'
            END AS shock_type,
            ABS(COALESCE(basket_return_pct, daily_return_pct)) AS shock_magnitude_pct
        FROM silver_daily_benchmark_index
        WHERE {where_sql}
        ORDER BY trade_date ASC;
    """
    params_final = [threshold_pct, threshold_pct] + params
    rows = db.execute(query, params_final).fetchall()

    results: List[ShockDayItem] = []
    for r in rows:
        td = r[0]
        if hasattr(td, "timestamp"):
            epoch_sec = int(td.replace(tzinfo=timezone.utc).timestamp()) if getattr(td, "tzinfo", None) is None else int(td.timestamp())
        elif isinstance(td, date):
            epoch_sec = int(datetime.combine(td, datetime.min.time(), tzinfo=timezone.utc).timestamp())
        else:
            d_obj = date.fromisoformat(str(td)[:10])
            epoch_sec = int(datetime.combine(d_obj, datetime.min.time(), tzinfo=timezone.utc).timestamp())

        ret = float(r[2] or 0.0)
        tot_turnover = float(r[3] or 0.0)
        bofa_flow = float(r[4] or 0.0)
        turnover_chg = float(r[5] or 0.0)
        st = str(r[6])
        results.append(
            ShockDayItem(
                trade_date=str(td),
                time=epoch_sec,
                close_price=round(float(r[1] or 0.0), 2),
                daily_return_pct=round(ret, 6),
                total_turnover_tl=round(tot_turnover, 2),
                bofa_net_flow_tl=round(bofa_flow, 2),
                turnover_change_pct=round(turnover_chg, 6),
                shock_type=st,
                is_positive_shock=(st == "POSITIVE_SHOCK"),
                is_negative_shock=(st == "NEGATIVE_SHOCK"),
                shock_magnitude_pct=round(float(r[7] or 0.0), 6),
            )
        )

    return results


# ── FIFO Tertip Inventory & Lot Tracking Endpoints ────────────────────────────

@app.get("/api/v1/tertip/portfolio", response_model=TertipPortfolioResponse)
def get_tertip_portfolio(
    broker_id: str = Query("MLB", description="Broker clearing code (MLB = BofA)"),
    trade_date: Optional[str] = Query(None, description="Trade date YYYY-MM-DD"),
) -> TertipPortfolioResponse:
    """Return institution's active inventory portfolio, unit costs, and MTM valuations."""
    bid = broker_id.upper()

    if not trade_date:
        if bid in INSTITUTIONAL_BUNDLES:
            d_row = db.execute(
                "SELECT MAX(trade_date) FROM silver_broker_fifo_daily WHERE broker_id = ANY(%s);",
                [list(INSTITUTIONAL_BUNDLES[bid])],
            ).fetchone()
        else:
            d_row = db.execute(
                "SELECT MAX(trade_date) FROM silver_broker_fifo_daily WHERE broker_id = %s;",
                [bid],
            ).fetchone()
        trade_date = str(d_row[0]) if (d_row and d_row[0]) else "2026-09-16"

    if bid in INSTITUTIONAL_BUNDLES:
        query = """
            SELECT 
                symbol,
                MAX(COALESCE(symbol_name, symbol)) AS symbol_name,
                MAX(COALESCE(sector, 'General')) AS sector,
                SUM(open_stock_quantity) AS open_stock_quantity,
                SUM(open_fifo_cost_tl) / NULLIF(SUM(open_stock_quantity), 0) AS fifo_avg_cost,
                MAX(market_close_price) AS market_close_price,
                SUM(market_value_tl) AS market_value_tl,
                SUM(unrealized_pnl_tl) AS unrealized_pnl_tl,
                SUM(daily_realized_pnl_tl) AS daily_realized_pnl_tl,
                SUM(cumulative_realized_pnl_tl) AS cumulative_realized_pnl_tl,
                CASE WHEN SUM(open_stock_quantity) > 0 THEN 'LONG'
                     WHEN SUM(open_stock_quantity) < 0 THEN 'SHORT'
                     ELSE 'FLAT' END AS position_side
            FROM silver_broker_fifo_daily
            WHERE broker_id = ANY(%s) AND trade_date = %s
            GROUP BY symbol
            HAVING ABS(SUM(open_stock_quantity)) > 0
            ORDER BY ABS(SUM(market_value_tl)) DESC;
        """
        rows = db.execute(query, [list(INSTITUTIONAL_BUNDLES[bid]), trade_date]).fetchall()
    else:
        query = """
            SELECT 
                symbol,
                COALESCE(symbol_name, symbol),
                COALESCE(sector, 'General'),
                open_stock_quantity,
                fifo_avg_cost,
                market_close_price,
                market_value_tl,
                unrealized_pnl_tl,
                daily_realized_pnl_tl,
                cumulative_realized_pnl_tl,
                position_side
            FROM silver_broker_fifo_daily
            WHERE broker_id = %s AND trade_date = %s AND position_side != 'FLAT'
            ORDER BY ABS(market_value_tl) DESC;
        """
        rows = db.execute(query, [bid, trade_date]).fetchall()

    positions: List[TertipPosition] = []
    tot_mtm = 0.0
    tot_unreal = 0.0
    tot_daily_pnl = 0.0
    tot_cum_pnl = 0.0

    for r in rows:
        qty = float(r[3] or 0.0)
        cost = float(r[4] or 0.0)
        close_p = float(r[5] or 0.0)
        mtm = float(r[6] or 0.0)
        unreal = float(r[7] or 0.0)
        daily_p = float(r[8] or 0.0)
        cum_p = float(r[9] or 0.0)
        side = str(r[10] or "FLAT")

        unreal_pct = ((close_p - cost) / cost * 100.0) if cost > 0 else 0.0

        tot_mtm += mtm
        tot_unreal += unreal
        tot_daily_pnl += daily_p
        tot_cum_pnl += cum_p

        positions.append(
            TertipPosition(
                symbol=r[0],
                symbol_name=r[1],
                sector=r[2],
                open_stock_quantity=round(qty, 2),
                fifo_avg_cost=round(cost, 2),
                market_close_price=round(close_p, 2),
                market_value_tl=round(mtm, 2),
                unrealized_pnl_tl=round(unreal, 2),
                unrealized_pnl_pct=round(unreal_pct, 2),
                daily_realized_pnl_tl=round(daily_p, 2),
                cumulative_realized_pnl_tl=round(cum_p, 2),
                position_side=side,
            )
        )

    return TertipPortfolioResponse(
        broker_id=bid,
        trade_date=trade_date,
        total_market_value_tl=round(tot_mtm, 2),
        total_unrealized_pnl_tl=round(tot_unreal, 2),
        total_daily_realized_pnl_tl=round(tot_daily_pnl, 2),
        total_cumulative_realized_pnl_tl=round(tot_cum_pnl, 2),
        positions=positions,
    )


@app.get("/api/v1/tertip/lots", response_model=List[TertipLotItem])
def get_tertip_lots(
    broker_id: str = Query("MLB", description="Broker clearing code"),
    symbol: Optional[str] = Query(None, description="Filter by stock symbol"),
    limit: int = Query(200, le=2000, description="Max open lots to return"),
) -> List[TertipLotItem]:
    """Return audited open FIFO inventory lots."""
    bid = broker_id.upper()
    if bid in INSTITUTIONAL_BUNDLES:
        where_broker = "broker_id = ANY(%s)"
        params: List[Any] = [list(INSTITUTIONAL_BUNDLES[bid])]
    else:
        where_broker = "broker_id = %s"
        params: List[Any] = [bid]

    query = f"""
        SELECT 
            lot_id,
            symbol,
            direction,
            open_date,
            remaining_quantity,
            unit_cost,
            remaining_value_tl,
            (CURRENT_DATE - open_date) AS days_held
        FROM silver_broker_fifo_lots
        WHERE {where_broker} AND remaining_quantity > 0
    """
    if symbol:
        query += " AND symbol = %s"
        params.append(symbol.upper())

    query += " ORDER BY open_date DESC, remaining_value_tl DESC LIMIT %s;"
    params.append(limit)

    rows = db.execute(query, params).fetchall()
    return [
        TertipLotItem(
            lot_id=r[0],
            symbol=r[1],
            direction=r[2],
            open_date=str(r[3]),
            remaining_quantity=round(float(r[4] or 0.0), 2),
            unit_cost=round(float(r[5] or 0.0), 2),
            remaining_value_tl=round(float(r[6] or 0.0), 2),
            days_held=int(r[7] or 0),
        )
        for r in rows
    ]


@app.get("/api/v1/tertip/history", response_model=List[TertipHistoryPoint])
def get_tertip_history(
    broker_id: str = Query("MLB", description="Broker clearing code"),
    symbol: Optional[str] = Query(None, description="Optional stock symbol filter"),
    limit: int = Query(100, le=500, description="Number of daily points"),
) -> List[TertipHistoryPoint]:
    """Return daily realized PnL, intraday vs carry split, and cumulative performance."""
    bid = broker_id.upper()
    if bid in INSTITUTIONAL_BUNDLES:
        bundle_list = list(INSTITUTIONAL_BUNDLES[bid])
        if symbol:
            query = """
                SELECT 
                    trade_date,
                    SUM(daily_realized_pnl_tl) AS daily_realized_pnl_tl,
                    SUM(intraday_realized_pnl_tl) AS intraday_realized_pnl_tl,
                    SUM(carry_fifo_realized_pnl_tl) AS carry_fifo_realized_pnl_tl,
                    SUM(buy_turnover_tl - sell_turnover_tl) AS net_flow_tl,
                    SUM(market_value_tl) AS market_value_tl,
                    SUM(cumulative_realized_pnl_tl) AS cumulative_realized_pnl_tl
                FROM silver_broker_fifo_daily
                WHERE broker_id = ANY(%s) AND symbol = %s
                GROUP BY trade_date
                ORDER BY trade_date DESC LIMIT %s;
            """
            rows = db.execute(query, [bundle_list, symbol.upper(), limit]).fetchall()
        else:
            query = """
                SELECT 
                    trade_date,
                    SUM(daily_realized_pnl_tl) AS daily_realized_pnl_tl,
                    SUM(intraday_realized_pnl_tl) AS intraday_realized_pnl_tl,
                    SUM(carry_fifo_realized_pnl_tl) AS carry_fifo_realized_pnl_tl,
                    SUM(buy_turnover_tl - sell_turnover_tl) AS net_flow_tl,
                    SUM(market_value_tl) AS market_value_tl,
                    SUM(cumulative_realized_pnl_tl) AS cumulative_realized_pnl_tl
                FROM silver_broker_fifo_daily
                WHERE broker_id = ANY(%s)
                GROUP BY trade_date
                ORDER BY trade_date DESC LIMIT %s;
            """
            rows = db.execute(query, [bundle_list, limit]).fetchall()
    elif symbol:
        query = """
            SELECT 
                trade_date,
                daily_realized_pnl_tl,
                intraday_realized_pnl_tl,
                carry_fifo_realized_pnl_tl,
                (buy_turnover_tl - sell_turnover_tl) AS net_flow_tl,
                market_value_tl,
                cumulative_realized_pnl_tl
            FROM silver_broker_fifo_daily
            WHERE broker_id = %s AND symbol = %s
            ORDER BY trade_date DESC LIMIT %s;
        """
        rows = db.execute(query, [bid, symbol.upper(), limit]).fetchall()
    else:
        query = """
            SELECT 
                trade_date,
                SUM(daily_realized_pnl_tl) AS daily_realized_pnl_tl,
                SUM(intraday_realized_pnl_tl) AS intraday_realized_pnl_tl,
                SUM(carry_fifo_realized_pnl_tl) AS carry_fifo_realized_pnl_tl,
                SUM(buy_turnover_tl - sell_turnover_tl) AS net_flow_tl,
                SUM(market_value_tl) AS market_value_tl,
                SUM(cumulative_realized_pnl_tl) AS cumulative_realized_pnl_tl
            FROM silver_broker_fifo_daily
            WHERE broker_id = %s
            GROUP BY trade_date
            ORDER BY trade_date DESC LIMIT %s;
        """
        rows = db.execute(query, [bid, limit]).fetchall()

    points = [
        TertipHistoryPoint(
            trade_date=str(r[0]),
            daily_realized_pnl_tl=round(float(r[1] or 0.0), 2),
            intraday_pnl_tl=round(float(r[2] or 0.0), 2),
            carry_pnl_tl=round(float(r[3] or 0.0), 2),
            net_flow_tl=round(float(r[4] or 0.0), 2),
            mtm_valuation_tl=round(float(r[5] or 0.0), 2),
            cumulative_realized_pnl_tl=round(float(r[6] or 0.0), 2),
        )
        for r in rows
    ]
    points.reverse()  # Return in chronological order for charting
    return points


@app.get("/api/v1/tertip/horizons", response_model=TertipHorizonsResponse)
def get_tertip_horizons(
    symbol: str = Query("THYAO", description="Stock symbol"),
    broker_id: str = Query("MLB", description="Broker clearing code (MLB = BofA)"),
    trade_date: Optional[str] = Query(None, description="Optional trade date YYYY-MM-DD"),
) -> TertipHorizonsResponse:
    """Return multi-horizon EWMA inventory metrics, cost-basis spreads, and action diagnostic."""
    try:
        data = get_tertip_horizons_analysis(db, symbol, broker_id, trade_date)
        if "error" in data:
            raise HTTPException(status_code=404, detail=data["error"])
        return TertipHorizonsResponse(**data)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing tertip horizons for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/tertip/timeseries", response_model=List[TertipTimeseriesPoint])
def get_tertip_timeseries(
    symbol: str = Query("THYAO", description="Stock symbol"),
    broker_id: str = Query("MLB", description="Broker clearing code (MLB = BofA)"),
    limit_days: int = Query(1500, le=5000, description="Max historical sessions"),
) -> List[TertipTimeseriesPoint]:
    """Return chronological time series with EWMA ribbons and cost basis for charting."""
    try:
        rows = get_tertip_timeseries_chart(db, symbol, broker_id, limit_days)
        return [TertipTimeseriesPoint(**r) for r in rows]
    except Exception as e:
        logger.error(f"Error computing tertip timeseries for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/tertip/ml-forecast", response_model=TertipMlForecastResponse)
def get_tertip_ml_forecast_endpoint(
    symbol: str = Query("THYAO", description="Stock symbol"),
    fresh: bool = Query(False, description="Force bypass cache and recalculate live"),
    model_type: str = Query("auto", description="Model type: auto, xgboost, or ridge"),
    target_date: Optional[str] = Query(None, description="Optional target session date YYYY-MM-DD"),
) -> TertipMlForecastResponse:
    """Return live T+1 forecast (Prophet vs 3-Pillar ML Challenger) and 30-day walk-forward track."""
    try:
        data = get_tertip_ml_forecast(db, symbol, force_refresh=fresh, model_type=model_type, target_date=target_date)
        if "error" in data:
            raise HTTPException(status_code=404, detail=data["error"])
        return TertipMlForecastResponse(**data)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing ML forecast for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _clean_model_name(name: Optional[str]) -> str:
    if not name:
        return "Auto"
    import re
    m = re.search(r"\(([^)]+)\)", name)
    if m:
        return m.group(1).strip()
    return re.sub(r"^(?:Crowned|Grand|ML)?\s*Champion\s*", "", name, flags=re.IGNORECASE).strip() or name


@app.get("/api/v1/tertip/opportunities", response_model=OpportunityActionsResponse)
def get_tertip_predicted_opportunities(
    target_date: Optional[str] = Query(None, description="Optional target session date YYYY-MM-DD"),
    horizon: str = Query("1d", description="Horizon key: 1d, 3d, 5d, 10d, 15d, 30d"),
) -> OpportunityActionsResponse:
    """Return all BIST constituent predicted opportunities with highlight ranking across any forward horizon."""
    clean_target_date = target_date if isinstance(target_date, str) and target_date.strip() else None
    h_key = (horizon if isinstance(horizon, str) else "1d").strip().lower()
    try:
        from mdk_trading_oracle.models.timestral_forecaster import sync_cached_timestral_gold_to_db

        sync_cached_timestral_gold_to_db(db)
        if h_key == "1d":
            date_clause = "WHERE as_of_date = %(target_date)s" if clean_target_date else "WHERE as_of_date = (SELECT MAX(as_of_date) FROM gold_tertip_daily_forecasts)"
            params: Dict[str, Any] = {"target_date": clean_target_date} if clean_target_date else {}
            query = f"""
                WITH target_scope AS (
                    SELECT symbol, as_of_date, current_price, target_price, expected_return_pct, 
                           price_low, price_high, stance, conviction, playbook,
                           ml_champion_type, champion_dir_hits, champion_dir_hit_rate_pct, champion_mae_pct,
                           crowned_horizon, training_lookback_sessions,
                           actual_training_sessions, data_sufficiency_status
                    FROM gold_tertip_daily_forecasts
                    {date_clause}
                ),
                win_sub AS (
                    SELECT symbol, ml_is_hit,
                           ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY trade_date DESC) as rn
                    FROM gold_tertip_walk_forward_backtests
                ),
                stats_agg AS (
                    SELECT symbol,
                           COUNT(*) FILTER (WHERE rn <= 30 AND ml_is_hit = TRUE) as hits_30d,
                           COUNT(*) FILTER (WHERE rn <= 30) as total_30d,
                           ROUND((COUNT(*) FILTER (WHERE rn <= 30 AND ml_is_hit = TRUE)::numeric / NULLIF(COUNT(*) FILTER (WHERE rn <= 30), 0) * 100.0), 1)::float as hit_rate_30d_pct,
                           COUNT(*) FILTER (WHERE rn <= 60 AND ml_is_hit = TRUE) as hits_60d,
                           COUNT(*) FILTER (WHERE rn <= 60) as total_60d,
                           ROUND((COUNT(*) FILTER (WHERE rn <= 60 AND ml_is_hit = TRUE)::numeric / NULLIF(COUNT(*) FILTER (WHERE rn <= 60), 0) * 100.0), 1)::float as hit_rate_60d_pct
                    FROM win_sub
                    WHERE rn <= 60
                    GROUP BY symbol
                )
                SELECT f.symbol, COALESCE(s.name, f.symbol) as company_name, COALESCE(s.sector, 'Equities') as sector, 
                       f.as_of_date, f.current_price, f.target_price, f.expected_return_pct, 
                       f.price_low, f.price_high, f.stance, f.conviction, f.playbook,
                       f.ml_champion_type, f.champion_dir_hits, f.champion_dir_hit_rate_pct, f.champion_mae_pct,
                       f.crowned_horizon, f.training_lookback_sessions,
                       f.actual_training_sessions, f.data_sufficiency_status,
                       COALESCE(b.net_flow_tl, 0.0) as mlb_net_flow_tl,
                       COALESCE(b.total_turnover_tl, 0.0) as mlb_turnover_tl,
                       w.hits_30d, w.total_30d, w.hit_rate_30d_pct,
                       w.hits_60d, w.total_60d, w.hit_rate_60d_pct
                FROM target_scope f
                JOIN bronze_bist30_membership m ON f.symbol = m.symbol AND m.is_active = TRUE
                LEFT JOIN silver_daily_broker_summary b 
                  ON f.symbol = b.symbol AND f.as_of_date = b.trade_date AND b.broker_id = 'MLB'
                LEFT JOIN bronze_instruments s ON f.symbol = s.symbol
                LEFT JOIN stats_agg w ON f.symbol = w.symbol
                ORDER BY f.expected_return_pct DESC;
            """
        else:
            date_clause = "AND as_of_date = %(target_date)s" if clean_target_date else "AND as_of_date = (SELECT MAX(as_of_date) FROM gold_tertip_multi_horizon_forecasts WHERE horizon = %(horizon)s)"
            params = {"horizon": h_key}
            if clean_target_date:
                params["target_date"] = clean_target_date
            query = f"""
                WITH target_scope AS (
                    SELECT symbol, as_of_date, horizon, horizon_days, current_price, target_price,
                           expected_return_pct, price_low, price_high, stance, conviction, playbook,
                           ml_champion_type, champion_dir_hits, champion_total_evals,
                           champion_dir_hit_rate_pct, champion_mae_pct, crowned_horizon
                    FROM gold_tertip_multi_horizon_forecasts
                    WHERE horizon = %(horizon)s
                    {date_clause}
                ),
                win_sub AS (
                    SELECT symbol, is_hit,
                           ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY trade_date DESC) as rn
                    FROM gold_tertip_multi_horizon_backtests
                    WHERE horizon = %(horizon)s
                ),
                stats_agg AS (
                    SELECT symbol,
                           COUNT(*) FILTER (WHERE rn <= 30 AND is_hit = TRUE) as hits_30d,
                           COUNT(*) FILTER (WHERE rn <= 30) as total_30d,
                           ROUND((COUNT(*) FILTER (WHERE rn <= 30 AND is_hit = TRUE)::numeric / NULLIF(COUNT(*) FILTER (WHERE rn <= 30), 0) * 100.0), 1)::float as hit_rate_30d_pct,
                           COUNT(*) FILTER (WHERE rn <= 60 AND is_hit = TRUE) as hits_60d,
                           COUNT(*) FILTER (WHERE rn <= 60) as total_60d,
                           ROUND((COUNT(*) FILTER (WHERE rn <= 60 AND is_hit = TRUE)::numeric / NULLIF(COUNT(*) FILTER (WHERE rn <= 60), 0) * 100.0), 1)::float as hit_rate_60d_pct
                    FROM win_sub
                    WHERE rn <= 60
                    GROUP BY symbol
                )
                SELECT f.symbol, COALESCE(s.name, f.symbol) as company_name, COALESCE(s.sector, 'Equities') as sector, 
                       f.as_of_date, f.current_price, f.target_price, f.expected_return_pct, 
                       f.price_low, f.price_high, f.stance, f.conviction, f.playbook,
                       f.ml_champion_type, f.champion_dir_hits, f.champion_dir_hit_rate_pct, f.champion_mae_pct,
                       f.crowned_horizon,
                       COALESCE(b.net_flow_tl, 0.0) as mlb_net_flow_tl,
                       COALESCE(b.total_turnover_tl, 0.0) as mlb_turnover_tl,
                       w.hits_30d, w.total_30d, w.hit_rate_30d_pct,
                       w.hits_60d, w.total_60d, w.hit_rate_60d_pct
                FROM target_scope f
                JOIN bronze_bist30_membership m ON f.symbol = m.symbol AND m.is_active = TRUE
                LEFT JOIN silver_daily_broker_summary b 
                  ON f.symbol = b.symbol AND f.as_of_date = b.trade_date AND b.broker_id = 'MLB'
                LEFT JOIN bronze_instruments s ON f.symbol = s.symbol
                LEFT JOIN stats_agg w ON f.symbol = w.symbol
                ORDER BY f.expected_return_pct DESC;
            """
        raw_rows = db.query_pl(query, params).to_dicts()
        if not raw_rows:
            raw_rows = []

        items: List[OpportunityItem] = []
        for r in raw_rows:
            exp_ret = float(r.get("expected_return_pct") or 0.0)
            if exp_ret >= 2.0:
                tier = "HIGH_CONVICTION_LONG"
                action_type = "LONG"
            elif exp_ret <= -2.0:
                tier = "HIGH_CONVICTION_SHORT"
                action_type = "SHORT"
            elif exp_ret >= 1.0:
                tier = "MODERATE_LONG"
                action_type = "LONG"
            elif exp_ret <= -1.0:
                tier = "MODERATE_SHORT"
                action_type = "SHORT"
            elif exp_ret > 0.25:
                tier = "MILD_LONG"
                action_type = "LONG"
            elif exp_ret < -0.25:
                tier = "MILD_SHORT"
                action_type = "SHORT"
            else:
                tier = "CONSOLIDATION"
                action_type = "NEUTRAL"

            act_sess = int(r.get("actual_training_sessions") or r.get("training_lookback_sessions") or 126)
            act_desc = f"{act_sess} sessions ({act_sess / 21.0:.1f}M)"
            clean_champ = _clean_model_name(r.get("ml_champion_type"))

            items.append(
                OpportunityItem(
                    symbol=str(r["symbol"]),
                    company_name=str(r.get("company_name") or r["symbol"]),
                    sector=str(r.get("sector") or "Equities"),
                    as_of_date=str(r["as_of_date"]),
                    current_price=float(r.get("current_price") or 0.0),
                    target_price=float(r.get("target_price") or 0.0),
                    expected_return_pct=round(exp_ret, 2),
                    price_low=float(r.get("price_low") or 0.0),
                    price_high=float(r.get("price_high") or 0.0),
                    stance=str(r.get("stance") or "NEUTRAL"),
                    conviction=str(r.get("conviction") or ""),
                    playbook=str(r.get("playbook") or ""),
                    ml_champion_type=clean_champ,
                    champion_dir_hits=int(r.get("champion_dir_hits") or 0) if r.get("champion_dir_hits") is not None else None,
                    champion_dir_hit_rate_pct=round(float(r["champion_dir_hit_rate_pct"]), 1) if r.get("champion_dir_hit_rate_pct") is not None else None,
                    champion_mae_pct=round(float(r["champion_mae_pct"]), 2) if r.get("champion_mae_pct") is not None else None,
                    crowned_horizon=str(r.get("crowned_horizon") or "6m"),
                    training_lookback_sessions=int(r.get("training_lookback_sessions") or 126),
                    actual_training_sessions=act_sess,
                    actual_window_desc=act_desc,
                    data_sufficiency_status=str(r.get("data_sufficiency_status") or "FULL"),
                    mlb_net_flow_tl=float(r.get("mlb_net_flow_tl") or 0.0),
                    mlb_turnover_tl=float(r.get("mlb_turnover_tl") or 0.0),
                    tier=tier,
                    action_type=action_type,
                    horizon=h_key,
                    hits_30d=int(r["hits_30d"]) if r.get("hits_30d") is not None else None,
                    total_30d=int(r["total_30d"]) if r.get("total_30d") is not None else None,
                    hit_rate_30d_pct=round(float(r["hit_rate_30d_pct"]), 1) if r.get("hit_rate_30d_pct") is not None else None,
                    hits_60d=int(r["hits_60d"]) if r.get("hits_60d") is not None else None,
                    total_60d=int(r["total_60d"]) if r.get("total_60d") is not None else None,
                    hit_rate_60d_pct=round(float(r["hit_rate_60d_pct"]), 1) if r.get("hit_rate_60d_pct") is not None else None,
                )
            )

        as_of_date_str = items[0].as_of_date if items else ""
        bullish = [it for it in items if it.expected_return_pct > 0.25]
        bearish = [it for it in items if it.expected_return_pct < -0.25]
        neutral = [it for it in items if -0.25 <= it.expected_return_pct <= 0.25]
        high_conviction = [it for it in items if abs(it.expected_return_pct) >= 2.0]
        sig_moves = [it for it in items if abs(it.expected_return_pct) >= 1.0]

        top_longs = sorted([it for it in items if it.expected_return_pct > 0], key=lambda x: x.expected_return_pct, reverse=True)[:5]
        top_shorts = sorted([it for it in items if it.expected_return_pct < 0], key=lambda x: x.expected_return_pct)[:5]
        avg_ret = round(sum(it.expected_return_pct for it in items) / len(items), 2) if items else 0.0

        return OpportunityActionsResponse(
            as_of_date=as_of_date_str,
            total_constituents=len(items),
            bullish_count=len(bullish),
            bearish_count=len(bearish),
            neutral_count=len(neutral),
            avg_expected_return_pct=avg_ret,
            high_conviction_count=len(high_conviction),
            significant_moves_count=len(sig_moves),
            top_longs=top_longs,
            top_shorts=top_shorts,
            opportunities=items,
            horizon=h_key,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating predicted opportunity actions for {h_key}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Multi-Horizon ML Forecaster Endpoints (3d, 5d, 10d, 15d, 30d) ─────────────

@app.get("/api/v1/tertip/multi-horizon/forecast", response_model=MultiHorizonForecastResponse)
def get_multi_horizon_forecast_endpoint(
    symbol: str = Query("THYAO", description="Stock symbol"),
    fresh: bool = Query(False, description="Bypass in-memory cache"),
    eval_sessions: int = Query(90, ge=1, le=90, description="Number of evaluation sessions for hit rates (90 = app standard)"),
    target_date: Optional[str] = Query(None, description="Optional target session date YYYY-MM-DD"),
) -> MultiHorizonForecastResponse:
    """Return forward multi-horizon predictions (3d, 5d, 10d, 15d, 30d) and walk-forward track."""
    sym = symbol.strip().upper()
    try:
        from mdk_trading_oracle.data.silver.tertip_multi_horizon_forecaster import (
            clear_multi_horizon_cache,
            get_multi_horizon_forecaster_payload,
        )

        if fresh:
            clear_multi_horizon_cache()

        clean_td = target_date.strip() if isinstance(target_date, str) and target_date.strip() else None
        data = get_multi_horizon_forecaster_payload(
            db, sym, n_eval_sessions=eval_sessions, force_recompute=fresh, target_date=clean_td
        )
        if data.get("status") != "success":
            raise HTTPException(status_code=404, detail=data.get("message", f"Forecast unavailable for {sym}"))

        # Enrich with company metadata
        inst_row = db.query_pl(
            "SELECT name, sector FROM bronze_instruments WHERE symbol = %s LIMIT 1",
            params=[sym],
        ).to_dicts()
        if inst_row:
            data["company_name"] = inst_row[0].get("name") or sym
            data["sector"] = inst_row[0].get("sector") or "Equities"
        else:
            data["company_name"] = sym
            data["sector"] = "Equities"

        return MultiHorizonForecastResponse(**data)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing multi-horizon forecast for {sym}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


class NewsHeadlineItem(BaseModel):
    title: str
    link: Optional[str] = None
    scope: str
    published_at_trt: str
    effective_trade_date: str
    timestamp_precision: str
    collection_mode: str


class NewsRegimeState(BaseModel):
    trade_date: str
    regime: str
    is_passive_absorption_trap: bool
    three_forces_clash_score: float
    mlb_5d_share_pct: float
    mlb_10d_share_pct: float
    kamu_5d_share_pct: float
    big5_5d_share_pct: float
    mlb_cost_spread_pct: float
    big5_cost_spread_pct: float
    fon_krizi_ewm5: float
    bofa_sell_ewm5: float
    kamu_floor_ewm5: float
    bullish_catalyst_ewm5: float


class GateHorizonAudit(BaseModel):
    horizon: str
    sessions: int
    hit_off_pct: float
    hit_flow_pct: float
    hit_news_pct: float
    always_up_pct: float
    always_down_pct: float
    flow_beats_both: bool
    news_beats_both: bool


class GateChangeItem(BaseModel):
    trade_date: str
    horizon: str
    actual_return_pct: float
    pred_off_pct: float
    pred_flow_pct: float
    pred_news_pct: float
    hit_off: bool
    hit_flow: bool
    hit_news: bool


class NewsLayerAudit(BaseModel):
    horizon: str
    signal: str
    sessions: int
    hit_base_pct: float
    hit_layer_pct: float
    mae_base_pct: float
    mae_layer_pct: float
    always_up_pct: float
    always_down_pct: float
    beats_both: bool


class NewsRegimeResponse(BaseModel):
    symbol: str
    market_latest_session: Optional[str] = None
    regime_latest_session: Optional[str] = None
    sessions_behind: Optional[int] = None
    is_stale: bool
    live_headline_count: int
    backfill_headline_count: int
    regime: Optional[NewsRegimeState] = None
    headlines: List[NewsHeadlineItem]
    gate_mode: str
    gate_horizons: List[GateHorizonAudit]
    gate_changes: List[GateChangeItem]
    layer_horizons: List[NewsLayerAudit]
    llm_labels: int
    llm_model: Optional[str] = None


@app.get("/api/v1/tertip/news-regime", response_model=NewsRegimeResponse)
def get_news_regime_endpoint(
    symbol: str = Query("ASELS", description="Stock symbol"),
    limit: int = Query(12, ge=1, le=50, description="Number of headlines"),
) -> NewsRegimeResponse:
    """Three-Forces state, point-in-time headlines, and the gate audit graded next to always-UP and always-DOWN."""
    sym = symbol.strip().upper()
    try:
        from mdk_trading_oracle.agents.providers import load_agents_config
        from mdk_trading_oracle.data.bronze.news import (
            detect_explicit_title_stocks,
            ensure_news_tables,
            load_headlines_with_sessions,
            load_trading_dates,
        )
        from mdk_trading_oracle.data.gold.tertip_multi_horizon_crowning import constant_call_hit_rates
        from mdk_trading_oracle.models.three_forces_gate import get_gate_mode
        from mdk_trading_oracle.models.timestral_forecaster import HORIZON_DAYS

        ensure_news_tables(db)
        cfg = load_agents_config()
        trading_dates = load_trading_dates(db)
        market_latest = trading_dates[-1] if trading_dates else None

        reg = db.query_df(
            "SELECT * FROM silver_news_regimes_daily WHERE symbol = %s ORDER BY trade_date DESC LIMIT 1", [sym]
        )
        regime = None
        regime_latest = None
        if not reg.empty:
            r = reg.iloc[0]
            regime_latest = str(r["trade_date"])[:10]
            regime = NewsRegimeState(
                trade_date=regime_latest,
                regime=str(r["agentic_news_regime"]),
                is_passive_absorption_trap=bool(r["is_passive_absorption_trap"]),
                three_forces_clash_score=float(r["three_forces_clash_score"]),
                mlb_5d_share_pct=float(r["mlb_5d_share_pct"]),
                mlb_10d_share_pct=float(r["mlb_10d_share_pct"]),
                kamu_5d_share_pct=float(r["kamu_5d_share_pct"]),
                big5_5d_share_pct=float(r["big5_5d_share_pct"]),
                mlb_cost_spread_pct=float(r["mlb_cost_spread_pct"]),
                big5_cost_spread_pct=float(r["big5_cost_spread_pct"]),
                fon_krizi_ewm5=float(r["fon_krizi_ewm5"]),
                bofa_sell_ewm5=float(r["bofa_sell_ewm5"]),
                kamu_floor_ewm5=float(r["kamu_floor_ewm5"]),
                bullish_catalyst_ewm5=float(r["bullish_catalyst_ewm5"]),
            )
        sessions_behind = (
            sum(1 for d in trading_dates if d > regime_latest) if regime_latest is not None else None
        )
        stale_after = int(cfg["news"]["stale_after_sessions"])
        is_stale = sessions_behind is None or sessions_behind > stale_after

        counts = db.query_df("SELECT collection_mode, count(*) AS n FROM bronze_news_headlines GROUP BY 1")
        count_by_mode = dict(zip(counts["collection_mode"], counts["n"]))
        mapped = load_headlines_with_sessions(db, trading_dates)
        relevant = [
            row
            for row in mapped.to_dict("records")
            if row["scope"] in ("MACRO", "POLITICS", "INTL") or sym in detect_explicit_title_stocks(str(row["title"]))
        ]
        relevant.sort(key=lambda x: x["published_at_trt"], reverse=True)
        headlines = [
            NewsHeadlineItem(
                title=str(row["title"]),
                link=str(row["link"]) if str(row.get("link") or "").startswith("https://") else None,
                scope=str(row["scope"]),
                published_at_trt=str(row["published_at_trt"]),
                effective_trade_date=str(row["effective_trade_date"]),
                timestamp_precision=str(row["timestamp_precision"]),
                collection_mode=str(row["collection_mode"]),
            )
            for row in relevant[:limit]
        ]

        audit = db.query_df(
            "SELECT * FROM gold_agentic_gate_audit WHERE symbol = %s ORDER BY trade_date", [sym]
        )
        gate_horizons: List[GateHorizonAudit] = []
        gate_changes: List[GateChangeItem] = []
        if not audit.empty:
            for h in ("5d", "10d", "15d"):
                g = audit[audit["horizon"] == h]
                if g.empty:
                    continue
                up, down = constant_call_hit_rates(g["actual_return_pct"].to_numpy(), HORIZON_DAYS[h])
                hit_flow = float(g["hit_flow"].mean()) * 100.0
                hit_news = float(g["hit_news"].mean()) * 100.0
                bar = max(float(up), float(down))
                gate_horizons.append(
                    GateHorizonAudit(
                        horizon=h,
                        sessions=int(len(g)),
                        hit_off_pct=round(float(g["hit_off"].mean()) * 100.0, 1),
                        hit_flow_pct=round(hit_flow, 1),
                        hit_news_pct=round(hit_news, 1),
                        always_up_pct=round(float(up), 1),
                        always_down_pct=round(float(down), 1),
                        flow_beats_both=hit_flow > bar,
                        news_beats_both=hit_news > bar,
                    )
                )
            flipped = (audit["pred_off_pct"] * audit["pred_flow_pct"] < 0) | (audit["pred_off_pct"] * audit["pred_news_pct"] < 0)
            changed = audit[flipped].sort_values("trade_date", ascending=False)
            for row in changed.head(12).to_dict("records"):
                gate_changes.append(
                    GateChangeItem(
                        trade_date=str(row["trade_date"])[:10],
                        horizon=str(row["horizon"]),
                        actual_return_pct=round(float(row["actual_return_pct"]), 2),
                        pred_off_pct=round(float(row["pred_off_pct"]), 2),
                        pred_flow_pct=round(float(row["pred_flow_pct"]), 2),
                        pred_news_pct=round(float(row["pred_news_pct"]), 2),
                        hit_off=bool(row["hit_off"]),
                        hit_flow=bool(row["hit_flow"]),
                        hit_news=bool(row["hit_news"]),
                    )
                )

        layer_rows = db.query_df("SELECT * FROM gold_agentic_layer_audit WHERE symbol = %s", [sym])
        layer_horizons: List[NewsLayerAudit] = []
        for h, g in layer_rows.groupby("horizon"):
            up, down = constant_call_hit_rates(g["actual_return_pct"].to_numpy(), HORIZON_DAYS[h])
            hit_layer = float(g["hit_layer"].mean()) * 100.0
            layer_horizons.append(
                NewsLayerAudit(
                    horizon=str(h),
                    signal=str(g["signal"].iloc[0]),
                    sessions=int(len(g)),
                    hit_base_pct=round(float(g["hit_base"].mean()) * 100.0, 1),
                    hit_layer_pct=round(hit_layer, 1),
                    mae_base_pct=round(float((g["base_return_pct"] - g["actual_return_pct"]).abs().mean()), 2),
                    mae_layer_pct=round(float((g["layer_return_pct"] - g["actual_return_pct"]).abs().mean()), 2),
                    always_up_pct=round(float(up), 1),
                    always_down_pct=round(float(down), 1),
                    beats_both=hit_layer > max(float(up), float(down)),
                )
            )
        labels = db.query_df(
            "SELECT model, count(*) AS n FROM silver_news_llm_labels GROUP BY 1 ORDER BY 2 DESC"
        )
        return NewsRegimeResponse(
            symbol=sym,
            market_latest_session=market_latest,
            regime_latest_session=regime_latest,
            sessions_behind=sessions_behind,
            is_stale=is_stale,
            live_headline_count=int(count_by_mode.get("LIVE", 0)),
            backfill_headline_count=int(count_by_mode.get("BACKFILL", 0)),
            regime=regime,
            headlines=headlines,
            gate_mode=get_gate_mode(),
            gate_horizons=gate_horizons,
            gate_changes=gate_changes,
            layer_horizons=layer_horizons,
            llm_labels=int(labels["n"].sum()) if not labels.empty else 0,
            llm_model=str(labels["model"].iloc[0]) if not labels.empty else None,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading news regime for {sym}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/tertip/multi-horizon/backtest", response_model=List[MultiHorizonBacktestItem])
def get_multi_horizon_backtest_endpoint(
    symbol: str = Query("THYAO", description="Stock symbol"),
    horizon: str = Query("3d", description="Horizon: 3d, 5d, 10d, 15d, 30d"),
    limit: int = Query(90, ge=1, le=90, description="Max backtest records (90 = app standard)"),
) -> List[MultiHorizonBacktestItem]:
    """Return historical walk-forward backtest ledger for a specific symbol and horizon."""
    sym = symbol.strip().upper()
    h_key = horizon.strip().lower()
    try:
        query_bt = """
            SELECT trade_date, target_date_start, target_date_end, current_price,
                   actual_avg_price, actual_return_pct, pred_avg_price, pred_return_pct,
                   pred_direction, actual_direction, err_pct, is_hit, is_pending, champion_model, feature_mode
            FROM gold_tertip_multi_horizon_backtests
            WHERE symbol = %(symbol)s AND horizon = %(horizon)s
            ORDER BY trade_date DESC
            LIMIT %(limit)s;
        """
        bt_rows = db.query_pl(query_bt, {"symbol": sym, "horizon": h_key, "limit": limit}).to_dicts()
        if not bt_rows:
            # Fall back to live generator if database table is not yet populated
            from mdk_trading_oracle.data.silver.tertip_multi_horizon_forecaster import (
                get_multi_horizon_forecaster_payload,
            )
            payload = get_multi_horizon_forecaster_payload(db, sym)
            h_data = payload.get("horizons", {}).get(h_key, {})
            ledger = h_data.get("backtest_ledger", [])
            return [MultiHorizonBacktestItem(**b) for b in ledger[:limit]]

        return [
            MultiHorizonBacktestItem(
                trade_date=str(b["trade_date"]),
                target_date_start=str(b.get("target_date_start") or b["trade_date"]),
                target_date_end=str(b.get("target_date_end") or b["trade_date"]),
                current_price=float(b.get("current_price") or 0.0),
                actual_avg_price=float(b.get("actual_avg_price") or 0.0),
                actual_return_pct=float(b.get("actual_return_pct") or 0.0),
                pred_avg_price=float(b.get("pred_avg_price") or 0.0),
                pred_return_pct=float(b.get("pred_return_pct") or 0.0),
                pred_direction=str(b.get("pred_direction") or "NEUTRAL"),
                actual_direction=str(b.get("actual_direction") or "NEUTRAL"),
                err_pct=float(b.get("err_pct") or 0.0),
                is_hit=bool(b.get("is_hit")),
                is_pending=bool(b.get("is_pending", False)),
                champion_model=str(b.get("champion_model") or "Auto"),
                feature_mode=b.get("feature_mode"),
            )
            for b in bt_rows
        ]
    except Exception as e:
        logger.error(f"Error fetching multi-horizon backtest for {sym} ({h_key}): {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/tertip/multi-horizon/opportunities", response_model=OpportunityActionsResponse)
def get_multi_horizon_opportunities_endpoint(
    horizon: str = Query("5d", description="Horizon key: 1d, 3d, 5d, 10d, 15d, 30d"),
    target_date: Optional[str] = Query(None, description="Optional target session date YYYY-MM-DD"),
) -> OpportunityActionsResponse:
    """Return all constituent predictions for a given forward horizon ranked by expected return."""
    return get_tertip_predicted_opportunities(target_date=target_date, horizon=horizon)


# ----------------------------------------------------------------------------------------------------------------------
# Intraday Session Forecaster (11:30 -> close), served from gold_intraday_session_* tables


INTRADAY_FOCUS = ["ASELS", "GARAN", "AKBNK", "YKBNK", "ISCTR", "TTKOM"]


class IntradayUniverseItem(BaseModel):
    symbol: str
    is_focus: bool
    latest_session: Optional[str] = None


class IntradaySignalResponse(BaseModel):
    symbol: str
    session_date: str
    as_of_close: Optional[str] = None
    source: str
    candidate: str
    model: Optional[str] = None
    feature_set: Optional[str] = None
    training_window: Optional[int] = None
    crowned_on: Optional[str] = None
    crown_hit_rate_pct: Optional[float] = None
    crown_trades: Optional[int] = None
    buy_level_pct: Optional[float] = None
    sell_level_pct: Optional[float] = None
    sigma_pct: Optional[float] = None
    win_typ_pct: Optional[float] = None
    win_q75_pct: Optional[float] = None
    loss_typ_pct: Optional[float] = None
    record_hit_rate_pct: Optional[float] = None
    record_trades: Optional[int] = None
    record_high_hit_rate_pct: Optional[float] = None
    record_high_sessions: Optional[int] = None
    record_avg_after_cost_pct: Optional[float] = None
    grid_morning_pct: List[float] = Field(default_factory=list)
    grid_forecast_pct: List[float] = Field(default_factory=list)
    grid_high_conviction: List[bool] = Field(default_factory=list)
    prev_close: Optional[float] = None


class IntradayLedgerItem(BaseModel):
    session_date: str
    source: str
    candidate: Optional[str] = None
    conviction: Optional[str] = None
    morning_move_pct: Optional[float] = None
    call: int
    forecast_pct: Optional[float] = None
    actual_pct: Optional[float] = None
    hit: Optional[bool] = None
    abs_error_pp: Optional[float] = None
    open_price: Optional[float] = None
    price_1130: Optional[float] = None
    close_price: Optional[float] = None
    prev_close: Optional[float] = None  # yesterday's close in today's share terms (split-safe)


class IntradayLedgerSummary(BaseModel):
    source: str
    sessions: int
    trades: int
    hits: int
    hit_rate_pct: Optional[float] = None
    high_sessions: int = 0
    high_hit_rate_pct: Optional[float] = None
    avg_gain_after_cost_pct: Optional[float] = None
    mae_pp: Optional[float] = None
    first_session: Optional[str] = None


class IntradayLedgerResponse(BaseModel):
    symbol: str
    items: List[IntradayLedgerItem]
    summary: List[IntradayLedgerSummary]


class IntradayStandingItem(BaseModel):
    candidate: str
    model: str
    feature_set: str
    training_window: int
    sessions: int
    hit_rate_pct: float
    mae_pp: float
    eligible: bool
    is_champion: bool


class IntradayTournamentResponse(BaseModel):
    symbol: str
    month_start: str
    crown_sessions: int
    min_sessions: int
    standings: List[IntradayStandingItem]


def _f(x: Any) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


@app.get("/api/v1/intraday/universe", response_model=List[IntradayUniverseItem])
def get_intraday_universe() -> List[IntradayUniverseItem]:
    """Stocks covered by the intraday session forecaster; the six focus stocks first."""
    try:
        rows = db.query_pl("SELECT symbol, MAX(session_date) AS latest FROM gold_intraday_session_signals GROUP BY symbol").to_dicts()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Intraday forecaster tables not available: {e}")
    items = [IntradayUniverseItem(symbol=r["symbol"], is_focus=r["symbol"] in INTRADAY_FOCUS, latest_session=str(r["latest"])) for r in rows]
    return sorted(items, key=lambda i: (not i.is_focus, INTRADAY_FOCUS.index(i.symbol) if i.is_focus else 0, i.symbol))


@app.get("/api/v1/intraday/signal", response_model=IntradaySignalResponse)
def get_intraday_signal(symbol: str = Query("GARAN"), session_date: Optional[str] = Query(None)) -> IntradaySignalResponse:
    """Latest published signal (or the one for `session_date`): levels, morning-move -> forecast grid, champion, numbers."""
    from mdk_trading_oracle.models.intraday_session import GRID

    sym = symbol.strip().upper()
    where = "AND session_date = %(d)s" if session_date else ""
    rows = db.query_pl(
        f"SELECT * FROM gold_intraday_session_signals WHERE symbol = %(s)s {where} ORDER BY session_date DESC LIMIT 1",
        {"s": sym, "d": session_date},
    ).to_dicts()
    if not rows:
        raise HTTPException(status_code=404, detail=f"No intraday signal for {sym}")
    r = rows[0]
    prev = db.query_pl(
        "SELECT close_price FROM silver_daily_stock_summary WHERE symbol = %(s)s AND trade_date = %(d)s", {"s": sym, "d": r["as_of_close"]}
    ).to_dicts()
    grid = [float(x) for x in (r.get("grid_forecast_pct") or [])]
    return IntradaySignalResponse(
        symbol=sym, session_date=str(r["session_date"]), as_of_close=str(r["as_of_close"]) if r.get("as_of_close") else None,
        source=r["source"], candidate=r["candidate"], model=r.get("model"), feature_set=r.get("feature_set"),
        training_window=r.get("training_window"), crowned_on=str(r["crowned_on"]) if r.get("crowned_on") else None,
        crown_hit_rate_pct=_f(r.get("crown_hit_rate_pct")), crown_trades=r.get("crown_trades"),
        buy_level_pct=_f(r.get("buy_level_pct")), sell_level_pct=_f(r.get("sell_level_pct")), sigma_pct=_f(r.get("sigma_pct")),
        win_typ_pct=_f(r.get("win_typ_pct")), win_q75_pct=_f(r.get("win_q75_pct")), loss_typ_pct=_f(r.get("loss_typ_pct")),
        record_hit_rate_pct=_f(r.get("record_hit_rate_pct")), record_trades=r.get("record_trades"),
        record_high_hit_rate_pct=_f(r.get("record_high_hit_rate_pct")), record_high_sessions=r.get("record_high_sessions"),
        record_avg_after_cost_pct=_f(r.get("record_avg_after_cost_pct")),
        grid_morning_pct=[float(x) for x in GRID] if grid else [], grid_forecast_pct=grid,
        grid_high_conviction=[bool(x) for x in (r.get("grid_high_conviction") or [])],
        prev_close=_f(prev[0]["close_price"]) if prev else None,
    )


@app.get("/api/v1/intraday/ledger", response_model=IntradayLedgerResponse)
def get_intraday_ledger(symbol: str = Query("GARAN"), limit: int = Query(250, le=2000)) -> IntradayLedgerResponse:
    """Published signals graded against what happened (LIVE and SIMULATED), newest first, with per-source summaries."""
    from mdk_trading_oracle.models.intraday_session import COST_PCT

    sym = symbol.strip().upper()
    rows = db.query_pl(
        """
        WITH px AS (
            SELECT trade_date, close_price, adj_close_price,
                   LAG(adj_close_price) OVER (ORDER BY trade_date) AS prev_adj
            FROM silver_daily_stock_summary WHERE symbol = %(s)s
        )
        SELECT l.*, px.prev_adj * px.close_price / NULLIF(px.adj_close_price, 0) AS prev_close
        FROM gold_intraday_session_ledger l LEFT JOIN px ON px.trade_date = l.session_date
        WHERE l.symbol = %(s)s ORDER BY l.session_date DESC
        """,
        {"s": sym},
    ).to_dicts()
    summary = []
    for src in ("LIVE", "SIMULATED"):
        rs = [r for r in rows if r["source"] == src]
        tr = [r for r in rs if r["call"] != 0]
        hits = sum(1 for r in tr if r["hit"])
        hi = [r for r in tr if r.get("conviction") == "HIGH"]
        summary.append(IntradayLedgerSummary(
            source=src, sessions=len(rs), trades=len(tr), hits=hits,
            hit_rate_pct=round(100 * hits / len(tr), 1) if tr else None,
            high_sessions=len(hi), high_hit_rate_pct=round(100 * sum(1 for r in hi if r["hit"]) / len(hi), 1) if hi else None,
            avg_gain_after_cost_pct=round(sum(r["call"] * r["actual_pct"] for r in tr) / len(tr) - COST_PCT, 3) if tr else None,
            mae_pp=round(sum(r["abs_error_pp"] for r in rs) / len(rs), 3) if rs else None,
            first_session=str(min(r["session_date"] for r in rs)) if rs else None,
        ))
    items = [IntradayLedgerItem(
        session_date=str(r["session_date"]), source=r["source"], candidate=r.get("candidate"), conviction=r.get("conviction"),
        morning_move_pct=_f(r.get("morning_move_pct")),
        call=int(r["call"]), forecast_pct=_f(r.get("forecast_pct")), actual_pct=_f(r.get("actual_pct")), hit=r.get("hit"),
        abs_error_pp=_f(r.get("abs_error_pp")), open_price=_f(r.get("open_price")), price_1130=_f(r.get("price_1130")),
        close_price=_f(r.get("close_price")), prev_close=_f(r.get("prev_close")),
    ) for r in rows[:limit]]
    return IntradayLedgerResponse(symbol=sym, items=items, summary=summary)


@app.get("/api/v1/intraday/tournament", response_model=IntradayTournamentResponse)
def get_intraday_tournament(symbol: str = Query("GARAN")) -> IntradayTournamentResponse:
    """The standings behind the current daily forecaster: every regression candidate's every-day hit rate in the crowning window."""
    import pandas as pd

    from mdk_trading_oracle.models import intraday_session as ism

    sym = symbol.strip().upper()
    sig = db.query_pl("SELECT session_date, candidate FROM gold_intraday_session_signals WHERE symbol = %(s)s ORDER BY session_date DESC LIMIT 1", {"s": sym}).to_dicts()
    if not sig:
        raise HTTPException(status_code=404, detail=f"No intraday signal for {sym}")
    d = pd.Timestamp(sig[0]["session_date"])
    month_start = pd.Timestamp(d.year, d.month, 1)
    res = db.query_df(
        "SELECT candidate, session_date, forecast_pct, actual_pct FROM gold_intraday_candidate_results WHERE symbol = %s AND session_date < %s",
        (sym, month_start.date()),
    )
    res["session_date"] = pd.to_datetime(res["session_date"])
    st = ism.daily_standings(res, month_start)
    items = []
    for _, r in st.iterrows():
        c = ism.parse_candidate(r["candidate"])
        items.append(IntradayStandingItem(candidate=r["candidate"], model=c["model"], feature_set=c["features"], training_window=c["window"],
                                          sessions=int(r["sessions"]), hit_rate_pct=round(float(r["hit_rate"]) * 100, 1),
                                          mae_pp=round(float(r["mae"]), 3), eligible=bool(r["eligible"]),
                                          is_champion=r["candidate"] == sig[0]["candidate"]))
    return IntradayTournamentResponse(symbol=sym, month_start=str(month_start.date()), crown_sessions=ism.CROWN_SESSIONS,
                                      min_sessions=ism.MIN_CROWN_SESSIONS, standings=items)


@app.get("/api/v1/tertip/ytd-pnl")
def get_ytd_pnl_endpoint(
    symbol: str = Query("THYAO", description="Stock ticker symbol"),
    trade_date: Optional[str] = Query(None, description="Optional target trading session (YYYY-MM-DD)"),
):
    """Return point-in-time Year-to-Date (YTD) PnL breakdown and progression timeline for BofA, BIG5, and KAMU."""
    try:
        return get_stock_ytd_pnl_analytics(symbol=symbol, trade_date=trade_date, db=db)
    except Exception as e:
        logger.error(f"Error computing YTD PnL for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/tertip/ytd-pnl/overview")
def get_ytd_pnl_overview_endpoint(
    trade_date: Optional[str] = Query(None, description="Optional target trading session (YYYY-MM-DD)"),
):
    """Return Year-to-Date (YTD) PnL overview across tracked constituents for BofA, BIG5, and KAMU."""
    try:
        return get_bist30_ytd_pnl_overview(trade_date=trade_date, db=db)
    except Exception as e:
        logger.error(f"Error computing YTD PnL overview: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/viop/decision-radar")
def get_viop_decision_radar(
    as_of_date: Optional[str] = Query(None, description="Optional target session date (YYYY-MM-DD)"),
):
    """Serve the Gold VIOP Two-Engine Decision Radar:
    1. BofA (MLB) Macro Hedge & F_XU030 Pre-Market Evening Gap banner
    2. Pooled Clean-Feature 5D/10D Swing forecasts with A+ / HIGH / WAIT conviction gating
    3. Tactical 11:30 Morning Confirmation triggers + Spot/SSF Carry-Arb decomposition
    """
    from mdk_trading_oracle.data.gold.viop_decision_engine import classify_macro_regime

    try:
        if as_of_date:
            dt_row = db.query_pl(
                "SELECT MAX(as_of_date) AS d FROM gold_viop_swing_forecasts WHERE as_of_date <= %(d)s",
                {"d": as_of_date},
            ).to_dicts()
        else:
            dt_row = db.query_pl("SELECT MAX(as_of_date) AS d FROM gold_viop_swing_forecasts").to_dicts()
        target_dt = dt_row[0]["d"] if dt_row and dt_row[0]["d"] is not None else None
        if target_dt is None:
            return {"status": "empty", "as_of_date": None, "macro": None, "swing_5d": [], "swing_10d": [], "tactical_1130": []}

        dt_str = str(target_dt)
        macro_rows = db.query_pl(
            "SELECT * FROM silver_viop_xu030_macro_daily WHERE trade_date = %(d)s LIMIT 1",
            {"d": dt_str},
        ).to_dicts()
        macro_payload = None
        if macro_rows:
            m = macro_rows[0]
            spot_net = float(m.get("mlb_bist30_spot_net_tl") or 0.0)
            fut_net = float(m.get("mlb_xu030_fut_net_tl") or 0.0)
            hr = float(m.get("mlb_macro_hedge_ratio") or 0.0)
            dte = m.get("xu030_days_to_expiry")
            macro_payload = {
                "trade_date": str(m["trade_date"]),
                "xu030_spot_close": _f(m.get("xu030_spot_close")),
                "xu030_fut_reg_close": _f(m.get("xu030_fut_reg_close")),
                "xu030_fut_eve_close": _f(m.get("xu030_fut_eve_close")),
                "xu030_basis_pct": _f(m.get("xu030_basis_pct")),
                "xu030_annualized_basis_pct": _f(m.get("xu030_annualized_basis_pct")),
                "xu030_excess_basis_pct": _f(m.get("xu030_excess_basis_pct")),
                "xu030_days_to_expiry": int(dte) if dte is not None else None,
                "is_expiry_week": bool(dte is not None and int(dte) <= 5),
                "xu030_roll_ratio": _f(m.get("xu030_roll_ratio")),
                "xu030_eve_return_pct": _f(m.get("xu030_eve_return_pct")),
                "mlb_bist30_spot_net_tl": spot_net,
                "mlb_xu030_fut_net_tl": fut_net,
                "mlb_xu030_eve_net_tl": float(m.get("mlb_xu030_eve_net_tl") or 0.0),
                "mlb_macro_unhedged_flow_tl": float(m.get("mlb_macro_unhedged_flow_tl") or 0.0),
                "mlb_macro_hedge_ratio": hr,
                "macro_regime_label": classify_macro_regime(spot_net, fut_net, hr),
            }

        def _clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for r in rows:
                item = {}
                for k, v in r.items():
                    if k in ("as_of_date", "trade_date", "target_date_end", "calculated_at"):
                        item[k] = str(v) if v is not None else None
                    elif isinstance(v, float) and math.isnan(v):
                        item[k] = None
                    else:
                        item[k] = v
                out.append(item)
            return out

        swing_5d = _clean_rows(
            db.query_pl(
                "SELECT * FROM gold_viop_swing_forecasts WHERE as_of_date = %(d)s AND horizon = '5d' ORDER BY conviction_rank ASC",
                {"d": dt_str},
            ).to_dicts()
        )
        swing_10d = _clean_rows(
            db.query_pl(
                "SELECT * FROM gold_viop_swing_forecasts WHERE as_of_date = %(d)s AND horizon = '10d' ORDER BY conviction_rank ASC",
                {"d": dt_str},
            ).to_dicts()
        )
        swing_5d_bt = _clean_rows(
            db.query_pl(
                "SELECT * FROM gold_viop_swing_backtests WHERE horizon = '5d' ORDER BY trade_date DESC, ABS(pred_return_pct) DESC LIMIT 40"
            ).to_dicts()
        )
        swing_10d_bt = _clean_rows(
            db.query_pl(
                "SELECT * FROM gold_viop_swing_backtests WHERE horizon = '10d' ORDER BY trade_date DESC, ABS(pred_return_pct) DESC LIMIT 40"
            ).to_dicts()
        )
        tactical_1130 = _clean_rows(
            db.query_pl(
                "SELECT * FROM gold_viop_tactical_signals WHERE as_of_date = %(d)s ORDER BY ABS(base_eod_score) DESC",
                {"d": dt_str},
            ).to_dicts()
        )
        return {
            "status": "ok",
            "as_of_date": dt_str,
            "macro": macro_payload,
            "swing_5d": swing_5d,
            "swing_10d": swing_10d,
            "swing_5d_backtest": swing_5d_bt,
            "swing_10d_backtest": swing_10d_bt,
            "tactical_1130": tactical_1130,
        }
    except Exception as e:
        logger.error(f"Error serving VIOP decision radar: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── WebSocket Real-Time Channel ───────────────────────────────────────────────

@app.websocket("/api/v1/stream")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket stream for real-time market ticks, candle completions, and order flow alerts."""
    await websocket.accept()
    logger.info("WebSocket client connected.")
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_json({"type": "ack", "message": f"Subscribed: {data}"})
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
