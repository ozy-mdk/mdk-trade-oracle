# MDK Trading Oracle — Repository Rules & Operating Guidelines

## 1. Core Project Mission
The primary objective of **MDK Trading Oracle** is to analyze and track institutional order flows on Borsa Istanbul (BIST)—specifically **Bank of America (BofA / clearing code `MLB`)**—to detect institutional accumulation/distribution patterns, algorithmic footprints, and volume surges, and translate them into **actionable trading signals and concrete decision items for individual traders**.

---

## 2. Collaborative Interaction & Modeling Workflow
Our development philosophy follows a disciplined, collaborative workflow:
1. **Plan Together First**: Before implementing any new model, pipeline expansion, or architectural change:
   - Discuss and formulate the quantitative rationale, microstructure dynamics, feature clusters, and trade playbooks together.
   - Outline the plan, candidate models, and verification strategy clearly.
2. **Align on the Approach**: Solicit feedback, refine assumptions, and resolve any design questions.
3. **Execute ("Let's Go!")**: Once the plan is confirmed, proceed with full-speed execution, including:
   - Zero-leakage feature extraction
   - Walk-forward candidate arena evaluation
   - Production pipeline & interactive Jupyter notebook integration
   - Automated tests (`pytest`), linting (`ruff`), and Git sync (`develop` / `main`).

---

## 3. System Architecture (Medallion Lakehouse)
A high-performance lakehouse powered by **PostgreSQL 16 + TimescaleDB + Polars + Python 3.9 on Apple Silicon M5 Mac Pro**:

- **Bronze Layer (`bronze_raw_trades`, `bronze_central_bank_rates`, `bronze_tcmb_mpc_meetings`, `bronze_dividends`, `bronze_bist_index_benchmarks`, `bronze_corporate_actions`, `bronze_bist30_membership`, `bronze_bist30_changes`, `bronze_bist30_stock_periods`, `bronze_instruments`, `bronze_brokers`)**:
  - Exact tick-by-tick executed trades (microsecond timestamps, buyer/seller broker clearing IDs) stored in a TimescaleDB Hypertable with columnar compression.
  - Official Central Bank (TCMB) 1-Week Repo policy interest rates, rate changes, and decision day flags.
  - Official BIST 30 (`XU030`) benchmark historical OHLCV data.
  - Historical corporate actions (stock splits, rights issues, ticker symbol changes).
  - BIST 30 index membership snapshots, quarterly rebalancing changes, and continuous stock periods.
  - Dimension reference tables for all tracked equities and brokerages.
- **Silver Layer (`silver_candles_1m`, `silver_candles_5m`, `silver_candles_1d`, `silver_corporate_action_adjustment_periods`, `silver_daily_broker_summary`, `silver_daily_broker_overview`, `silver_daily_stock_summary`, `silver_daily_sector_summary`, `silver_daily_macro_rates`, `silver_daily_benchmark_index`, `silver_bofa_historical_flow_thresholds`, `silver_intraday_broker_window_summary`, `silver_intraday_sector_window_summary`)**:
  - Continuous aggregate hypertables (`silver_candles_1m`, `silver_candles_5m`, `silver_candles_1d`) computing sub-millisecond OHLCV, volume, and BofA institutional net turnover for the React candlestick frontend.
  - Cleaned, daily aggregated broker turnarounds, buy/sell volume, net flow (TL), and VWAP prices.
  - Precision corporate action adjustment periods (`silver_corporate_action_adjustment_periods`) providing continuous `quantity_factor` and `canonical_symbol` mappings with zero monetary distortion ($\text{Turnover TL} = \text{Conserved}$).
  - Adjusted prices and returns enriched directly in `silver_daily_stock_summary` (`adj_close_price`, `adj_daily_return_pct`, `adj_market_vwap`, `adj_total_volume`, `adj_bofa_total_vwap`).
  - Daily macroeconomic interest rates enriched with days elapsed since last MPC rate hike/cut, rate change deltas, rate spreads vs 30-day mean, and daily carry costs.
  - Daily BIST 30 benchmark metrics including rolling 5-day / 20-day returns, 20-day historical volatility, trend relative to 20-day SMA, and BIST 30 shock regimes (`is_shock_day`, `shock_type` POSITIVE/NEGATIVE >= 3%, `days_since_last_positive_shock`, `days_since_last_negative_shock`).
  - Empirical flow percentile profiles (`silver_bofa_historical_flow_thresholds` across 27 scopes: 1 Macro ALL + 26 BIST sectors) computing $P_{25}, P_{50}, P_{85}$ for positive buy flows and negative sell flows.
  - Institutional FIFO Tertip Mechanism (`INTRADAY_MATCHED_FIFO_V1` across 7 institutions: `MLB`, `IYM`, `YKR`, `AKM`, `GRM`, `ZRY`, `TRA`):
    - `silver_broker_fifo_daily`: Historical point-in-time time-series logging daily matched flow, intraday PnL, residual flow, carry FIFO realized PnL, open stock inventory, average unit cost, and MTM valuation for every session $T$.
    - `silver_broker_fifo_lot_entries`: Permanent immutable lot creation records (`opened_quantity`, `opened_value_tl`, `opened_unit_cost`).
    - `silver_broker_fifo_lots`: Currently open FIFO lots as of the latest completed session.
    - `silver_broker_fifo_lot_realizations`: Audited closure events logging partial/full lot exits and realized PnL.
    - `silver_broker_fifo_lot_lifecycle`: Open-to-close lifecycle summary view.
  - Daily sector breadth and 5-window intraday execution splits in Turkish Time (TRT): `Window 1` (day_start) opening 09:55-10:30, `Window 2` (first_reaction) 10:30-11:30, `Window 3` (midday_followup) 11:30-14:30, `Window 4` (afternoon_reaction) 14:30-16:00, `Window 5` (closing_session) closing 16:00-18:15.
  - **Turkish Timezone Mandate**: All data, window partitions, log outputs, and database models operate strictly in **Turkish Time (`Europe/Istanbul` / TRT / UTC+3)** with no Central European Time (CET/CEST) or UTC conversions.
- **Gold Layer (`gold_institutional_daily_signals`, `gold_tertip_daily_forecasts`, `gold_tertip_walk_forward_backtests`) & Institutional Predictive Hub**:
  - Feature-engineered rolling 5-day / 20-day institutional accumulation metrics and BofA flow Z-scores persisted to `gold_institutional_daily_signals`.
  - **`gold_tertip_daily_forecasts`**: Daily constituent snapshot persisting live T+1 forecast, target price, expected return %, price range bounds `[price_low, price_high]`, stance, playbook, champion type, hit rate %, training lookback sessions, and crowned horizon (`3m`, `6m`, `12m`).
  - **`gold_tertip_walk_forward_backtests`**: Audited 90-session T+1 track; each session is graded with the forecast that the champion in force made at the previous close (no row is ever re-created by a model that saw its outcome).
  - **Honest re-crowning tables (`gold_tertip_multi_horizon_candidates`, `gold_tertip_multi_horizon_crowns`)**: every tournament candidate's point-in-time forecasts (1D and 3D-30D) and one champion per stock / horizon / month, crowned on the month's first trading day from realized outcomes only (`data/gold/tertip_multi_horizon_crowning.py`). Backfill: `scripts/backfill_multi_horizon_crowning.py`.
  - **Institutional Tertip ML Forecaster (`TertipMLForecaster`)**: Live predictive engine powered by 21 lean microstructure features, point-in-time FIFO inventory tracking, intraday matched volume, carry FIFO PnL, carry costs, macro rates, benchmark index momentum, systemic regime shock distance, aggregate institutional net flow, piecewise sample weighting on extreme moves ($|\Delta| \ge 1.0\%$ and $\ge 2.0\%$), and zero-leakage Prophet univariate baseline expectations.
  - **Walk-Forward Tournament Arena**: 75 candidates (LightGBM, Ridge, XGBoost, Bayesian Ridge, Huber x 3M-24M lookbacks x 3 feature modes), re-crowned monthly inside the gold job on outcomes realized before the crowning date; Prophet is shown as a fixed baseline. The former ad-hoc tournament scripts and crowned yaml files were removed (they crowned on the displayed sessions).
  - **Trader Workstation Modules**:
    - **Predicted Opportunity Actions (`OpportunityActionsDashboard.tsx`, `GET /api/v1/tertip/opportunities`)**: Pre-market tactical radar ranking highest upside and downside opportunities across all 30 BIST 30 constituents with tiered conviction badges (`★ High Conviction`), visual bidirectional return gauges, quick filters, and one-click launch.
    - **Gold Predictive Hub (`OracleHubDashboard.tsx`, `GET /api/v1/tertip/ml-forecast`, served from gold only)**: Single-stock deep dive with live T+1 signal cards, dynamic horizon badges (`3M`, `6M`, `12M`), 90-session audited ledger with always-UP / always-DOWN baselines, and institutional playbooks (`SQUEEZE_LONG`, `MOMENTUM_EXPANSION`, `BUY ABSORPTION REBOUND`, `STRONG SELL PRESSURE`, `LIQUIDITY_FADE`, `DEFENSE_SUPPORT`).

---

## 4. Institutional Machine Learning Forecasting Blueprint & Standards

The predictive architecture is centered around the **Tertip Machine Learning Forecaster**, translating microstructural order flow into high-conviction decision items:

1. **Tertip Microstructure & Inventory Foundation**:
   - Volume alone does not disclose institutional intent. By tracking the **`INTRADAY_MATCHED_FIFO_V1`** mechanism across institutions (`MLB`, `IYM`, `YKR`, `AKM`, `GRM`, `ZRY`, `TRA`), the model distinguishes between intraday scalping/market making and strategic carry inventory accumulation/liquidation.
   - Captures inventory saturation, cost basis spread, and carried unrealized PnL to forecast liquidation pressure, short squeezes, and defense accumulation.
2. **21 Lean Zero-Leakage Features**:
   - All predictive features are computed **strictly from prior completed windows / $T-1$ Close data**. Future session information never leaks into training or feature sets.
   - The training lookback dynamically anchors backwards according to the crowned horizon: 3M (63 sessions), 6M (126 sessions), or 12M (252 sessions).
   - Core lean feature set:
     - *Tertip Inventory Dynamics*: `feat_tertip_inventory_flow_yesterday_tl`, `feat_tertip_unrealized_pnl_yesterday_tl`, `feat_tertip_carry_pnl_yesterday_tl`, `feat_tertip_intraday_pnl_yesterday_tl`.
     - *Aggregate Net Flow & Execution*: `feat_total_inst_net_share_today` (aggregate institutional net flow as % of turnover), execution breakdown shares for MLB, BIG5, KAMU.
     - *Macro Rates, Regime Shocks & Carry Costs*: `feat_macro_repo_rate_pct`, `feat_macro_daily_carry_cost_bps`, `feat_days_since_pos_shock`, `feat_days_since_neg_shock`.
     - *Benchmark Index & Univariate Prior*: `feat_bist30_volatility_20d_pct`, `feat_bist30_trend_vs_20d_sma_pct`, `feat_prophet_ret_today_pct`.
     - *Calendar Dynamics*: `feat_day_of_week`, `feat_is_monday`, `feat_is_friday`.
3. **Walk-Forward Model Tournament & Unified Recency-Weighted Selection Rules**:
   - **Honesty rules (2026-10-25):** champions are crowned monthly from earlier sessions only and graded only after their crowning date; every displayed hit rate is shown next to always-UP and always-DOWN on the same sessions, and a model has an edge only if it beats both. Production selection = option-1 recency score (0.5 x last 30 + 0.3 x 30-60 + 0.2 x 60-90 graded sessions), tie-break last-30 hit rate then recency-weighted MAE; 3D-30D crown family first (`models/horizon_crowning.py`). The criteria below describe the loss reported alongside.
   - The tournament arena crowns champions across all predictive models (Multi-Horizon 3D, 5D, 10D, 15D, 30D and Next-Day T+1) strictly minimizing 3-criteria composite tournament loss:
     1. **Percentage of Directional Hits (`hit_rate_pct`)**: Out-of-sample sign accuracy against the calibrated +-0.25% (25 bps) market consolidation deadband.
     2. **Percentage Error on Directional Hits (`hit_mae_pct`)**: Measures price calibration precision on winning calls (e.g. predicting +0.5% when realized is +1.5% vs +10.0%).
     3. **Percentage Error on Directional Misses (`miss_mae_pct`)**: Measures downside risk and capital protection on bad signals (e.g. predicting +0.5% when realized is -0.5% vs -5.0%).
   - **Unified Recency Weighting**:
     - *Multi-Horizon Swings (3D to 30D)*: Evaluation weights scale linearly across out-of-sample sessions:
       `eval_weights = np.linspace(0.5, 1.5, total_evals) / mean(eval_weights)`
       `Tournament Loss = (100.0 - weighted_hit_rate_pct) + 1.0 * hit_mae_pct + 2.5 * miss_mae_pct`
     - *Next-Day Tactical (T+1)*: Anchored strictly to the trailing 30 completed sessions (`tournament_loss_30d`), rewarding significant moves (>= 1.0%) and big moves (>= 2.0%) while penalizing false alarms.
     - *Calendar Dynamics*: Ingestion of `feat_is_monday`, `feat_is_friday`, and `feat_day_of_week` captures Monday opening gap absorption and weekend de-risking.
   - Candidate models benchmarked: `BayesianRidge`, `Huber`, `LightGBM`, `XGBoost`, and `Ridge` against `Prophet` baseline.
4. **Volatility Calibration & Sample Weighting Scheme**:
   - Solves the incidence inequality where quiet days outnumber big move days (|Delta| >= 1.0% and >= 2.0%) by applying piecewise sample weights during training:
     - Quiet days (|Return| < 1.0%): `0.75x`.
     - Significant moves (1.0% <= |Return| < 2.0%): `2.50x`.
     - Extreme moves (|Return| >= 2.0%): `3.00x`.
   - Increases sensitivity to breakout sessions without inflating false positives on quiet sessions.
5. **Actionable Trader Playbooks & Dynamic Thresholds**:
   - Translates predicted flows into actionable context blueprints:
     - **`SQUEEZE_LONG`**: Strong positive flow expectation with heavy competitor delta — follow aggressive opening accumulation.
     - **`MOMENTUM_EXPANSION`**: Extreme opening accumulation — institutional momentum continuation.
     - **`BUY ABSORPTION REBOUND`**: Buying flow absorbing heavy retail selling pressure — expect sharp mean reversion bounce.
     - **`STRONG SELL PRESSURE`**: Aggressive institutional distribution — reduce long exposure or enter tactical short.
     - **`LIQUIDITY_FADE`**: High negative flow with deep unrealized gains — expect profit-taking and fade intraday dips.
     - **`DEFENSE_SUPPORT`**: Underwater carried inventory with positive flow — institutional defense accumulation.
     - **`NEUTRAL_WAIT`**: Sub-threshold flow — wait for intraday confirmation.
6. **Stochastic Risk Engine (`models/stochastic_risk.py`) — Price Bands & Trade Probabilities**:
   - Direction comes from the ML tournament; *dispersion* comes from this engine. All `price_low` / `price_high` bands (T+1 and 3D-30D) and the `risk_profile` JSONB payload in `gold_tertip_daily_forecasts` / `gold_tertip_multi_horizon_forecasts` are produced here.
   - **Conditional Volatility**: GJR-GARCH(1,1) with Student-t innovations on close-to-close log returns of `adj_close_price` (3-year fit window), EWMA (lambda = 0.94) fallback. Horizon variance follows the mean-reverting GARCH term structure, never flat `sqrt(n)` or open-to-close volatility.
   - **Filtered Historical Simulation**: Monte Carlo paths bootstrap each stock's own standardized GARCH residuals (empirical jumps and fat tails). Terminal prices are re-centred so the mean matches the risk centre (Ito-consistent; median carries the volatility drag).
   - **Risk Centre Shrinkage**: The distribution is centred at `center_shrinkage * expected_return_pct`, where `center_shrinkage` is the out-of-sample slope of realized on predicted returns from the audited ledgers. Target/stop first-passage odds are still measured against the ML target price.
   - **Conformal Calibration**: `config/volatility_calibration.yaml` stores per-horizon `scale` and `center_shrinkage` fitted on the backtest ledgers so nominal 90% bands realize ~90% coverage. Re-run `scripts/calibrate_volatility_bands.py` after tournament re-crowning.
   - **Trader Outputs (`risk_profile`)**: 90% band, median price, `p_up_pct` / `p_down_pct` / `p_flat_pct` beyond the deadband, 1-sigma adverse `stop_price`, `p_target_before_stop_pct`, `expected_shortfall_95_pct`, next-session and horizon sigma.
   - Not used: short-rate models (Vasicek / CIR / Hull-White — TCMB policy rate is a decision-driven step function) and option-calibrated Heston / Black-Scholes delta hedging (no liquid BIST single-stock options surface).
7. **Multi-Horizon Swing Forecasting Architecture (3D, 5D, 10D, 15D, 30D)**:
   - **Tournament policy (`config/tournament_policy.yaml`, since 2026-10-25):** all stocks use the validated feature set per horizon (below). A staged per-stock feature choice (stage 1 model + window, stage 2 feature set) is implemented and can be enabled per stock via `priority_stocks`, but tested worse than the fixed per-horizon sets (selection noise; handoff §0.8).
   - **Per-horizon feature policy (since 2026-10-25 / 2026-11-01):** 1D / 3D add event-calendar features (TCMB MPC distance, ex-dividend distance / yield, BIST 30 rebalancing), 5D / 10D add BIST 30 regime-conditional mean reversion without `price_vs_sma50`, 15D excludes 63-session lookbacks, 30D unchanged (`data/silver/event_regime_features.HORIZON_POLICY`). Tested on the honest zero-leakage track across the 6 focus stocks: +1.7 to +3.3 pp hit rate improvements, THYAO 10D +18.9 pp, YKBNK 3D +15.6 pp, ASELS 5D +13.3 pp, and MAE halved via conditional volatility sizing (`docs/RESEARCH_HANDOFF_2026-10.md` §0.8–§0.9).
   - **Honest monthly re-crowning (since 2026-10-25).** On the first trading day of each month the tournament
     crowns one champion per stock and horizon using only outcomes realized before that day
     (`data/gold/tertip_multi_horizon_crowning.py`, `models/horizon_crowning.py`). The displayed 90-session track
     grades every session with the champion in force that day, never a later one; the live forecast uses the current
     month's champion. Every hit rate is shown next to **always-UP and always-DOWN** on the same sessions; a model has
     an edge only if it beats both. Never display a crowning window as a track record.
   - **Direct Forecasting Specialists vs Recursive Chaining**: Every forward horizon (3D, 5D, 10D, 15D, 30D) is an independent specialist trained directly on actual, verified market data up to session T Close. This completely avoids compounding error and hallucination loops inherent in recursive/chained forecasting.
   - **Zero-Drift Target Demeaning (Eliminating Secular Trend Bias)**:
     - *Failure Mode*: During multi-quarter secular bull markets (e.g. ASELS surging +530% from 71 TL to 375 TL), raw multi-day forward returns average +3% to +5% per window. Unadjusted regression models learn a structural upward intercept, persistently forecasting BUY (+8% to +10%) into cycle tops and cascading corrections.
     - *Correction Formula*:
       y_train = y_train_raw - mean(y_train_raw)
     - *Quantitative Rationale*: Demeaning centers historical training targets strictly around 0.0%. The model is forced to explain abnormal alpha from institutional order flows (BofA MLB net share, FIFO carry PnL, institutional divergence) rather than riding historical drift. When institutions distribute, predictions drop below zero into negative territory (SELL), preventing false buy traps.
     - *Empirical Impact*: ASELS 10D hit rate surged from 45.0% to 60.0% (loss dropped from 92.26 to 72.34); ASELS 5D hit rate jumped to 70.0% (42/60 hits); AKBNK 10D preserved top-tier 81.7% hit rate; YKBNK 10D recent win rate jumped from 35.0% to 75.0%.
   - **Institutional Flow Divergence & Rollover Features**:
     - Fast vs slow flow divergence (`feat_mlb_flow_divergence_3d_10d`, `feat_inst_flow_divergence_5d_10d`) and momentum rollover (`feat_ret_rollover_3d_10d`) detect smart money distributing into retail rallies.
   - **Lean Feature Space Principle**:
     - Rigorous empirical ablation confirms that adding collinear intraday ratio features (e.g. Window 5 urgency, VWAP stretch) to short lookbacks introduces noise and dilutes core institutional flow signals. Preserving the lean 21-25 feature set produces superior out-of-sample generalization.
8. **Interactive Research & Serving Standards**:
   - Clean, professional presentation with zero excessive emojis.
   - Frontend Predictive Hub and Opportunity Actions radar display 30-Day performance ledgers, directional hit tally pills, backtest visualizers, and live T+1 opportunity ranking.

---

## 5. Portable Storage & Directory Separation
To allow seamless portability across different team members' local machines:

- **Source Code (Repository Root)**: `./` (where `pyproject.toml`, `src/`, `config/`, `notebooks/`, `scripts/` reside).
- **External Data Lakehouse (Configurable & Portable)**:
  - Default path: `~/data/mdk_oracle/` (or configured via `DATA_DIR` in `.env`).
  - Raw Landings:
    - BIST Trades: `~/data/mdk_oracle/00_raw_data/<year>/<month>/raw_csv/**/*.csv`
    - Central Bank Rates: `~/data/mdk_oracle/00_raw_data/central_bank_interest_rates/**/*.*` (`.xlsx`, `.xls`, `.csv`, `.parquet`)
  - Database: PostgreSQL 16 + TimescaleDB (`PG_HOST`, `PG_PORT`, `PG_DATABASE`, `PG_USER` in `.env`).
  - **Rule**: Never hardcode absolute user-specific home paths (e.g. `/Users/ozkanyildirim/`). Always use `Path.home() / "data" / "mdk_oracle"` or `get_settings().data_dir`.

---

## 6. Full Historical Dataset & Apple Silicon M5 Mac Pro Architecture
- **Full History Scope**: Powered by the **Apple Silicon M5 Mac Pro**, the platform hosts the complete historical dataset spanning **2022 to 2026+ (2.2+ Billion executed trades, 4.5+ years of daily and intraday order flow)**, along with full Central Bank interest rate history (1,180+ policy sessions) and BIST 30 benchmark OHLCV series.
- **Hardware Acceleration**: Takes full advantage of the M5 Mac Pro's high-bandwidth unified memory architecture, multi-core SIMD processing, and TimescaleDB columnar compression policies.
- The pipeline supports continuous ingestion of new daily and monthly raw trade dumps under `00_raw_data/<year>/<month>/raw_csv/` and Central Bank policy updates under `00_raw_data/central_bank_interest_rates/`.
- **Idempotent Upserting**: Central Bank files are upserted (`ON CONFLICT DO UPDATE`) to preserve historical series while updating new rates.
- **Continuous Forward-Fill Sync**: When market trading dates advance beyond the latest CBRT file, the pipeline forward-fills the latest known rate (`is_forward_filled = TRUE`) so daily models never have date gaps.
- Use `--sync-catalog` during ingestion to auto-discover any new stock tickers or broker codes.

---

## 7. Concurrency & Serving Rules
- **Virtual Environment**: Always use `.venv` at project root:
  - Binary path: `.venv/bin/python`, `.venv/bin/pytest`, `.venv/bin/ruff`
  - Jupyter Kernel: `Python 3.9 (mdk-trading-oracle)`
- **Multi-User PostgreSQL MVCC Concurrency**:
  - PostgreSQL eliminates single-writer file lock bottlenecks.
  - High-throughput parallel reads and writes run simultaneously without collisions:
    - Batch pipelines and model trainers write to hypertables using binary `COPY` protocol.
    - React frontend and FastAPI asynchronously serve candlestick charts from continuous aggregate views (`silver_candles_5m`).
    - Multiple Jupyter notebooks query analytical data concurrently without blocking.


---

## 8. Key CLI & Pipeline Commands
- **Full Lakehouse Pipeline**:
  ```bash
  .venv/bin/python scripts/run_pipeline.py --target all
  # Or with catalog auto-sync:
  .venv/bin/python scripts/run_pipeline.py --target all --sync-catalog
  ```
- **Central Bank Rates Ingestion & Market Sync**:
  ```bash
  .venv/bin/mdk-oracle load-rates
  ```
- **Corporate Actions Ingestion & Share Adjustment Periods**:
  ```bash
  .venv/bin/mdk-oracle load-corporate-actions
  ```
- **BIST 30 Membership Ingestion & Dynamic Constituent Tracking**:
  ```bash
  .venv/bin/mdk-oracle load-bist30
  ```
- **Event Calendar (TCMB MPC meetings, ex-dividend dates)**:
  ```bash
  .venv/bin/python scripts/load_event_calendar.py [--refresh-dividends]
  ```
- **Honest Re-Crowning Backfill (1D + 3D-30D candidates, monthly crowns, then gold)**:
  ```bash
  .venv/bin/python scripts/backfill_multi_horizon_crowning.py [--symbols ...] [--workers 16]
  ```
- **Stray Bronze Day Repair (restore partial bronze days from the raw export, rebuild silver)**:
  ```bash
  .venv/bin/python scripts/repair_stray_bronze_days.py           # dry run
  .venv/bin/python scripts/repair_stray_bronze_days.py --apply
  ```
- **Daily Gold Layer Execution (Institutional Signals)**:
  ```bash
  .venv/bin/python scripts/run_pipeline.py --target gold
  ```
- **VIOP Futures Bronze & Silver Ingestion (30 BIST 30 SSFs + `F_XU030`)**:
  ```bash
  .venv/bin/python scripts/load_viop.py [--workers 8] [--bronze-ticks-since 2026-10-01]
  ```
- **Gold VIOP Two-Engine Decision System (5D/10D Pooled Contest + 11:30 Tactical)**:
  ```bash
  .venv/bin/python scripts/run_viop_gold.py
  ```
- **Stochastic Risk Band Calibration (after tournament re-crowning)**:
  ```bash
  .venv/bin/python scripts/calibrate_volatility_bands.py            # report + write config/volatility_calibration.yaml
  .venv/bin/python scripts/calibrate_volatility_bands.py --dry-run  # coverage report only
  ```
- **Inspect & Sync Data Catalogs**:
  ```bash
  .venv/bin/python scripts/prepare_data_catalog.py         # Visual Dry-Run
  .venv/bin/python scripts/prepare_data_catalog.py --sync  # Sync to config/*.yaml
  ```
- **Run Tests & Linting**:
  ```bash
  .venv/bin/pytest
  .venv/bin/ruff check .
  ```

---

## 9. Primary Market Participants & Universe
- **Primary Institutional Target**: **Bank of America (BofA) [Clearing Code: `MLB`]** — algorithmic execution and high-impact institutional flow.
- **Domestic Major Banks**: `IYM` (İş Yatırım), `YKR` (Yapı Kredi), `AKM` (Ak Yatırım), `GRM` (Garanti BBVA), `ZRY` (Ziraat), `DZY` (Deniz), `VKY` (Vakıf), `HLY` (Halk).
- **Equities Universe**: 45 liquid BIST stocks (BIST 30 + liquid BIST 50).

---

## 10. Agentic News Layer & Documentation Rule
- **Read `docs/AGENTIC_DECISIONS.md` first.** It holds the current state, every decision with its evidence, and how to switch LLM provider. `docs/AGENTIC_3FORCES_NEWS_ARCHITECTURE.md` explains the mechanics.
- **Document as you go, for any agent.** Record decisions and implementation in the repo in the same change as the code. Agent specs, prompts and model choices live in repo files (`.agents/`, `config/agents.yaml`, `config/agents/prompts/`), never only in a tool's session folder or private memory.
- **Provider-neutral LLM access.** Code calls `agents/providers.py`, and everything provider-specific is in `config/agents.yaml`.
- **Shadow mode.** News signals reach a forecast only through `forecast_layer` in `config/agents.yaml`, and only after being graded on the production base (D-023).
- **Gold bundle.** `scripts/generate_timestral_gold_bundle.py` builds a candidate and compares it with what is published; `--publish` makes it live.

---

## 11. VIOP Futures Medallion Layer & Two-Engine Decision System (2027-01-01)
- **Isolated Bronze & Silver VIOP Tables** (`data/bronze/viop_schema.py`, `data/silver/viop_schema.py`, `data/viop/pipeline.py`):
  - `bronze_viop_trades` (hypertable, 7-day chunks, naive TRT timestamps, multipliers `100` for SSFs / `10` for `XU030`) + `bronze_viop_ingestion_log`.
  - `silver_viop_daily_summary` (strictly separates regular `< 18:30`, evening `>= 19:00`, and pre-open `< 09:55 TRT`; computes annualized basis vs Spot & TCMB repo `excess_basis_pct`, `days_to_expiry`, `roll_ratio`, and unhedged `BIG5`/`MLB` directional flows).
  - `silver_viop_daily_broker_summary` (broker-level Spot vs SSF cash-and-carry arbitrage decomposition: `combined_directional_flow_tl`, `hedge_ratio`).
  - `silver_viop_xu030_macro_daily` (`F_XU030` vs BIST 30 aggregate Spot macro hedge ratio, excess basis, evening session return, pre-open drift).
- **Gold VIOP Two-Engine Decision System** (`data/gold/viop_decision_engine.py`, wired into `MedallionPipeline.run_gold()`, zero news features):
  - **Engine 1 (`gold_viop_swing_forecasts`, `gold_viop_swing_backtests`)**: 12 clean stationary Spot+VIOP features trained pooled across all 30 BIST 30 stocks for `5d` and `10d`, with honest monthly pooled crowning (`Ridge`, `Huber`, `LightGBM`, `Ensemble`) and causal high-conviction gating (`A+` = Top 15%, `HIGH` = Top 30%, `WAIT` = bottom 70%).
  - **Engine 2 (`gold_viop_tactical_signals`)**: Conditional `11:30 -> Close` triggers combining stock `MLB` Z-score + VIOP `MLB` Macro Unhedged Z-score (`BIST 30 Spot + F_XU030`), plus Pre-Market `F_XU030` evening gap entry tags (`FADE_REBOUND_ENTRY` vs `GAP_CHASING_CAUTION`).
- **Serving**: `GET /api/v1/viop/decision-radar` rendered in `frontend/src/components/ViopDecisionPanel.tsx` atop `OpportunityActionsDashboard.tsx`.
