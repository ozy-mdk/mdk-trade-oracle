# Agentic Layer: Decision Log and Handoff

Read this first if you are picking up this work, with any tool or agent. Add a new entry in the same change as the code it describes. Do not rewrite old entries; supersede them with a new one.

## Current state (2026-11-01)

| Part | Status | Where |
|---|---|---|
| Headline store | Append-only; runs when the daily job is run | `bronze_news_headlines`, `data/bronze/news.py` |
| Keyword scoring and regimes | Research only | `scripts/agents/score_agentic_news_regimes.py`, `silver_news_regimes_daily` |
| LLM labels (including political scores) | Shadow mode: stored, never used by a forecast | `agents/news_classifier.py`, `silver_news_llm_labels`, `agent_llm_runs` |
| Political events | Calendar and event study; no forecast use | `config/political_events.csv`, `bronze_political_events`, D-018 |
| Forecast gate | `flow_only` is live for the 6 focus stocks | `models/three_forces_gate.py`, `config/agents.yaml` |
| API and UI | Live | `GET /api/v1/tertip/news-regime`, `frontend/src/components/NewsRegimePanel.tsx` |
| Daily schedule | Installed on the user's Mac at 20:00 local time. The 07:30 run takes effect when the user re-runs the installer. Machine-specific: run the installer on any other machine | Daily job section |
| Published forecasts | All 29 stocks with research frames: 1D market-stress layer with stock selection, stock selection at all horizons, size-only layer at 5D-15D, political sets in 15D and 30D crowning (7 stocks so far), news gate at 5D and 10D for the focus 6 | D-023 to D-027 |

## Switching provider

Everything provider-specific is in `config/agents.yaml`. Prompts are in `config/agents/prompts/` and contain no provider assumptions.

1. Install and log in to the other CLI.
2. In `config/agents.yaml`, check that provider's `args`, output paths and model names against its real output. The `gemini_cli` entry is an untested template.
3. Run `.venv/bin/python scripts/agents/label_news_shadow.py --provider gemini_cli --limit 5`.
4. Compare with `.venv/bin/python scripts/agents/compare_news_labels.py`. Labels are keyed by provider and model, so nothing is overwritten.
5. Set `active_provider` and change that provider's `status` to `tested`.

A provider must accept the prompt on stdin and print JSON. `structured_output_path` is optional: without it, JSON is parsed from `text_output_path`, and `news_classifier.validate_labels` rejects any batch that does not contain exactly one valid result per headline.

## Daily job

`scripts/agents/run_daily_news.sh` runs harvest, scoring and live-only labeling. `scripts/agents/install_daily_schedule.sh` installs it as a macOS launchd job at 07:30 and 20:00 local time; `--remove` uninstalls it. The job runs only while the Mac is awake and logged in; missed days can lose headlines from the point-in-time record. Logs go to `<DATA_DIR>/logs/agentic_news_daily.log`.

Newer headlines stay stored but count toward no session until `silver_daily_stock_summary` contains that session, so market data must keep loading.

## Decisions

### D-001: There was no LLM in the original "agentic" system
**Finding.** Scoring was keyword rules in Python. The `three-forces-news-analyst` spec lived in a Gemini session folder outside the repo and no code called it. **Decision.** Say so plainly, and keep agent specs in the repo (`.agents/agents/`).

### D-002: The original EVAL-90 result is not out-of-sample
**Finding.** The rules and keywords were written while studying the ASELS crisis inside that window. The keyword lists contained literal fragments of headlines from it. **Decision.** Removed those fragments. Relabeled the window "last 90 sessions" with a warning in the script and UI. The earlier "ASELS 10D 50% to 83.3%" claim must not be quoted as a track record.

### D-003: The gate defaults to `flow_only`
**Evidence** (`scripts/experiments/experiment_agentic_3forces_news.py`, 6 focus stocks, hit rates):

| Horizon | PRE-90 off / flow / flow+news | Last 90 off / flow / flow+news |
|---|---|---|
| 5D | 52.50 / 52.67 / 52.67 | 61.11 / 61.67 / 62.22 |
| 10D | 54.21 / 54.82 / 54.74 | 64.44 / 65.00 / 65.37 |
| 15D | 60.65 / 61.20 / 61.20 | 71.48 / 71.85 / 71.67 |

**Decision.** Keyword news adds nothing measurable beyond flow where news can be tested. Only about 2% of stock-sessions before the last 90 sessions have any news. `flow_news` remains available in config.

### D-004: Do not extend the flow rules beyond the 6 focus stocks
**Evidence** (`scripts/experiments/experiment_three_forces_rule_audit.py`, 29 stocks, 2022-2026). A rule makes one constant call, so it is compared with the same call on all sessions of the same stocks (lift). Rows at different horizons reuse the same firing events.

| Split | Rule | Firings per horizon | Lift, 5D / 10D / 15D (pp) | Independent-call lift (pp) |
|---|---|---|---|---|
| Other 23 stocks, all dates | Bearish | 196 | +2.0 / -3.6 / -1.2 | +0.2 / -10.5 / -2.3 |
| Other 23 stocks, all dates | Bullish | 271-279 | +0.4 / -2.4 / +0.5 | +2.8 / +1.9 / +5.3 |
| Focus stocks before 2026 | Bearish | 20 | +21.4 / +18.7 / +26.2 | +14.7 / +33.7 / +27.9 |
| Focus stocks before 2026 | Bullish | 17 | -3.4 / +6.6 / +33.8 | +5.2 / +3.5 / +31.9 |

On the other 23 stocks, mean returns after a bearish firing were above those stocks' normal returns, and after a bullish firing were below them. **Decision.** The rules do not generalize. The focus-stock lift rests on 12-13 independent calls and those stocks were chosen before the rules were written, so it is at best a weak signal. `scripts/generate_timestral_gold_bundle.py` covers only those 6 stocks; the rules must not spread further without new evidence.

### D-005: Headlines are append-only with frozen timing
**Why.** The harvest used to overwrite its file with whatever Google returned that day. Google also turns exact timestamps into date-only placeholders after about 3 days, so an article's session could change between runs. **Decision.** `bronze_news_headlines` freezes publication time and precision at first sight. Later harvests update only `last_seen_at_trt`.

### D-006: Sessions are mapped when reading, not when storing
**Why.** Mapping at harvest needs a calendar that may not yet contain the next session, which silently dropped new articles. Articles older than the calendar also collapsed onto its first date. **Decision.** Keep the 18:10 TRT cutoff and T+1 shift for date-only items, and map in `load_headlines_with_sessions`. Articles before the calendar are excluded.

### D-007: `LIVE` and `BACKFILL` are separate
**Why.** Past headlines were retrieved with search queries written after the events, and Google's results favour recent items. **Decision.** A headline is `LIVE` only if first seen within 72 hours of publication. All headlines imported from the old parquet are `BACKFILL`. Any evaluation of news value must use `LIVE` only.

### D-008: LLM access runs through the CLI under the user's subscription
**Why.** A small daily job for personal use needs no API account. Docs checked 2026-11-01: subscription login works with the unmodified Claude Code binary, while third-party products may not route their users through plan credentials. The docs do not explicitly mention cron. **Decision.** Use `claude -p` through `config/agents.yaml`, and refuse to run if `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` is set, because either would bill an API account. If LLM output ever serves other people, move to the API by adding an adapter.

**Watch.** The docs say `--bare` will become the default for `-p`, and bare mode ignores subscription login. The job would then fail with an auth error, which `agent_llm_runs` records.

**Measured.** One batch of 5 headlines on Haiku took about 6 seconds, 1,041 output tokens and 2,590 cache-write tokens. The `notional_cost_usd` column is the CLI's list-price estimate, not a charge.

### D-009: LLM labels stay in shadow mode until they earn a place
**Why.** A model may already know how past events ended, so backfilled labels can leak outcomes. **Decision.** Send headline text only, with no dates or prices. Review only after `news.min_live_sessions_for_review` (60) live sessions. To promote, labels must beat both keyword scoring and `flow_only` on `LIVE` data, and beat always-UP and always-DOWN on the same sessions.

### D-010: Daily stock narratives are deferred
**Why.** Explaining forecasts in prose would make an unproven signal look more credible. **Decision.** Build this only after D-009 has a result.

### D-011: Missing news must not read as calm
**Why.** A missing regime row defaulted news to 0, which satisfied the "no crisis" check in the bullish rule. **Decision.** The forecaster sets `news_available`, and in `flow_news` mode the bullish rule stays closed without news. The API and panel show a stale warning beyond `news.stale_after_sessions`.

### D-012: Production forecasts were left as they are
**Why.** The user asked not to spend effort on production because nobody is using it yet. **Decision.** Gold was not rebuilt or synced. The `flow_only` default and the rescored news take effect at the next run of `scripts/generate_timestral_gold_bundle.py`.

### D-013: Gate results are stored for display, not computed on request
**Decision.** `experiment_agentic_3forces_news.py` writes `gold_agentic_gate_audit`. The API computes always-UP and always-DOWN on the same sessions. Only the 6 focus stocks have this track, and the panel says so for others.

### D-014: Political news is collected and labeled, but not used in forecasts
**Why.** The first 968 headlines had 0 on CHP, kayyum or İmamoğlu and 0 on Putin or Russia, although these events moved the market. **Decision.** Added 7 political and foreign-relations queries (scope `POLITICS`) and prompt `news_classifier_v2`, with `domestic_political_risk`, `domestic_political_relief`, `foreign_relations_tone` and `foreign_counterpart`. The old `v1` prompt stays in the repo because labels are keyed by prompt version. The D-009 promotion rule applies.

### D-015: Political headlines stay out of keyword regimes
**Why.** Words like "gözaltı" and "operasyon" are fund-crisis keywords, so a political arrest headline would raise the crisis score for every stock. **Decision.** Keyword scoring skips scope `POLITICS`. The panel still shows these headlines.

### D-016: Every BIST 30 stock has its own query, and index news is market-wide
**Why.** Most stocks shared grouped queries, and each query returns a limited number of results. `TRMET`, the 30th member, was missing. **Decision.**
- Generate one query per stock from `STOCK_QUERY_NAMES`.
- Add `MACRO` queries for BIST 30, BIST 50, BIST 100, XBANK and index-provider changes.
- Pause 0.5 seconds between requests.

About 23% of stock-query results did not name that stock (TRMET 95%, YKBNK 60%), so a stock headline now counts only if it names a stock. It is no longer treated as market-wide news. An article found by several queries counts once. Older `BIST30_*` group scopes remain in storage because the store is append-only.

### D-017: Political events are selected by fixed type, not market reaction
**Why.** Choosing events because the market moved would build in hindsight. **Decision.** `config/political_events.csv` includes these types only:
- national and local elections
- finance minister and central bank governor changes
- legal action against top opposition figures, or trustees for major opposition bodies
- the PKK process
- in-person Erdoğan meetings with US and Russian presidents

It excludes terror attacks and disasters. `verification` is `search` (date confirmed by a source), `partial` (source confirms the event, day from memory) or `memory`. The list is not guaranteed complete. An event counts as known only from the close of the next session, because dates have no reliable time.

### D-018: Political event study: no usable rule yet, one lead to test
**Evidence** (`scripts/experiments/experiment_political_events.py`, 29 events, BIST 30).
- **Same-day impact is real:** İmamoğlu detention -8.90%; May 2026 CHP ruling about -5.8%, then +4.9% the next day.
- **No average drift once known:** 5D mean +1.68% against +0.88% for all sessions (p=0.31), and sector baskets show no clear split. The ELECTION category reaches p=0.01-0.03, but with n=3 and about 24 category tests, it should not be trusted.
- **Volatility barely rises:** mean absolute daily move is 1.44% after events and 1.58% after large reactions, against 1.40% for all sessions. This does not support widening bands, which was my initial expectation.
- **Forecasts do not get worse:** hit rates after events against other sessions are 1D 57.2/52.2, 3D 54.0/56.0, 5D 63.8/54.2, 10D 65.2/57.0, 15D 63.0/63.5, 30D 68.5/66.7. Only a few events fall in this data, and rows overlap heavily, so do not read this as an improvement either.

**Lead, not a result.** Large two-session moves around political events continued more than other large moves:

| | n | Continued at 3D / 5D / 10D | Mean 5D after a drop | Mean 5D after a rise |
|---|---|---|---|---|
| Political | 14 (5 drops) | 71.4% / 85.7% / 42.9% | -1.54% | +3.17% |
| Other | 241 (88 drops) | 54.8% / 57.7% / 50.6% | +1.42% | +1.49% |

Only 14 events, several horizons were checked, and the effect is gone by 10D. Two entries also overlap: the Tianjin meeting's window contains the 2 September 2025 trustee ruling.

**Decision.** Nothing changes in forecasts. Test this hypothesis on new events only: political selloffs do not mean-revert over 3-5 sessions the way ordinary selloffs do. Date-only timing also hides overnight and first-day moves, so the better test uses exact-time `LIVE` headlines as they accumulate.

### D-019: Vectors inside Timestral, and a learned layer on top
**Why.** The user pointed out that news had been judged without ever running it in the model. Weights are pretrained, so the model does not know what a channel means, and a layer that can learn this was tested as well. Any weak result leads to the next attempt below. It does not close the idea.

**Attempt 1: past covariates in Timestral** (`scripts/experiments/experiment_timestral_news_covariates.py`, same origins, only covariates change). All-zero rows alone flip forecasts, so `placebo_zeros` and `placebo_shuffled` are controls. The `uni` hybrid reproduces production exactly.

| Hybrid, gate off, mean of 6 horizons | LAST-90 change | PRE-90 change |
|---|---|---|
| Zero control | -1.33 pp | -0.41 pp |
| Flow | +0.68 pp (5D 61.11 to 68.15) | -3.58 pp |
| Keyword news | -3.46 pp | -6.07 pp |
| Political calendar | -2.01 pp | -5.02 pp |

Direct covariates flip many forecasts with wins and losses close to balanced. On Timestral alone, political gains +2.4 pp at 5D in both periods.

**Attempt 2: learned layer** (`scripts/experiments/experiment_news_learned_layer.py`, monthly refit on realized outcomes, pooled by horizon). Best so far: ridge on the base forecast's error using political calendar vectors, at 5D, 10D and 15D. PRE-90 picked those horizons and LAST-90 confirms them.

| 5D / 10D / 15D, 1,620 LAST-90 rows | Base | With political vectors |
|---|---|---|
| LAST-90 | 61.1 / 64.4 / 71.5 | 61.7 / 65.9 / 72.6 (+1.05 pp) |
| PRE-90 | 50.2 / 48.8 / 64.2 | 53.6 / 52.4 / 68.0 (+3.56 pp) |

Controls:
- Beats all 30 session shuffles in both periods.
- Against 30 versions of the series slid to other dates, which keep its persistence, 13.3% matched it on LAST-90 and 6.7% on PRE-90. This is promising, not proven.
- 45 of the LAST-90 wins (with 34 losses) come from one month, July 2026.

Channels (LAST-90, PRE-90): foreign-leader meetings +1.30, +1.12; domestic events +0.06, +0.56; signed reaction -0.06, +0.33.

**Failures that point somewhere.**
- LLM vectors scored -12 pp, a scaling artifact: labels and news coverage are concentrated in recent sessions, and at that time labeling was incomplete. Clipping is now always on, and a rolling scale is optional. Rolling scale hurt the political set on LAST-90 (-0.62 pp), so it is not the default for sparse channels.
- The shock switch lost in PRE-90 (68 wins, 98 losses) and did not fire in LAST-90. The two-session reaction hides moves like May 2026 (-5.8%, then +4.9%).

**Caveats.** The political calendar was compiled in 2026 by event type and could still reflect hindsight. LLM and keyword history carry retrieval bias. Nothing is wired into forecasts.

**Next attempts, in order.**
1. Re-run covariates and the layer with fully labeled LLM vectors.
2. Expand foreign-relations events (calls, sanctions, summits) and sign them with LLM tone.
3. Use `known_covariates` for scheduled events: MPC, elections, hearings, earnings.
4. Add vectors to Policy C training.
5. Fine-tune Timestral on BIST with covariates.
6. Use Turkish sentence embeddings instead of scores.
7. Choose channels per stock and horizon from past data only.

### D-020: News is a short-lived 1D signal; political events act on swing horizons
**Setup.** All 3,455 stored headlines were labeled (96 runs, 2,488 seconds, notional $0.46, not charged). Events gained calls and the July 2025 mayor detentions (`config/political_events.csv`, now 39). The LLM scored each event from its text alone (`scripts/agents/score_political_events.py`, `config/political_events_scored.csv`).

**Decayed LLM vectors in the learned layer** hurt 5D-15D on LAST-90 (-3 to -6 pp) but helped 1D. So same-session vectors, with no decay (`fresh_*`), were tried on 1D and 3D. Ridge strength 300; change against the base forecast:

| Fresh vectors | LAST-90 1D (54.4 base) | PRE-90 1D (51.7 base) | LAST-90 3D (60.4 base) |
|---|---|---|---|
| Domestic politics | **58.7** (25W/8L) | 52.4 (5W/1L) | 62.0 |
| All LLM channels | 59.3 (60W/39L) | 52.7 (12W/7L) | 55.9 |
| Market stress | 58.1 (35W/21L) | 52.4 (5W/1L) | 61.3 |
| Foreign tone and geopolitics | 53.9 | 51.9 | 54.1 |

Domestic politics at 1D is the best candidate. It clears always-DOWN (56.1) on LAST-90, which the base forecast does not.

**Checks on it.**
- Lag test: real timing gives +4.26 pp, while next-session vectors give -1.85 pp and earlier ones +0.56 pp, so nothing suggests future information.
- 60 moved-date versions: 1.7% matched on LAST-90, 23.3% on PRE-90.
- All per-stock changes on LAST-90 are at or above zero (AKBNK +8.9, THYAO +6.7, GARAN +4.4, ASELS +3.3, ISCTR +2.2, YKBNK 0.0).

**Weak points.**
- Only 14 distinct sessions flipped on LAST-90, and 5 on PRE-90.
- PRE-90 has news on just 32% of stock-sessions.
- Headlines are `BACKFILL`, so retrieval and model hindsight remain possible. The rule must be proven on `LIVE` headlines.
- The direction looks contrarian and rests on little data: relief headlines at 0.5 or above cover 5 sessions, with next-day returns averaging -1.07%.

**Signed events** in the layer were weaker than plain event markers at 5D-15D (+0.43 and +0.66 pp), because the LLM rates most one-line meeting descriptions as tone 0. US meetings alone give +1.36 pp on LAST-90, but this rests mostly on the July 2026 Ankara meeting (52W/37L). 3.3% of moved-date versions matched the US and Russia meetings together on LAST-90, and 20% on PRE-90.

**Decision.** Nothing is wired into forecasts. Candidates for a live trial: fresh domestic politics for 1D, and foreign-meeting markers for 5D-15D.

**Running or next.**
- Tournament with `nv_foreign`, `nv_political`, `nv_signed`, then `nv_llm`. Delete `news_vectors_*.parquet` before `nv_llm`, because the first cache used partial labels.
- Timestral with `signed`, `known_scheduled` and LLM covariates.
- Exact publication times from article pages, to use overnight news before the open.
- Richer event text so tone can be read.
- Fine-tuning and Turkish sentence embeddings.

### D-021: Repairing decayed news vectors at 5D-15D
**Why they hurt.** Summed intensity grows with article count while coverage rises toward the present, and the vector is rarely zero, so a linear layer fits a trend in coverage. `scripts/experiments/experiment_news_decay_remedies.py` tried count-free averages, surprise against a 20-session average, stock-minus-market, strong-headline markers, other half-lives and stronger penalties, across 4 channel groups and 3 penalties.

**Result.** Measuring surprise removes the damage. Market stress at penalty 300 goes from -3.52 (LAST-90) and +1.73 (PRE-90) to **+0.74 and +0.70**. Count-free averages alone do not fix it (-2.16), and neither do slower decay (-3.89) or strong-headline markers (-3.21). A very strong penalty only removes the effect by making flips disappear.

**Limits.** About 130 combinations were tried, so the winner benefits from selection. 6.7% of moved-date versions matched it on LAST-90 and 40% on PRE-90. Treat it as a repair, not a proven signal. `surprise/all` gave +1.79 on LAST-90 but -0.51 on PRE-90.

**Combination.** Foreign-leader markers plus market-stress surprise give the best 5D-15D result so far: **+2.72 pp on LAST-90 (137 flips) and +2.95 pp on PRE-90 (273 flips)**, against +1.30/+1.12 and +0.74/+0.70 separately. Sliding both to 30 other dates: 0% matched on LAST-90 and 3.3% on PRE-90. Both periods informed the choice of these channels, so this needs confirmation on later sessions and `LIVE` headlines.

**Decision.** At 5D-15D, use surprise rather than decayed levels for any news vector. The combination is the lead candidate for a live trial at 5D-15D. Nothing is wired into forecasts.

### D-022: Live shadow trial and combination breakdown
**Breakdown of foreign meetings plus market-stress surprise** (hybrid, 6 stocks, base to new):

| Horizon | LAST-90 | Beats both constants | PRE-90 | Beats both constants |
|---|---|---|---|---|
| 5D | 61.1 to 63.7 | Yes | 50.2 to 51.6 | No (always-UP 56.5) |
| 10D | 64.4 to 67.6 | Yes | 48.8 to 53.1 | No (always-UP 56.1) |
| 15D | 71.5 to 73.9 | Yes | 64.2 to 67.8 | Yes |

By stock (all three horizons, LAST-90 / PRE-90, pp): THYAO +4.8/+8.1, AKBNK +5.2/+2.2, ASELS +4.1/+7.3, ISCTR +4.1/-2.0, YKBNK 0.0/-0.3, GARAN -1.9/+2.2. Flips span 33 sessions on LAST-90 and 66 on PRE-90. July 2026 is 46W/28L, so the result no longer rests only on that month.

On a Timestral-only base with 7 stocks, the gain is +3.49/+8.73 pp, and TTKOM gains +8.5/+20.2. This base is weaker, so it has more room to improve.

**Shadow trial** (`scripts/agents/shadow_news_forecasts.py`, table `gold_agentic_shadow_forecasts`). Two signals: `foreign_surprise` for 5D-15D and `fresh_politics` for 1D. Rows are write-once. The grader skips rows written more than 3 days after their session, so the first 24 rows (session 2026-10-23, written 2026-11-01) do not count. The daily job runs it after labeling.

**Requirement.** It logs only when the latest session has a production forecast, so market data and gold must be loaded for new sessions. Until then it records nothing new. New headlines also do not count until the session exists.

**Added for testing.** Surprise and fresh-politics sets in Timestral (`foreign_surprise`, `fresh_politics`) and the tournament (`nv_foreign_surprise`, `nv_fresh_politics`), from `news_vectors_v2_*` caches built with full labels.

### D-023: First end-to-end release: 1D news layer in crowned forecasts and backtests
**Change.** `scripts/generate_timestral_gold_bundle.py` now applies `models/news_layer.py` on the crowned hybrid forecast. The layer is retrained on the first trading day of each month from outcomes realized before that day, so each ledger session is graded with the layer then in force. A build writes a candidate file and prints a comparison. `--publish` makes it live and fills `gold_agentic_layer_audit`, because the API syncs the published file to gold when it changes. The earlier bundle is at `gold_cache/timestral_gold_bundle.pre_agentic.json`.

**Why the first build was rejected.** It did not reproduce the research numbers, for two reasons:
1. Timestral covered only the last 135 sessions in this path, so older training rows held raw Policy C values on another scale. Fixed by covering all layer history.
2. Production's crowned base is stronger than the research base at 10D (68.1 against 64.4). So research gains cannot be assumed to carry over; a change must be graded on the production base.

**Results on the production base, 6 stocks, 540 rows per horizon.**

| Horizon | Published before | Layer on production base | Decision |
|---|---|---|---|
| 1D | 54.4, MAE 2.37 | 56.3, MAE 1.82 (always-DOWN 56.1) | **Ship** |
| 5D | 62.2 | -0.19 pp | Shadow only |
| 10D | 68.9 | -0.56 pp | Shadow only |
| 15D | 71.5 | -0.74 pp | Shadow only |

3D and 30D are unchanged. The +2.72 pp combination (D-021, D-022) was measured on the weaker research base and does not carry over, though it still improved 5D and 10D MAE (4.39 to 3.90, 5.49 to 5.22).

**Correction to D-020.** The 58.7% for fresh politics was inflated. `_check_hit` counts a forecast inside the deadband as correct on flat days, and the layer shrinks forecasts into that range. Direction on non-flat days improves from 52.7% to 54.4%; flips are 32 right and 24 wrong across 26 sessions. The shipped version keeps the layer's direction with a 0.30% minimum size (`min_abs_return_pct`), so it does not benefit from that rule and stays a usable BUY or SELL call. On PRE-90 the gain is only +0.13 pp (8 wins, 7 losses), with news on few sessions, so this is a modest, not proven, edge. Live 1D forecasts are often at the 0.30% minimum, so they carry direction more than size and are weak for ranking.

**Gate.** The published bundle moves from the news gate to `flow_only`, as decided in D-003: 5D 62.2 to 61.7, 10D 68.9 to 68.5, 15D 71.5 to 71.7. The earlier numbers relied on rules and keywords written on this same period.

**Crowning.** Policy C candidate pools are unchanged. Adding `nv_*` feature sets depends on the tournament results.

**Limits.** Only the 6 stocks in the bundle have this; the other BIST 30 stocks keep earlier gold. Data ends at 2026-10-23.

### D-024: News vectors in Policy C crowning for 15D and 30D
**Evidence.** The re-crowning tournament (`scripts/experiments/tournament_variants.py`, 75 candidates, 7 stocks, monthly crowns) on the Policy C track, against production:

| Set | 1D | 3D | 5D | 10D | 15D | 30D |
|---|---|---|---|---|---|---|
| `nv_foreign` | -0.48 | -2.22 | -1.27 | -3.97 | -0.48 | +1.59 |
| `nv_political` | +1.27 | -1.27 | +1.43 | -2.06 | **+6.03** (55W/17L) | -0.79 |
| `nv_signed` | +0.95 | -2.06 | -1.27 | -0.32 | +0.48 | **+5.24** (44W/11L) |

**Decision.** `crown_feature_sets` in `config/agents.yaml` crowns 15D on `nv_political` and 30D on `nv_signed`. These were picked from 18 comparisons on the same sessions, so they were then graded on the production blend, which was not used to choose them.

| Production blend, 6 stocks | Before | After | Before, PRE-90 | After, PRE-90 | MAE |
|---|---|---|---|---|---|
| 15D | 71.7 | **72.2** | 60.8 | **61.0** | 6.60 to 6.37 |
| 30D | 69.6 | **71.5** | 63.3 | **65.0** | 6.91 to 6.75 |

The blend gives Policy C only part of the signal, so these gains are much smaller than on the Policy C track. By stock at 15D: YKBNK +3.4, ASELS, AKBNK and ISCTR about +2.2, GARAN -1.1, THYAO -5.6. At 30D only YKBNK changes (+11.2). The foreign-meeting signal does not help crowned models, and the layer does not help swing horizons on this base. `nv_llm`, `nv_foreign_surprise` and `nv_fresh_politics` have not been run.

### D-025: Ship every improvement, on all stocks
**Why.** The user made clear that production is a personal project, not something to protect, and that its current state is itself the product of earlier attempts. Any change that improves results on the production base ships, per horizon and per stock group. Numbers and caveats are still reported plainly, and rollback copies are kept (`gold_cache/timestral_gold_bundle.pre_agentic.json`, `.focus6_v2.json`). This supersedes the "stays in shadow" conclusions in D-009, D-020, D-022 and D-023.

**Changes.**
- The bundle covers every stock with a research frame (29). `TRMET` has only 29 sessions until the KOZAA history is joined.
- The news gate returns at 5D and 10D for the focus 6 (62.2 and 68.9), and is off for the others, where it hurt (EREGL 10D fell from 58.9 to 38.9).
- Size-only shape at 5D-15D keeps direction and lowers error. Focus 6: 5D 4.43 to 3.88, 10D 5.53 to 5.12. Others: 5D 5.37 to 4.54.
- `keep_live` in `config/agents.yaml` keeps the other stocks' 10D and 15D rows that scored better before this build. Those rows do not get the size-only error gain (10D 7.55 to 6.38, 15D 8.20 to 7.52, in exchange for -0.49 and -0.58 pp).

**Correction.** The other 23 stocks were already on the Timestral blend. They score lower because they are harder to forecast, not because they lacked it. Pooling one layer across all 29 at swing horizons or with fresh politics hurt the focus 6, so those layers are trained per group.

### D-026: How news should reach each stock
**Question from the user.** Helping only 6 stocks made no sense, and news may be sector-sensitive. Four of the focus 6 are banks. `scripts/experiments/experiment_sector_news_layer.py` tested 8 signals, 6 horizons and 4 structures on all stocks. It grades direction at the base forecast's size, so near-zero forecasts get no credit on flat days.

**Results.**
- **The right signal helps everyone.** Fresh market stress at 1D with one shared effect: all stocks +3.41 and +2.34 pp (LAST-90, PRE-90), focus +2.59 and +3.12, others +3.64 and +2.12. Fresh politics was the weaker choice (+1.03, +0.20). Shipped. On the production path, 1D goes from 56.5 to 57.2 for the focus 6 and from 52.6 to 54.9 for the others, and 7 of the others now beat both constants.
- **Sectors do respond differently, but the best pairs were found by searching.** For example, energy to fresh politics at 10D (+12.8, +14.0), aviation to events at 10D (+6.7, +5.9), telecom to signed events at 15D (+6.1, +17.1), consumer to fresh politics at 30D (+10.0, +8.3), autos to fresh politics at 1D (+5.0, +9.3). These pick the best of 48 per sector, so expect overstatement.
- **A separate model per sector** had the best average across all combinations (+0.46, -0.45), against -2.45 and -6.53 for shared. It rarely changes a forecast.
- **Monthly sector router** (`route_monthly`, `news_router` in `config/agents.yaml`). Crowning a signal per sector each month from past results did not work. With 60 sessions: 10D -3.25, 15D -5.08, 5D +0.95 then -3.72 on PRE-90. With all past history and a required lead of 2 or 5 pp, swing horizons mostly still lost, 30D worst (focus -11.85 to -14.07). Not shipped. The code stays for later tests.

**What this means.** News direction flips work at 1D and hurt at swing horizons on this strong base. Swing horizons gain through sizing and through Policy C training features. Monthly switching chases noise because a sector has too few events per month.

**Next attempts.**
1. Have the LLM score each headline's impact per sector, so routing comes from the text rather than from past hit rates.
2. Add sector-routed vectors to Policy C candidates: each stock sees vectors weighted by its sector.
3. Use each stock's estimated news sensitivity as a feature.
4. Feed news to the market basket forecast, then let each stock's market sensitivity carry it.

### D-027: Stock selection, market calls and international news
**The problem.** The shared 1D layer became one market call: 67% of sessions had at least 90% of stocks pointing the same way, against 0% without it and 17% in reality. The base forecast's ability to rank stocks at 1D was also close to zero (daily rank correlation +0.017), against +0.113 at 15D and +0.067 at 10D. Each stock's model trains on its own history, so it cannot learn "this stock against the others".

**Signals that rank stocks.** Daily rank correlation with stock-relative returns, before and within the last 90 sessions, signals measured on their own:
- KAMU cost spread is positive at every horizon: 3D +0.026/+0.062, 15D +0.082/+0.058, 30D +0.138/+0.068.
- BofA flow at 1D: same-day +0.055/+0.025, window 5 +0.038/+0.037.
- 5-day return is negative at most horizons (short-term reversal).

**Shipped.** `stock_selection` in `config/agents.yaml` z-scores signals across stocks each session with equal weight; signs were read from both periods, so there is some hindsight. `stock_selection_weights` sets the amount by group. It is capped at twice the horizon's median forecast (or the base size if larger), because uncapped it produced 30D forecasts above +30%. At 1D it is added to the news layer's estimate, cutting one-way sessions from 67% to about 33%.

| Published, focus 6 | 1D | 3D | 5D | 10D | 15D | 30D |
|---|---|---|---|---|---|---|
| Before D-027 | 57.2 | 60.4 | 62.2 | 68.9 | 72.2 | 71.5 |
| After | **57.6** | **60.6** | 62.2 | **69.3** | 72.2 | **71.7** |

| Published, other stocks | 1D | 3D | 5D | 10D | 15D | 30D |
|---|---|---|---|---|---|---|
| Before D-027 | 54.9 | 53.9 | 55.7 | 51.3 | 57.9 | 51.7 |
| After | **56.2** | 53.7 | 55.6 | **51.7** | 57.3 | **53.1** |

Error at the other stocks: 10D 7.39 to 6.11, 15D 8.08 to 7.57, 3D 4.14 to 4.40. On 2026-10-23 all 29 live 1D forecasts are still negative, because the market call that day is strong; they now differ in size.

**International news.** Added 12 queries (FT, Reuters, Bloomberg, WSJ, The Economist, AP/BBC, Spiegel, Handelsblatt/FAZ, Al-Monitor/Turkish Minute and topic searches), scope `INTL`, Google News English and German editions. They are excluded from Turkish keyword scoring and are filtered to headlines about Turkey for research, because for example Spiegel returns football. 438 are about Turkey, with coverage on 54 of the last 90 sessions.

In the real 1D layer (LAST-90 / PRE-90): live domestic 56.7/51.2, plus international politics 53.8/54.5, plus international geopolitics 55.8/52.4, plus domestic-international gap 56.4/51.8. No version improves both periods, so the domestic layer stays. Collection continues. Re-test as coverage grows.

**Research caveat.** `layer_base_rows.parquet` now includes the selection amount in `pred`, so `experiment_stock_selection.py` would double count it if re-run on those rows.

**Next.** `scripts/agents/label_sector_impact.py` scores each headline's effect on each sector (`silver_news_sector_impact`). Test those scores as sector-specific vectors. Then: overnight news using exact publish times, and the political tournament for the other 22 stocks when it finishes.

### D-028: Per-sector news scores, used as a contrarian signal
**Setup.** `scripts/agents/label_sector_impact.py` asks the LLM how each headline affects each of 10 sectors, sending headline text only. Scores read sensibly: an Aselsan contract +0.9 for defense, a US Senate sanctions vote -0.6 for defense, a selloff tied to the Iran crisis -0.7 for aviation. 62% of headlines affect at least one sector. The daily job now runs this.

**Finding.** `scripts/experiments/experiment_sector_impact_vectors.py`: each stock reads its own sector's score. The effect is negative: sectors with good press lag other sectors afterward. Decayed domestic scores, before / within the last 90 sessions: 1D -0.027/-0.066, 3D -0.053/-0.109, 5D -0.077/-0.105, 10D -0.099/-0.117, 15D -0.120/-0.080. International surprise is also negative at 1D-15D. The cause is not established; the news may already be priced in, or domestic coverage may lean positive. The ranking compares only 10 sector scores each session, so a few sectors can drive it.

**Shipped.**
- At 1D, for all stocks, `stock_selection` adds both as negative signals.
- For other stocks, `sector_news_selection` adds them at 3D (international surprise) and 10D (decayed domestic).

| Published | Before | After |
|---|---|---|
| Focus 6, 1D | 57.6 | **58.0** |
| Other stocks, 1D | 56.2 | **56.5** |
| Other stocks, 3D | 54.1 | **55.4** (error 4.44 to 4.72) |
| Other stocks, 10D | 51.5 | **53.5** (error 6.27 to 6.19) |

11 of the other 23 stocks now beat both constants at 10D. These signals and horizons were picked from 54 combinations after seeing both periods, so expect some overstatement until new sessions confirm them.

### D-029: Political tournament for all stocks, and final grades for direct Timestral covariates
**Crowning.** The tournament ran `nv_political` and `nv_signed` on the other 22 stocks. On the production blend, signed events help the other stocks at 30D (52.6 to 53.2), while political events hurt them at 15D (58.4 to 57.3). `crown_feature_sets` is now per group: focus uses both sets, others use `nv_signed` at 30D only.

**Direct Timestral covariates** (`experiment_timestral_news_covariates.py`, mean of 6 horizons, change against the plain model, LAST-90 / PRE-90):

| Variant | Timestral only, 7 stocks | Hybrid, 6 stocks |
|---|---|---|
| Date-shuffled control | +2.46 / -2.04 | -2.10 / -8.83 |
| All vectors | +2.25 / -0.68 | +1.79 / -7.57 |
| LLM plus political | +1.24 / -1.40 | +0.71 / -7.89 |
| LLM-signed events | +2.01 / -2.31 | -1.14 / -6.33 |
| Known-future schedule | +1.59 / -0.19 | +0.12 / -2.44 |

Real vectors do not clearly beat shuffled ones, and PRE-90 falls in the hybrid. The pretrained model treats these channels as noise, so this route is not shipped. Getting value from it would need fine-tuning on BIST data. Known-future schedule is the mildest: it adds a little on Timestral alone, and hybrid 30D goes 71.1 to 73.0 on LAST-90 but 65.4 to 60.7 on PRE-90.

**Running.** `nv_foreign_surprise`, `nv_fresh_politics` and `nv_llm` in the tournament on 7 stocks. It uses `news_vectors_v2_*` caches; the 7 stocks' caches were first built by the earlier build with full labels.

### D-030: Remaining tournament sets
On the Policy C track: `nv_llm` at 5D +3.65 (86W/63L), 15D +3.17, 1D +1.75, 10D +0.63, 30D -2.86; `nv_foreign_surprise` at 1D +2.22; `nv_fresh_politics` negative at every horizon. On the production blend for the focus 6, `nv_llm` does nothing useful: 5D 62.2 to 62.0, because the 5D blend barely uses Policy C, and 10D 69.3 to 66.1. Per stock at 10D, every stock contradicts itself between periods (ASELS +7.8 then -3.4, GARAN +3.3 then -7.8, THYAO -11.1 then +7.9), so a per-stock choice would be noise. Not shipped. `crown_feature_sets` now also accepts 5D and 10D for later tests.

### D-031: Overnight news needs a live record first
A real pre-market 1D forecast could use news from after the close until the open. It cannot be tested properly yet. Google keeps exact times only for recent articles: of exact-time headlines in the last 90 sessions, 641 are from October and 38 from September, and most of the rest are date-only. Google's article links do not redirect to the publisher, so older times cannot be recovered that way. Only about 15 sessions with real overnight coverage exist before the market data ends.

**Decision.** Harvest before the open as well as after the close, so overnight headlines keep exact times from now on. The installer has the 07:30 run, but it is live only once `scripts/agents/install_daily_schedule.sh` is re-run. Test once several weeks of sessions have both news and prices.

## Open items

- `config/instruments.yaml` has wrong names and sectors for `TRALT` (listed as a gold certificate, actually Türk Altın İşletmeleri, formerly KOZAL) and `TRMET` (listed as Tureks Turunç, actually TR Anadolu Metal, formerly KOZAA). Not changed, because this is pipeline reference data. Both codes changed on 2025-11-24.
- `silver_daily_stock_summary` has `TRMET` only from 2026-09-01 (29 sessions) and `KOZAA` only until 2025-11-21. Until this is fixed, `TRMET` has no regime rows because extraction needs 60 sessions.
- More events should be checked against the user's memory of market-moving events; that list is for checking completeness only.
- Market data after 2026-10-23 arrives later. When it does: load it, rebuild silver and frames, rebuild and publish the bundle.

- A Gemini CLI is not installed, so `gemini_cli` is unverified.
- `normalize_tr` does not fold all Turkish letters; aliases list both spellings where it matters.
