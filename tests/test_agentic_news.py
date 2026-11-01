"""Guards for the agentic news layer: gate modes, point-in-time mapping, append-only storage, provider behaviour."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from mdk_trading_oracle.agents.news_classifier import LABEL_SCHEMA, build_user_prompt, validate_labels
from mdk_trading_oracle.agents.providers import CliProvider, ProviderError, parse_json_text
from mdk_trading_oracle.data.bronze import news
from mdk_trading_oracle.models.three_forces_gate import apply_three_forces_gate, gate_direction

_spec = importlib.util.spec_from_file_location(
    "scorer", Path(__file__).parents[1] / "scripts" / "agents" / "score_agentic_news_regimes.py"
)
scorer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scorer)

BEARISH_FLOW = {
    "is_passive_absorption_trap": True,
    "mlb_5d_share_pct": -4.0,
    "mlb_10d_share_pct": -3.0,
    "big5_cost_spread_pct": 6.0,
    "three_forces_clash_score": -1.0,
}
BULLISH_FLOW = {
    "is_passive_absorption_trap": False,
    "mlb_5d_share_pct": 2.0,
    "kamu_5d_share_pct": 1.0,
    "big5_5d_share_pct": 1.0,
    "big5_cost_spread_pct": 0.0,
    "three_forces_clash_score": 0.5,
}
DATES = ["2026-09-16", "2026-09-17", "2026-09-18", "2026-09-21"]


def test_flow_only_ignores_news_inputs() -> None:
    assert gate_direction({**BEARISH_FLOW, "fon_krizi_ewm5": 0.9}, "flow_only") is None
    assert gate_direction({**BEARISH_FLOW, "mlb_5d_share_pct": -5.5}, "flow_only") == "BEARISH"
    assert gate_direction({**BULLISH_FLOW, "fon_krizi_ewm5": 0.9}, "flow_only") == "BULLISH"


def test_flow_news_uses_news_when_available() -> None:
    assert gate_direction({**BEARISH_FLOW, "fon_krizi_ewm5": 0.2, "news_available": True}, "flow_news") == "BEARISH"
    assert gate_direction({**BULLISH_FLOW, "fon_krizi_ewm5": 0.2, "news_available": True}, "flow_news") is None


def test_missing_news_does_not_read_as_no_crisis() -> None:
    assert gate_direction({**BULLISH_FLOW, "news_available": False}, "flow_news") is None
    # Stored crisis values are ignored when news is flagged unavailable, and the flow-only bearish path still works.
    assert gate_direction({**BEARISH_FLOW, "fon_krizi_ewm5": 0.9, "news_available": False}, "flow_news") is None
    assert gate_direction({**BEARISH_FLOW, "mlb_5d_share_pct": -5.5, "news_available": False}, "flow_news") == "BEARISH"


def test_gate_only_touches_swing_horizons_and_off_mode_is_identity() -> None:
    row = {**BEARISH_FLOW, "mlb_5d_share_pct": -6.0}
    for h in ("1d", "3d", "30d"):
        assert apply_three_forces_gate(1.2, row, h, "flow_only") == 1.2
    assert apply_three_forces_gate(1.2, row, "10d", "off") == 1.2
    assert float(np.asarray(apply_three_forces_gate(1.2, row, "10d", "flow_only"))) <= -0.55


def test_exact_timestamp_before_close_maps_to_same_session() -> None:
    assert news.map_pubdate_to_trading_session(datetime(2026, 9, 17, 11, 47, 34), DATES, False) == "2026-09-17"


def test_after_close_maps_to_next_session() -> None:
    assert news.map_pubdate_to_trading_session(datetime(2026, 9, 17, 18, 10, 1), DATES, False) == "2026-09-18"


def test_date_only_always_shifts_to_next_session() -> None:
    assert news.map_pubdate_to_trading_session(datetime(2026, 9, 17, 10, 0, 0), DATES, True) == "2026-09-18"


def test_weekend_maps_to_monday_and_pending_returns_none() -> None:
    assert news.map_pubdate_to_trading_session(datetime(2026, 9, 19, 12, 0, 0), DATES, False) == "2026-09-21"
    assert news.map_pubdate_to_trading_session(datetime(2026, 9, 21, 19, 0, 0), DATES, False) is None


def test_articles_before_calendar_do_not_collapse_onto_first_session() -> None:
    assert news.map_pubdate_to_trading_session(datetime(2020, 5, 15, 12, 0, 0), DATES, True) is None


def test_placeholder_detection() -> None:
    assert news.is_placeholder_timestamp(datetime(2026, 9, 17, 10, 0, 0), "Thu, 17 Sep 2026 07:00:00 GMT")
    assert not news.is_placeholder_timestamp(datetime(2026, 9, 17, 11, 47, 34), "Thu, 17 Sep 2026 08:47:34 GMT")


def test_collection_mode_marks_late_retrieval_as_backfill() -> None:
    published = datetime(2026, 9, 17, 12, 0, 0)
    assert news.collection_mode(published, datetime(2026, 9, 17, 20, 0, 0), False) == "LIVE"
    assert news.collection_mode(published, datetime(2026, 10, 30, 20, 0, 0), False) == "BACKFILL"
    assert news.collection_mode(published, datetime(2026, 9, 17, 20, 0, 0), True) == "BACKFILL"


def test_headline_id_ignores_whitespace_and_case() -> None:
    assert news.headline_id("MACRO", "SPK  fon Kararı") == news.headline_id("MACRO", "spk fon kararı")
    assert news.headline_id("MACRO", "x") != news.headline_id("ASELS", "x")


def test_kap_requires_whole_word() -> None:
    assert scorer.score_single_headline("BİST 5 hisseyi tedbir kapsamına aldı", "STOCK_NEWS")["bullish_catalyst_intensity"] == 0.0
    assert scorer.score_single_headline("Aselsan KAP açıklaması yaptı", "STOCK_NEWS")["bullish_catalyst_intensity"] > 0.0


def test_geo_query_alone_does_not_score_escalation() -> None:
    assert scorer.score_single_headline("Borsa İstanbul haftayı tamamladı", "GEO_HORMUZ_ENERGY")["geo_escalation_intensity"] == 0.0
    assert scorer.score_single_headline("Hürmüz Boğazı'nda gerilim", "GEO_HORMUZ_ENERGY")["geo_escalation_intensity"] > 0.0


def test_verify_zero_leakage_rejects_future_articles() -> None:
    import pandas as pd

    bad = pd.DataFrame([{"published_at_trt": "2026-09-17 19:00:00", "effective_trade_date": "2026-09-17", "title": "x"}])
    with pytest.raises(ValueError):
        scorer.verify_zero_leakage(bad)


def test_prompt_sends_only_headline_text() -> None:
    prompt = build_user_prompt(["Aselsan\n  sözleşme imzaladı"])
    assert prompt == "Headlines:\n0: Aselsan sözleşme imzaladı"


def _label(i: int) -> dict:
    return {
        "id": i, "fon_krizi": 0.0, "bofa_sell": 0.0, "kamu_floor": 0.0, "bullish_catalyst": 0.5,
        "geo_escalation": 0.0, "geo_peace": 0.0, "domestic_political_risk": 0.0, "domestic_political_relief": 0.0,
        "foreign_relations_tone": 0.0, "foreign_counterpart": "NONE", "is_market_wide": False, "stocks": ["ASELS"],
    }


def test_labels_require_one_valid_result_per_headline() -> None:
    assert len(validate_labels({"items": [_label(0), _label(1)]}, 2)) == 2
    with pytest.raises(ProviderError):
        validate_labels({"items": [_label(0)]}, 2)
    with pytest.raises(ProviderError):
        validate_labels({"items": [{**_label(0), "fon_krizi": 1.5}]}, 1)
    with pytest.raises(ProviderError):
        validate_labels({"items": [{**_label(0), "foreign_relations_tone": -1.5}]}, 1)
    with pytest.raises(ProviderError):
        validate_labels({"items": [{**_label(0), "foreign_counterpart": "MARS"}]}, 1)


SPEC = {
    "binary": "tool", "binary_fallback_globs": [], "forbid_env": ["ANTHROPIC_API_KEY"], "drop_env": [],
    "args": ["--model", "{model}", "--schema", "{schema_json}", "--system", "{system_prompt}"],
    "structured_output_path": "structured", "text_output_path": "result", "error_flag_path": "is_error",
    "usage_paths": {"output_tokens": "usage.out"}, "models": {"fast": "m1"},
}


class _Proc:
    def __init__(self, stdout: str, returncode: int = 0, stderr: str = ""):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr


def _patch_run(monkeypatch: pytest.MonkeyPatch, proc: _Proc, captured: dict | None = None) -> None:
    monkeypatch.setattr("mdk_trading_oracle.agents.providers.resolve_binary", lambda spec: "/bin/tool")

    def fake_run(command, **kwargs):
        if captured is not None:
            captured.update(command=command, **kwargs)
        return proc

    monkeypatch.setattr("mdk_trading_oracle.agents.providers.subprocess.run", fake_run)


def test_provider_refuses_when_billing_key_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        CliProvider("p", SPEC).complete_json("s", "u", LABEL_SCHEMA, "m1", 5)


def test_provider_parses_structured_output_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    captured: dict = {}
    _patch_run(monkeypatch, _Proc(json.dumps({"structured": {"items": []}, "usage": {"out": 7}})), captured)
    res = CliProvider("p", SPEC).complete_json("sys", "user", {"a": 1}, "m1", 5)
    assert res.data == {"items": []} and res.usage == {"output_tokens": 7}
    assert captured["command"][:3] == ["/bin/tool", "--model", "m1"]
    assert '{"a":1}' in captured["command"] and captured["input"] == "user"
    assert "shell" not in captured


def test_provider_falls_back_to_text_for_cli_without_schema_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _patch_run(monkeypatch, _Proc(json.dumps({"result": '```json\n{"items": []}\n```'})))
    assert CliProvider("p", SPEC).complete_json("s", "u", {}, "m1", 5).data == {"items": []}


def test_provider_surfaces_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _patch_run(monkeypatch, _Proc("", 1, "not logged in"))
    with pytest.raises(ProviderError, match="not logged in"):
        CliProvider("p", SPEC).complete_json("s", "u", {}, "m1", 5)
    _patch_run(monkeypatch, _Proc(json.dumps({"is_error": True, "result": "limit reached"})))
    with pytest.raises(ProviderError, match="limit reached"):
        CliProvider("p", SPEC).complete_json("s", "u", {}, "m1", 5)


def test_parse_json_text_rejects_non_objects() -> None:
    with pytest.raises(ProviderError):
        parse_json_text("[1, 2]")
    with pytest.raises(ProviderError):
        parse_json_text("not json")


def test_news_regime_endpoint_contract() -> None:
    from fastapi.testclient import TestClient

    from mdk_trading_oracle.api.app import app

    res = TestClient(app).get("/api/v1/tertip/news-regime?symbol=ASELS&limit=3")
    assert res.status_code == 200
    data = res.json()
    assert data["symbol"] == "ASELS" and data["gate_mode"] in ("off", "flow_only", "flow_news")
    assert len(data["headlines"]) <= 3
    for h in data["headlines"]:
        assert h["link"] is None or h["link"].startswith("https://")
    for g in data["gate_horizons"]:
        assert {"always_up_pct", "always_down_pct", "hit_flow_pct"} <= set(g)


def test_every_bist30_stock_has_its_own_query() -> None:
    spec = importlib.util.spec_from_file_location(
        "harvester", Path(__file__).parents[1] / "scripts" / "agents" / "harvest_3forces_news.py"
    )
    harvester = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harvester)
    scopes = [q[0] for q in harvester.NEWS_QUERIES if q[1] == "STOCK_NEWS"]
    assert len(harvester.BIST30_STOCKS) == 30 and sorted(scopes) == sorted(harvester.BIST30_STOCKS)
    assert set(harvester.BIST30_STOCKS) == set(news.STOCK_ALIASES) == set(scorer.FOCUS_STOCKS)


def test_political_event_calendar_is_valid() -> None:
    import pandas as pd

    path = Path(__file__).parents[1] / "config" / "political_events.csv"
    ev = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert set(ev["category"]) <= {
        "ELECTION", "ECON_MANAGEMENT", "OPPOSITION_LEGAL", "OPPOSITION_MAYORS", "PEACE_PROCESS", "LEADER_US", "LEADER_RUSSIA",
        "CALL_US", "CALL_RUSSIA",
    }
    assert set(ev["verification"]) <= {"search", "partial", "memory"}
    assert (ev.loc[ev["verification"] != "memory", "source_url"].str.startswith("https://")).all()
    assert pd.to_datetime(ev["event_date"], format="%Y-%m-%d").notna().all()


def test_political_headlines_stay_out_of_keyword_regimes() -> None:
    source = (Path(__file__).parents[1] / "scripts" / "agents" / "score_agentic_news_regimes.py").read_text(encoding="utf-8")
    assert '~df_news["scope"].isin([POLITICS_SCOPE, INTERNATIONAL_SCOPE])' in source


def test_political_vectors_cannot_see_later_events() -> None:
    import pandas as pd

    from scripts.experiments.experiment_timestral_news_covariates import political_channels

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=40)]
    close = 100.0 + np.arange(40, dtype=float)
    early = pd.DataFrame([{"event_date": dates[10], "category": "LEADER_US"}])
    both = pd.concat([early, pd.DataFrame([{"event_date": dates[25], "category": "ELECTION"}])], ignore_index=True)
    a, b = political_channels(dates, close, early), political_channels(dates, close, both)
    # The later event can first appear at the next session's close, never at or before its own date.
    pd.testing.assert_frame_equal(a.iloc[:26], b.iloc[:26])
    assert b["event_election"].iloc[26] > 0.0
    # The earlier event appears on the session after its date, not on the date itself.
    assert a["event_leader_us"].iloc[10] == 0.0 and a["event_leader_us"].iloc[11] > 0.0


def test_shadow_signals_match_where_they_were_tested() -> None:
    from scripts.agents.shadow_news_forecasts import MAX_LOG_DELAY_DAYS, SHADOW_DDL, SIGNALS

    assert SIGNALS["foreign_surprise"]["horizons"] == ("5d", "10d", "15d")
    assert SIGNALS["fresh_politics"]["horizons"] == ("1d",)
    assert "PRIMARY KEY (signal, symbol, as_of_date, horizon)" in SHADOW_DDL
    assert MAX_LOG_DELAY_DAYS <= 3


def _layer_rows(n: int = 120):
    import pandas as pd

    rng = np.random.default_rng(3)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=n)]
    rows = []
    for sym in ("A", "B", "C", "D"):
        for i, d in enumerate(dates):
            rows.append({
                "symbol": sym, "trade_date": d, "target_date_end": dates[min(i + 1, n - 1)], "horizon": "1d",
                "pred": float(rng.normal()), "x": float(rng.normal()), "actual": float(rng.normal()),
            })
    return pd.DataFrame(rows)


def test_news_layer_cannot_see_outcomes_after_its_crowning_date() -> None:
    from mdk_trading_oracle.models.news_layer import walk_forward

    rows = _layer_rows()
    base = walk_forward(rows, ["x"], 300.0)
    crown = sorted(base.loc[base["layer_active"], "trade_date"])[0]
    changed = rows.copy()
    changed.loc[changed["target_date_end"] >= crown, "actual"] = 99.0
    other = walk_forward(changed, ["x"], 300.0)
    month = crown[:7]
    a = base[base["trade_date"].str[:7] == month].sort_values(["symbol", "trade_date"])["layer_pred"].to_numpy()
    b = other[other["trade_date"].str[:7] == month].sort_values(["symbol", "trade_date"])["layer_pred"].to_numpy()
    assert np.allclose(a, b)


def test_news_layer_keeps_base_without_enough_history_and_shapes_forecasts() -> None:
    from mdk_trading_oracle.models.news_layer import shape_forecast, walk_forward

    rows = _layer_rows(n=30)
    out = walk_forward(rows, ["x"], 300.0)
    assert not out["layer_active"].any() and np.allclose(out["layer_pred"], out["pred"])
    layer, base = np.array([0.1, -0.1, 3.0]), np.array([2.0, 2.0, -4.0])
    assert np.allclose(shape_forecast(layer, base, "direction", 0.25), [1.0, -1.0, 2.0])
    assert np.allclose(shape_forecast(layer, base, "size", 1.0), [1.05, 1.05, -3.0])


def test_layer_labels_fit_the_gold_column() -> None:
    from mdk_trading_oracle.models.horizon_crowning import candidate_configs
    from mdk_trading_oracle.models.timestral_forecaster import HORIZONS_ALL, format_hybrid_champion_name
    from scripts.generate_timestral_gold_bundle import with_layer_label

    models = {c.model for c in candidate_configs()}
    labels = {with_layer_label(format_hybrid_champion_name(m, h)) for m in models for h in HORIZONS_ALL}
    assert max(len(label) for label in labels) <= 32


def test_monthly_selection_cannot_see_the_month_it_chooses_for() -> None:
    from mdk_trading_oracle.models.news_layer import select_monthly, walk_forward

    rows = walk_forward(_layer_rows(), ["x"], 300.0)
    hit = lambda p, a, h: (p > 0) == (a > 0)  # noqa: E731
    base = select_monthly(rows, hit)
    month = sorted(base.loc[base["layer_active"], "trade_date"].str[:7].unique())[-1]
    changed = rows.copy()
    changed.loc[changed["trade_date"].str[:7] == month, "actual"] = 99.0
    other = select_monthly(changed, hit)
    a = base[base["trade_date"].str[:7] == month].sort_values(["symbol", "trade_date"])["use_layer"].to_numpy()
    b = other[other["trade_date"].str[:7] == month].sort_values(["symbol", "trade_date"])["use_layer"].to_numpy()
    assert (a == b).all()


def test_stock_selection_score_is_cross_sectional_and_causal() -> None:
    import pandas as pd

    from mdk_trading_oracle.models.news_layer import raw_stock_signals, stock_selection_score

    rows = pd.DataFrame({
        "trade_date": ["d1", "d1", "d1", "d2", "d2", "d2"],
        "kamu_cost": [1.0, 2.0, 3.0, 5.0, 5.0, 5.0],
        "ret_5d": [3.0, 2.0, 1.0, np.nan, 1.0, 2.0],
    })
    score = stock_selection_score(rows, {"kamu_cost": 1, "ret_5d": -1})
    assert score.iloc[2] > score.iloc[1] > score.iloc[0]
    assert np.isclose(score.iloc[:3].mean(), 0.0)
    assert np.isfinite(score).all()

    n = 40
    frame = pd.DataFrame({
        "total_turnover_tl": np.full(n, 100.0), "mlb_flow": np.arange(n, dtype=float), "mlb_w5_flow": np.ones(n),
        "kamu_flow": np.ones(n), "feat_kamu_cost_spread_pct": np.ones(n), "feat_big5_cost_spread_pct": np.ones(n),
        "adj_close_price": 100.0 + np.arange(n, dtype=float),
    })
    changed = frame.copy()
    changed.loc[30:, ["mlb_flow", "adj_close_price"]] = 999.0
    pd.testing.assert_frame_equal(raw_stock_signals(frame).iloc[:30], raw_stock_signals(changed).iloc[:30])
