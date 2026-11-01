#!/usr/bin/env python
"""How should news vectors reach each stock? Compare structures on the production base for all stocks.

A market-wide vector is identical for every stock, so one shared coefficient cannot say that a shock helps defense and
hurts aviation. The structures are:

- `shared`: one coefficient per channel across all stocks.
- `by_sector`: a separate model per sector.
- `sector_adj`: shared coefficient plus a shrunken sector adjustment.
- `stock_adj`: shared plus sector plus a shrunken stock adjustment.

Each is refit monthly on outcomes realized before that month. Uses the rows saved by the gold bundle build.

    PYTHONPATH=. .venv/bin/python scripts/experiments/experiment_sector_news_layer.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from mdk_trading_oracle.models.news_layer import CLIP_Z, first_trading_days
from mdk_trading_oracle.models.timestral_forecaster import GOLD_BUNDLE_PATH, check_horizon_hit

ROWS_PATH = GOLD_BUNDLE_PATH.with_name("layer_base_rows.parquet")
OUT = Path.home() / "data" / "mdk_oracle" / "experiments" / "timestral" / "sector_news_layer.json"
SECTORS = {
    "BANKS": ["AKBNK", "GARAN", "ISCTR", "VAKBN", "YKBNK"],
    "HOLDINGS": ["KCHOL", "SAHOL"],
    "AVIATION": ["THYAO", "PGSUS", "TAVHL"],
    "DEFENSE": ["ASELS"],
    "ENERGY": ["TUPRS", "PETKM", "ASTOR", "ENKAI"],
    "MATERIALS": ["EREGL", "KRDMD", "TRALT", "SASA", "GUBRF", "SISE"],
    "AUTOS": ["FROTO", "TOASO"],
    "CONSUMER": ["BIMAS", "MGROS", "AEFES"],
    "TELECOM": ["TCELL", "TTKOM"],
    "REAL_ESTATE": ["EKGYO"],
}
SECTOR_OF = {s: name for name, stocks in SECTORS.items() for s in stocks}
FOCUS = {"ASELS", "AKBNK", "ISCTR", "GARAN", "YKBNK", "THYAO"}
SIGNALS = {
    "fresh_politics": ["fresh_domestic_political_risk", "fresh_domestic_political_relief"],
    "fresh_market": ["fresh_fon_krizi", "fresh_bofa_sell", "fresh_kamu_floor", "fresh_bullish_catalyst"],
    "fresh_foreign": ["fresh_tone_us", "fresh_tone_russia", "fresh_geo_escalation", "fresh_geo_peace"],
    "surprise_market": ["sur_fon_krizi", "sur_bofa_sell", "sur_kamu_floor", "sur_bullish_catalyst"],
    "surprise_politics": ["sur_domestic_political_risk", "sur_domestic_political_relief"],
    "surprise_geo": ["sur_geo_escalation", "sur_geo_peace"],
    "events": ["event_election", "event_opposition_legal", "event_peace_process", "event_leader_us", "event_leader_russia"],
    "signed_events": ["signed_risk", "signed_relief", "signed_us", "signed_russia"],
}
STRUCTURES = ("shared", "by_sector", "sector_adj", "stock_adj")
PENALTY = 300.0
HORIZONS = ("1d", "3d", "5d", "10d", "15d", "30d")
MIN_TRAIN = 300


def design(frame: pd.DataFrame, columns: list[str], mean: pd.Series, std: pd.Series, structure: str) -> pd.DataFrame:
    z = ((frame[columns] - mean[columns]) / std[columns]).clip(-CLIP_Z, CLIP_Z).fillna(0.0)
    parts = [(frame["pred"] / std["pred"]).clip(-CLIP_Z, CLIP_Z).to_frame("pred"), z]
    if structure in ("sector_adj", "stock_adj"):
        sectors = frame["symbol"].map(SECTOR_OF)
        for sector in SECTORS:
            parts.append(z.mul((sectors == sector).astype(float), axis=0).add_suffix(f"__{sector}"))
    if structure == "stock_adj":
        for stock in SECTOR_OF:
            parts.append(z.mul((frame["symbol"] == stock).astype(float), axis=0).add_suffix(f"__{stock}") * 0.5)
    return pd.concat(parts, axis=1)


def fit_month(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], structure: str) -> np.ndarray:
    mean, std = train[columns].mean(), train[[*columns, "pred"]].std().replace(0.0, 1.0)
    model = Ridge(alpha=PENALTY, fit_intercept=False).fit(design(train, columns, mean, std, structure), train["actual"] - train["pred"])
    return test["pred"].to_numpy(float) + model.predict(design(test, columns, mean, std, structure))


def walk(rows: pd.DataFrame, columns: list[str], structure: str) -> pd.DataFrame:
    crowns = first_trading_days(rows["trade_date"].unique().tolist())
    parts = []
    for i, crown in enumerate(crowns):
        end = crowns[i + 1] if i + 1 < len(crowns) else "9999"
        test = rows[(rows["trade_date"] >= crown) & (rows["trade_date"] < end)]
        train = rows[rows["target_date_end"] < crown]
        if test.empty or len(train) < MIN_TRAIN:
            continue
        if structure == "by_sector":
            for sector, t in test.groupby(test["symbol"].map(SECTOR_OF)):
                tr = train[train["symbol"].map(SECTOR_OF) == sector]
                if len(tr) >= 60:
                    parts.append(t.assign(layer=fit_month(tr, t, columns, "shared")))
                else:
                    parts.append(t.assign(layer=t["pred"]))
        else:
            parts.append(test.assign(layer=fit_month(train, test, columns, structure)))
    return pd.concat(parts, ignore_index=True)


def add_grades(res: pd.DataFrame, h: str) -> pd.DataFrame:
    """Keep the layer's direction at the base size, so near-zero forecasts get no credit on flat days."""
    res = res.copy()
    res["final"] = np.where(res["layer"] >= 0.0, 1.0, -1.0) * res["pred"].abs()
    res["base_hit"] = [check_horizon_hit(p, a, h) for p, a in zip(res["pred"], res["actual"])]
    res["new_hit"] = [check_horizon_hit(p, a, h) for p, a in zip(res["final"], res["actual"])]
    return res


def splits(res: pd.DataFrame) -> dict[str, pd.DataFrame]:
    last = res.sort_values("trade_date").groupby("symbol").tail(90)
    start = last.groupby("symbol")["trade_date"].min()
    return {"LAST": last, "PRE": res[res["target_date_end"] < res["symbol"].map(start)]}


def gain(frame: pd.DataFrame) -> float:
    return float(frame["new_hit"].mean() - frame["base_hit"].mean()) * 100.0 if len(frame) else float("nan")


def main() -> None:
    rows = pd.read_parquet(ROWS_PATH)
    rows = rows[rows["symbol"].isin(SECTOR_OF)]
    for col in ("event_election", "signed_risk"):
        rows[col] = rows[col].fillna(0.0)
    results = []
    for h in HORIZONS:
        h_rows = rows[rows["horizon"] == h]
        for signal, columns in SIGNALS.items():
            for structure in STRUCTURES:
                res = add_grades(walk(h_rows, columns, structure), h)
                row = {"horizon": h, "signal": signal, "structure": structure}
                for split, part in splits(res).items():
                    row[f"{split}_all"] = gain(part)
                    row[f"{split}_focus"] = gain(part[part["symbol"].isin(FOCUS)])
                    row[f"{split}_other"] = gain(part[~part["symbol"].isin(FOCUS)])
                    row[f"{split}_VAKBN"] = gain(part[part["symbol"] == "VAKBN"])
                    for sector in SECTORS:
                        row[f"{split}_{sector}"] = gain(part[part["symbol"].map(SECTOR_OF) == sector])
                results.append(row)
        print(f"{h} done", flush=True)
    table = pd.DataFrame(results)
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    pd.set_option("display.width", 220)
    show = ["horizon", "signal", "structure", "LAST_all", "PRE_all", "LAST_focus", "PRE_focus", "LAST_other", "PRE_other", "LAST_VAKBN", "PRE_VAKBN"]

    print("\n=== Mean gain by structure, across horizons and signals (pp) ===")
    print(table.groupby("structure")[["LAST_all", "PRE_all", "LAST_focus", "PRE_focus", "LAST_other", "PRE_other"]].mean().round(2).reindex(STRUCTURES).to_string())

    print("\n=== Best combinations for the other stocks: positive in both periods, ranked by the weaker period ===")
    other = table[(table["LAST_other"] > 0) & (table["PRE_other"] > 0)].assign(score=lambda x: x[["LAST_other", "PRE_other"]].min(axis=1))
    print(other.sort_values("score", ascending=False).head(14)[show].round(2).to_string(index=False))

    print("\n=== Best combinations for all stocks ===")
    both = table[(table["LAST_all"] > 0) & (table["PRE_all"] > 0)].assign(score=lambda x: x[["LAST_all", "PRE_all"]].min(axis=1))
    print(both.sort_values("score", ascending=False).head(14)[show].round(2).to_string(index=False))

    print("\n=== Which sector gains from which news, at each sector's best horizon (sector_adj, positive in both periods) ===")
    sector_rows = table[table["structure"] == "sector_adj"]
    for sector in SECTORS:
        s = sector_rows[(sector_rows[f"LAST_{sector}"] > 0) & (sector_rows[f"PRE_{sector}"] > 0)].copy()
        if s.empty:
            print(f"{sector:<12} none")
            continue
        s["score"] = s[[f"LAST_{sector}", f"PRE_{sector}"]].min(axis=1)
        top = s.sort_values("score", ascending=False).head(3)
        print(f"{sector:<12}", " | ".join(f"{r.signal} {r.horizon} {getattr(r, f'LAST_{sector}'):+.1f}/{getattr(r, f'PRE_{sector}'):+.1f}" for r in top.itertuples()))


if __name__ == "__main__":
    main()
