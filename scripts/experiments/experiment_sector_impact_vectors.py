#!/usr/bin/env python
"""Do the LLM's per-sector headline scores rank stocks, and do they improve published forecasts?

Each stock reads its own sector's score. Variants are same-session, decayed and surprise, from domestic, international
or all headlines. Tested as a cross-sectional signal on top of the published base, on outcomes realized by each session.

    PYTHONPATH=. .venv/bin/python scripts/experiments/experiment_sector_impact_vectors.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.data.bronze.news import load_headlines_with_sessions, load_trading_dates
from mdk_trading_oracle.models.news_layer import CLIP_Z
from mdk_trading_oracle.models.timestral_forecaster import GOLD_BUNDLE_PATH, HORIZON_DAYS, check_horizon_hit

ROWS_PATH = GOLD_BUNDLE_PATH.with_name("layer_base_rows.parquet")
OUT = Path.home() / "data" / "mdk_oracle" / "experiments" / "timestral" / "sector_impact_vectors.json"
FOCUS = {"ASELS", "AKBNK", "ISCTR", "GARAN", "YKBNK", "THYAO"}
SECTOR_OF = {
    **dict.fromkeys(["AKBNK", "GARAN", "ISCTR", "VAKBN", "YKBNK"], "banks"),
    **dict.fromkeys(["KCHOL", "SAHOL"], "holdings"),
    **dict.fromkeys(["THYAO", "PGSUS", "TAVHL"], "aviation"),
    "ASELS": "defense",
    **dict.fromkeys(["TUPRS", "PETKM", "ASTOR", "ENKAI"], "energy"),
    **dict.fromkeys(["EREGL", "KRDMD", "TRALT", "SASA", "GUBRF", "SISE"], "materials"),
    **dict.fromkeys(["FROTO", "TOASO"], "autos"),
    **dict.fromkeys(["BIMAS", "MGROS", "AEFES"], "consumer"),
    **dict.fromkeys(["TCELL", "TTKOM"], "telecom"),
    "EKGYO": "real_estate",
}
SECTORS = sorted(set(SECTOR_OF.values()))
ABOUT_TURKEY = re.compile(r"turkey|turkish|türkei|türkisch|turkiye|türkiye|erdogan|erdoğan|lira|istanbul|ankara|imamoglu|imamoğlu|borsa|bist", re.I)
WEIGHTS = (0.25, 0.5, 1.0, 2.0)


def sector_frames(db: PostgresManager, sessions: list[str], verbose: bool = True) -> dict[str, pd.DataFrame]:
    heads = load_headlines_with_sessions(db, sessions)
    scores = db.query_df(f"SELECT headline_id, {', '.join(SECTORS)} FROM silver_news_sector_impact")
    df = heads.merge(scores, on="headline_id")
    if verbose:
        print(f"scored headlines {len(df)}; share with any non-zero sector score {(df[SECTORS].abs().sum(axis=1) > 0).mean():.2f}")
        print("mean score by sector", df[SECTORS].mean().round(3).to_dict())
        print("strongest examples:")
        for sector in ("defense", "aviation", "banks"):
            for _, r in pd.concat([df.nlargest(1, sector), df.nsmallest(1, sector)]).iterrows():
                print(f"  {sector:<9}{r[sector]:+.1f} {str(r['title'])[:80]}")
    intl = df["scope"] == "INTL"
    keep = ~intl | df["title"].map(lambda t: bool(ABOUT_TURKEY.search(str(t))))
    sources = {"all": df[keep], "domestic": df[~intl], "intl": df[intl & keep]}
    frames = {}
    for name, part in sources.items():
        daily = part.groupby("effective_trade_date")[SECTORS].mean().reindex(sessions).fillna(0.0)
        frames[f"{name}_fresh"] = daily
        frames[f"{name}_ewm5"] = daily.ewm(halflife=5, adjust=False).mean()
        frames[f"{name}_surprise"] = daily - daily.ewm(halflife=20, adjust=False).mean()
    return frames


def main() -> None:
    db = PostgresManager()
    sessions = load_trading_dates(db)
    frames = sector_frames(db, sessions)
    rows = pd.read_parquet(ROWS_PATH)
    rows = rows[rows["symbol"].isin(SECTOR_OF)].copy()
    rows["sector"] = rows["symbol"].map(SECTOR_OF)
    results: dict = {}
    print("\nDaily rank correlation with stock-relative returns, before / within the last 90 sessions; * = same sign, both >= 0.02")
    print(f"{'vector':<20}" + "".join(f"{h:>17}" for h in HORIZON_DAYS))
    for name, frame in frames.items():
        long = frame.rename_axis("trade_date").reset_index().melt("trade_date", var_name="sector", value_name="impact")
        line = f"{name:<20}"
        for h in HORIZON_DAYS:
            d = rows[rows["horizon"] == h].merge(long, on=["trade_date", "sector"], how="left")
            d["rel"] = d["actual"] - d.groupby("trade_date")["actual"].transform("mean")
            days = sorted(d["trade_date"].unique())
            cut = days[len(days) - 90]

            def ic(p: pd.DataFrame) -> float:
                return float(p.groupby("trade_date").apply(lambda x: x["impact"].rank().corr(x["rel"].rank())).mean())

            a, b = ic(d[d["trade_date"] < cut]), ic(d[d["trade_date"] >= cut])
            results[f"{name}/{h}"] = {"before": round(a, 3), "last90": round(b, 3)}
            line += f"  {a:+.3f}/{b:+.3f}{'*' if a * b > 0 and min(abs(a), abs(b)) >= 0.02 else ' '}"
        print(line, flush=True)

    stable = {k: v for k, v in results.items() if v["before"] * v["last90"] > 0 and min(abs(v["before"]), abs(v["last90"])) >= 0.02}
    print(f"\nStable vectors: {len(stable)} of {len(results)}")
    print(f"{'vector/horizon':<26}{'weight':>7} | LAST all focus other gain | PRE all focus other gain")
    for key, v in sorted(stable.items(), key=lambda kv: -min(abs(kv[1]["before"]), abs(kv[1]["last90"])))[:12]:
        name, h = key.split("/")
        long = frames[name].rename_axis("trade_date").reset_index().melt("trade_date", var_name="sector", value_name="impact")
        d = rows[rows["horizon"] == h].merge(long, on=["trade_date", "sector"], how="left").reset_index(drop=True)
        g = d.groupby("trade_date")["impact"]
        z = ((d["impact"] - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).clip(-CLIP_Z, CLIP_Z).fillna(0.0) * np.sign(v["last90"])
        d["base_hit"] = [check_horizon_hit(p, a, h) for p, a in zip(d["pred"], d["actual"])]
        last = d.sort_values("trade_date").groupby("symbol").tail(90).index
        start = d.loc[last].groupby("symbol")["trade_date"].min()
        masks = {"LAST": d.index.isin(last), "PRE": (d["target_date_end"] < d["symbol"].map(start)).to_numpy()}
        scale = float(d["pred"].abs().median())
        for w in WEIGHTS:
            hit = np.array([check_horizon_hit(p, a, h) for p, a in zip(d["pred"] + w * scale * z, d["actual"])])
            line = f"{key:<26}{w:>7} |"
            for m in masks.values():
                f = m & d["symbol"].isin(FOCUS).to_numpy()
                o = m & ~d["symbol"].isin(FOCUS).to_numpy()
                line += f" {hit[m].mean() * 100:5.1f} {hit[f].mean() * 100:5.1f} {hit[o].mean() * 100:5.1f} {(hit[m].mean() - d['base_hit'][m].mean()) * 100:+5.2f} |"
            print(line, flush=True)
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
