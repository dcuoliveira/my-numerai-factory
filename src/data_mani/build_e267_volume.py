"""E267 builder: crypto/v2.0-e267-volume -- 16 volume/liquidity proxies x 11 windows x 3
standardizations (cs / tscs / ts), on ONE common covered set of rows.

    python3 -m src.data_mani.build_e267_volume build  [--workers 8]
    python3 -m src.data_mani.build_e267_volume audit  [--dates 3]

`build` writes data/crypto/v2.0-e267-volume/{train,historical_meta_models,coverage}.parquet,
manifest.json and README.md, plus the attached RAW proxies (not features) to
results/reports/crypto/e267_volume_standardization/raw_proxies.parquet.

Rows: only panel rows that are COVERED -- identity/OHLC cohort of E157/E205
(`asset_momentum.price_context`) AND all 176 raw proxies finite AND all 176 own-history
bins finite. Every standardization is then defined on the same rows, so the six E267
arms are fitted and scored on identical (coin, date) keys, and run_forecast's 0.5
neutral fill never fires (there is no NaN to fill).

`feature_asset_id` is the permanent ucid as a float: the `fe_ridge` model groups on it;
plain `ridge` arms leave it out through --feature-include.

`audit` re-derives every proxy for every covered coin on a few dates from prices TRUNCATED
at D-1 (the whole market, so `share` / `commonality` are rebuilt too) and requires the
stored raw and TS values to match. A look-ahead anywhere in the formulas or the attach
would show up as a mismatch.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.analysis import asset_momentum as AM
from src.data_mani import volume_proxies as V
from src.data_mani.history_features import bin_ties_preserved

PANEL = "data/crypto/v2.0/train.parquet"
META = "data/crypto/v2.0/historical_meta_models.parquet"
PRICES = "data/crypto/spot/ohlcv.parquet"
OUT = "data/crypto/v2.0-e267-volume"
REPORT = "results/reports/crypto/e267_volume_standardization"
TARGETS = ["target_binned_return_20", "target_binned_return_60"]
HISTORY, MINIMUM = 252, 126

_STATE = {}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_panel():
    p = pd.read_parquet(PANEL, columns=["ucid", "date"] + TARGETS)
    p = p.reset_index()  # index is `symbol`
    return p


def load_prices(cutoff=None):
    px = pd.read_parquet(PRICES)
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    if cutoff is not None:
        px = px[px.date <= cutoff]
    return px


def _family(family):
    """Worker: raw + TS bins for all windows of one family, attached to the panel."""
    f, market, panel, cols = (_STATE[k] for k in ("frames", "market", "panel", "cols"))
    raw, ts = {}, {}
    for w in V.WINDOWS:
        wide = V.proxy(f, family, w, market)
        tsb = pd.DataFrame(AM.prior_bins(wide.to_numpy(np.float64), HISTORY, MINIMUM),
                           index=wide.index, columns=wide.columns)
        key = "%s_%dd" % (family, w)
        raw[key] = AM.attach(panel, wide, cols, lag=1)
        ts[key] = AM.attach(panel, tsb, cols, lag=1)
    return family, raw, ts


def compute(panel, prices, workers):
    """Attached raw and TS arrays for every family/window, plus the identity cohort."""
    _, _, common = AM.price_context(panel, prices)
    frames = V.daily_frames(prices)
    cols = frames["close"].columns.get_indexer(panel.symbol)
    _STATE.update(frames=frames, market=V.market_series(frames), panel=panel, cols=cols)
    raw, ts = {}, {}
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:  # fork: workers inherit _STATE
            for fam, r, t in ex.map(_family, V.FAMILIES):
                raw.update(r), ts.update(t)
                print("  family %-12s done" % fam, flush=True)
    else:
        for fam in V.FAMILIES:
            _, r, t = _family(fam)
            raw.update(r), ts.update(t)
    return pd.DataFrame(raw, index=panel.index), pd.DataFrame(ts, index=panel.index), common


def build(workers):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(REPORT, exist_ok=True)
    panel = load_panel()
    prices = load_prices()
    raw, ts, common = compute(panel, prices, workers)
    covered = common & raw.notna().all(axis=1).to_numpy() & ts.notna().all(axis=1).to_numpy()
    print("covered rows %d of %d (%.2f%%)" % (covered.sum(), len(panel), 100 * covered.mean()))

    keys = panel.loc[covered].reset_index(drop=True)
    r, t = raw.loc[covered].reset_index(drop=True), ts.loc[covered].reset_index(drop=True)
    cs = bin_ties_preserved(r, keys.date.to_numpy())
    tscs = bin_ties_preserved(t, keys.date.to_numpy())
    blocks = {"cs": cs, "tscs": tscs, "ts": t.astype("float32")}
    feats = {}
    for fam in V.FAMILIES:
        for std in V.STANDARDIZATIONS:
            for w in V.WINDOWS:
                feats[V.feature_name(fam, std, w)] = blocks[std]["%s_%dd" % (fam, w)].to_numpy("float32")
    out = pd.concat([keys[["symbol", "ucid", "date"] + TARGETS],
                     pd.DataFrame({"feature_asset_id": keys.ucid.astype(float).to_numpy()}),
                     pd.DataFrame(feats)], axis=1).set_index("symbol")
    if out.filter(like=V.PREFIX).isna().any().any():
        raise RuntimeError("NaN inside the covered set")
    out.to_parquet(os.path.join(OUT, "train.parquet"))
    shutil.copyfile(META, os.path.join(OUT, "historical_meta_models.parquet"))
    pd.concat([keys[["symbol", "ucid", "date"]], r.add_prefix("raw_")], axis=1).to_parquet(
        os.path.join(REPORT, "raw_proxies.parquet"))

    cov = panel[["symbol", "ucid", "date"]].copy()
    cov["identity_cohort"] = common
    cov["raw_complete"] = raw.notna().all(axis=1).to_numpy()
    cov["ts_complete"] = ts.notna().all(axis=1).to_numpy()
    cov["covered"] = covered
    cov.to_parquet(os.path.join(OUT, "coverage.parquet"))
    by_date = cov.groupby("date").covered.sum()

    manifest = {
        "study": "E267",
        "features_per_standardization": len(V.FAMILIES) * len(V.WINDOWS),
        "families": V.FAMILIES, "windows": V.WINDOWS, "standardizations": V.STANDARDIZATIONS,
        "n_features": len(feats), "fe_column": "feature_asset_id",
        "rows": int(len(out)), "panel_rows": int(len(panel)),
        "covered_share": float(covered.mean()),
        "assets": int(keys.ucid.nunique()), "panel_assets": int(panel.ucid.nunique()),
        "first_date": str(keys.date.min().date()), "last_date": str(keys.date.max().date()),
        "coins_per_date": {"min": int(by_date[by_date > 0].min()), "median": float(by_date[by_date > 0].median()),
                           "max": int(by_date.max())},
        "processing": {
            "calendar": "daily", "min_bars": "max(2, ceil(0.8 w))", "attach": "bar <= D-1, <= 4 days stale",
            "dollar_volume": "yahoo volume (USD) as is; exchange sources volume*close",
            "ts": "strictly prior own-history percentile, %d bars, >= %d finite, cuts .05/.25/.75/.95" % (HISTORY, MINIMUM),
            "cs": "history_features.bin_ties_preserved per date on the covered universe",
            "tscs": "TS bins, then bin_ties_preserved per date on the covered universe",
            "identity": "asset_momentum.price_context (E157/E205 cohort)",
        },
        "inputs": {PANEL: sha(PANEL), META: sha(META), PRICES: sha(PRICES)},
        "built": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    with open(os.path.join(OUT, "README.md"), "w") as fh:
        fh.write("# crypto/v2.0-e267-volume (E267)\n\n"
                 "16 volume/liquidity proxy families x 11 windows x 3 standardizations "
                 "(`_cs_`, `_tscs_`, `_ts_`), 528 features, plus `feature_asset_id` (ucid, for `fe_ridge`). "
                 "Covered rows only (no NaN). Formulas: `src/data_mani/volume_proxies.py`; "
                 "builder `src/data_mani/build_e267_volume.py`; see manifest.json.\n"
                 "Select one standardization with --feature-include '^feature_vlm_.*_cs_' (or _tscs_ / _ts_); "
                 "never feed feature_asset_id to a plain ridge.\n")
    print(json.dumps({k: manifest[k] for k in ("rows", "covered_share", "assets", "first_date",
                                               "last_date", "coins_per_date", "seconds")}))


def audit(n_dates, workers):
    """Rebuild from prices truncated at D-1 on a few dates; stored values must match."""
    stored = pd.read_parquet(os.path.join(REPORT, "raw_proxies.parquet"))
    train = pd.read_parquet(os.path.join(OUT, "train.parquet")).reset_index()
    dates = sorted(stored.date.unique())
    pick = [dates[int(q * (len(dates) - 1))] for q in np.linspace(0.15, 1.0, n_dates)]
    panel = load_panel()
    rows = []
    for d in pick:
        d = pd.Timestamp(d)
        prices = load_prices(cutoff=d - pd.Timedelta(days=1))
        sub = panel[panel.date == d].reset_index(drop=True)
        raw, ts, _ = compute(sub, prices, workers)
        s = stored[stored.date == d].set_index("symbol")
        tr = train[train.date == d].set_index("symbol")
        raw.index, ts.index = sub.symbol, sub.symbol
        raw, ts = raw.loc[s.index], ts.loc[s.index]
        a = s[["raw_" + c for c in raw.columns]].to_numpy()
        b = raw.to_numpy()
        rel = np.nanmax(np.abs(a - b) / np.maximum(np.abs(a), 1e-12))
        names = [V.feature_name(k.rsplit("_", 1)[0], "ts", int(k.rsplit("_", 1)[1][:-1]))
                 for k in ts.columns]
        tsd = np.abs(tr.loc[s.index, names].to_numpy() - ts.to_numpy())
        rows.append({"date": str(d.date()), "coins": len(s), "raw_max_rel_diff": float(rel),
                     "raw_nan_mismatch": int((np.isnan(a) != np.isnan(b)).sum()),
                     "ts_max_abs_diff": float(np.nanmax(tsd)), "ts_nan": int(np.isnan(tsd).sum())})
        print(rows[-1], flush=True)
    ok = all(r["raw_max_rel_diff"] < 1e-6 and r["raw_nan_mismatch"] == 0
             and r["ts_max_abs_diff"] == 0 and r["ts_nan"] == 0 for r in rows)
    with open(os.path.join(REPORT, "prefix_audit.json"), "w") as fh:
        json.dump({"pass": ok, "dates": rows}, fh, indent=2)
    print("PREFIX AUDIT", "PASS" if ok else "FAIL")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "audit"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dates", type=int, default=3)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.workers)
    else:
        sys.exit(0 if audit(a.dates, a.workers) else 1)


if __name__ == "__main__":
    main()
