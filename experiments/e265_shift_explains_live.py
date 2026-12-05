"""
E265: does covariate shift explain the poor provisional live rounds?

The episode: provisional rounds 1391-1409 (live dates 2026-11-03..11-27) score
CORR ~0 and MMC ~-0.04 across the submitted slots. Every slot was a real model
fit in those rounds (round_report source 'model'), so it is not an operational
fallback.

Covariate shift means P(x) moved while P(y|x) stayed put. If it explains the
drop, then (a) the shift measures should be unusual in the episode, (b) the
historical dates whose covariates look like the episode should also have been
bad (importance-weighted backtest), and (c) the models should have been doing
something unusual on the episode's x. The rival is a change in P(y|x): the
features' payoffs (per-feature ICs) moved, whatever the covariates did.

Parts (all written to OUT):
  0. live scores from the API, live predictions in results/live/<round>/,
     slot backtests from slots.slot_run
  1. proxy target from spot: close(D+2)->close(min(D+30, last price)), rank
     binned 5/20/50/20/5. Validated against target_binned_return_20 and against
     the API's provisional CORR of the live predictions
  2. how unusual the drop is vs rolling 19-date means of the backtests
  3. shift measures per date: corr_dist_z (E263), kNN novelty z, feature
     turnover z, domain AUC of the episode window vs its history
  4. importance-weighted backtest: a domain classifier (episode rows vs the
     backtest rows) gives each historical date a similarity weight; the
     weighted mean CORR of each slot is what covariate shift alone predicts
  5. the rival: per-feature IC vectors, the alignment of each date's IC vector
     with its trailing history, a horse race of alignment vs the shift
     measures on per-date backtest CORR, the exposure of the live predictions,
     and a ridge fitted on history vs on the episode itself
  6. market context: BTC path and return dispersion

    python3 experiments/e265_shift_explains_live.py
"""
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.getcwd())
from src.live import registry as R                                    # noqa: E402
from src.analysis import slots                                        # noqa: E402
from src.prediction.metrics import per_period_corr, per_period_bmc    # noqa: E402

OUT = "results/reports/crypto/e265_shift_explains_live"
PRICES = "data/crypto/live/jaci_prices.parquet"
META = "data/crypto/live/historical_meta_models.parquet"
TARGET = "target_binned_return_20"
EP = ("2026-11-03", "2026-11-27")        # live dates of rounds 1391-1409
PRE = ("2026-08-24", "2026-10-30")       # resolved live rounds before it
LAG = 20
SEED = 0
REF = 250

spec = importlib.util.spec_from_file_location("e263", "experiments/e263_covariate_shift.py")
E263 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E263)


def cache(name, fn):
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = fn()
    df.to_parquet(path)
    return df


def nw_t(y, X, lag=LAG):
    """OLS with Newey-West standard errors. Returns (beta, t, r2)."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, lag + 1):
        G = u[L:].T @ u[:-L]
        S += (1 - L / (lag + 1)) * (G + G.T)
    Xi = np.linalg.inv(X.T @ X)
    V = Xi @ S @ Xi
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b[1:], b[1:] / np.sqrt(np.diag(V)[1:]), r2


def bin5(s):
    """Numerai's 5/20/50/20/5 mass, per date."""
    q = s.rank(pct=True)
    return pd.cut(q, [0, .05, .25, .75, .95, 1.0], labels=[0, .25, .5, .75, 1.0]).astype(float)


# ----------------------------------------------------------------------- 0 --
def submitted():
    return [s for s in R.ORDER if s not in R.NOT_SUBMITTED]


def api_scores():
    from src.live.env import get_api, load_env
    from src.analysis.crypto_stake_report import PERF_QUERY, TOURNAMENT_ID
    load_env()
    api = get_api()
    rows = []
    for slug, mid in sorted((api.get_models() or {}).items()):
        perf = api.raw_query(PERF_QUERY, {"m": mid, "t": TOURNAMENT_ID, "n": 120},
                             authorization=True)["data"]["v2RoundModelPerformances"] or []
        for it in perf:
            v = {s["displayName"]: s["value"] for s in it.get("submissionScores") or []
                 if s.get("value") is not None}
            rows.append({"slot": slug.upper(), "round": int(it["roundNumber"]),
                         "resolved": bool(it["roundResolved"]),
                         "api_corr": v.get("corr"), "api_mmc": v.get("mmc")})
    df = pd.DataFrame(rows)
    rounds = {}
    for f in glob.glob("results/live/1*/round_report.json"):
        r = json.load(open(f))
        src = {s["name"]: s.get("source") for s in r["slots"]}
        rounds[int(r["round"])] = (r["live_date"], src)
    df["live_date"] = pd.to_datetime(df["round"].map(lambda r: rounds.get(r, (None,))[0]))
    df["source"] = [rounds.get(r, (None, {}))[1].get(s) for r, s in zip(df["round"], df["slot"])]
    return df


def live_predictions():
    rows = []
    for f in glob.glob("results/live/1*/round_report.json"):
        r = json.load(open(f))
        d = pd.Timestamp(r["live_date"])
        for s in submitted():
            p = os.path.join(os.path.dirname(f), s + ".csv")
            if os.path.exists(p):
                x = pd.read_csv(p)
                x["slot"], x["date"], x["round"] = s, d, int(r["round"])
                rows.append(x)
    return pd.concat(rows, ignore_index=True)


def backtests():
    """Per-date corr and mmc of each slot's stored backtest."""
    out = {}
    for s in submitted():
        model, run, _ = slots.slot_run(s)
        f = pd.read_csv("results/per_period/crypto/%s/%s.csv" % (model, run), parse_dates=["date"])
        out[s] = f.set_index("date")[["corr", "mmc"]]
    return pd.concat(out, names=["slot", "date"]).reset_index()


# ----------------------------------------------------------------------- 1 --
def closes():
    p = pd.read_parquet(PRICES, columns=["symbol", "date", "close"])
    p["date"] = pd.to_datetime(p["date"])
    C = p.pivot_table(index="date", columns="symbol", values="close").sort_index()
    return C.asfreq("D").ffill(limit=3)


def proxy_target(C, dates):
    """close(D+2)->close(min(D+30, last)) per symbol, binned per date."""
    last = C.index[-1]
    out = []
    for d in dates:
        a, b = d + pd.Timedelta(days=2), min(d + pd.Timedelta(days=30), last)
        if a not in C.index or b <= a:
            continue
        r = (C.loc[b] / C.loc[a] - 1).dropna()
        out.append(pd.DataFrame({"date": d, "symbol": r.index, "proxy": bin5(r).values,
                                 "ret": r.values, "horizon": (b - a).days}))
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------- 3 --
def knn_novelty(P, feats, start="2021-01-01", k=10, nref=15000):
    """Mean distance of a date's rows to their k nearest rows of the trailing REF dates."""
    rng = np.random.default_rng(SEED)
    dates = np.array(sorted(P.date.unique()))
    X = {d: g[feats].fillna(.5).to_numpy(np.float32) for d, g in P.groupby("date")}
    out = {}
    for i, d in enumerate(dates):
        if i < REF or d < np.datetime64(start):
            continue
        ref = np.vstack([X[x] for x in dates[i - REF:i]])
        ref = ref[rng.choice(len(ref), min(nref, len(ref)), replace=False)]
        nn = NearestNeighbors(n_neighbors=k).fit(ref)
        out[d] = nn.kneighbors(X[d])[0].mean()
    s = pd.Series(out, name="knn")
    mu = s.shift(1).rolling(REF, min_periods=60).mean()
    sd = s.shift(1).rolling(REF, min_periods=60).std()
    return pd.DataFrame({"knn": s, "knn_z": (s - mu) / sd})


def turnover(P, feats, lag=5):
    """Mean across features of the cross-sectional Spearman between D and D-lag."""
    dates = sorted(P.date.unique())
    W = {d: g.set_index("symbol")[feats] for d, g in P.groupby("date")}
    out = {}
    for i in range(lag, len(dates)):
        a, b = W[dates[i]], W[dates[i - lag]]
        c = a.index.intersection(b.index)
        if len(c) < 50:
            continue
        ra, rb = a.loc[c].rank(), b.loc[c].rank()
        out[dates[i]] = ra.corrwith(rb).mean()
    s = pd.Series(out, name="persist")
    mu = s.shift(1).rolling(REF, min_periods=60).mean()
    sd = s.shift(1).rolling(REF, min_periods=60).std()
    return pd.DataFrame({"persist": s, "persist_z": (s - mu) / sd})


def episode_auc(P, feats):
    """Domain AUC of each 19-date window from Jul 2026 on vs its trailing REF dates."""
    dates = np.array(sorted(P.date.unique()))
    rows = []
    i0 = int(np.searchsorted(dates, np.datetime64(EP[0])))
    for i in range(i0 - 19 * 6, i0 + 1, 19):
        w = dates[i:i + 19]
        if len(w) < 15:
            continue
        auc, imp = E263.domain_auc(P, feats, dates[i - REF:i], w)
        rows.append({"start": w[0], "end": w[-1], "auc": auc, "episode": w[0] == dates[i0]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- 4 --
def importance_weights(P, feats, bt_dates):
    """
    Out-of-fold odds that a backtest row belongs to the episode, averaged per date.
    Rows of the 40 dates before the episode are left out of the negatives so the
    classifier does not just learn 'recent'.
    """
    ep = P[(P.date >= EP[0]) & (P.date <= EP[1])]
    neg = P[P.date.isin(bt_dates)]
    X = pd.concat([ep[feats], neg[feats]]).fillna(.5).to_numpy(np.float32)
    y = np.r_[np.ones(len(ep)), np.zeros(len(neg))]
    d = np.r_[ep.date.to_numpy(), neg.date.to_numpy()]
    # folds by date blocks so a date never sits in train and test
    ud = np.unique(d)
    fold_of = {x: i % 5 for i, x in enumerate(ud)}
    folds = np.array([fold_of[x] for x in d])
    p = np.zeros(len(y))
    params = dict(objective="binary", learning_rate=.05, num_leaves=15, min_child_samples=200,
                  feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, verbose=-1,
                  seed=SEED, is_unbalance=True)
    for k in range(5):
        tr, te = folds != k, folds == k
        m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), 200)
        p[te] = m.predict(X[te])
    auc = roc_auc_score(y, p)
    pn = np.clip(p[y == 0], 1e-4, 1 - 1e-4)
    odds = pn / (1 - pn)
    w = pd.Series(odds, index=neg.date.to_numpy()).groupby(level=0).mean()
    w = w.clip(upper=w.quantile(.99))
    return w / w.mean(), auc


# ----------------------------------------------------------------------- 5 --
def ic_vectors(P, feats, tcol):
    rows = {}
    for d, g in P.dropna(subset=[tcol]).groupby("date"):
        if len(g) < 50:
            continue
        rows[d] = g[feats].corrwith(g[tcol], method="spearman")
    return pd.DataFrame(rows).T


def alignment(IC, lag_days=35, window=500):
    """Cosine of each date's IC vector with the mean IC vector of the dates that
    resolved before it (dates <= D - lag_days, last `window` of them)."""
    out = {}
    idx = IC.index
    for d in idx:
        past = IC[(idx <= d - pd.Timedelta(days=lag_days))].tail(window)
        if len(past) < 120:
            continue
        a, b = IC.loc[d].fillna(0).to_numpy(), past.mean().fillna(0).to_numpy()
        out[d] = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return pd.Series(out, name="ic_align")


def ridge_fit(X, y, alpha=10.0):
    X = X - X.mean(0)
    y = y - y.mean()
    return np.linalg.solve(X.T @ X + alpha * len(y) * np.eye(X.shape[1]) / 100, X.T @ y)


def intraround_all():
    """Daily provisional CORR/MMC path of every round of every account slot."""
    from src.live.env import get_api, load_env
    from src.analysis.crypto_stake_report import PERF_QUERY, TOURNAMENT_ID
    load_env()
    api = get_api()
    rows = []
    for slug, mid in sorted((api.get_models() or {}).items()):
        perf = api.raw_query(PERF_QUERY, {"m": mid, "t": TOURNAMENT_ID, "n": 80},
                             authorization=True)["data"]["v2RoundModelPerformances"] or []
        for it in perf:
            for s in it.get("intraRoundSubmissionScores") or []:
                if s["displayName"] in ("corr", "mmc") and s["value"] is not None:
                    rows.append({"slot": slug.upper(), "round": int(it["roundNumber"]), "day": int(s["day"]),
                                 "date": s["date"], "name": s["displayName"], "v": float(s["value"])})
    return pd.DataFrame(rows)


def btc_long():
    from src.analysis.btc_regimes import btc_close
    s = btc_close()
    s.index = pd.to_datetime(s.index)
    j = closes()["BTC"].dropna()
    return pd.concat([s[s.index < j.index[0]], j]).sort_index()


# ------------------------------------------------------------------- main --
def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    t, l, feats = E263.load()
    P = E263.panel(t, l, feats)                 # train + live dates after it
    P["date"] = pd.to_datetime(P["date"])
    C = closes()

    # 0 -----------------------------------------------------------------
    api = cache("e265_api_scores.parquet", api_scores)
    lp = cache("e265_live_preds.parquet", live_predictions)
    bt = cache("e265_backtests.parquet", backtests)

    # 1 -----------------------------------------------------------------
    pdates = sorted(set(P.date[P.date >= "2025-01-01"]))
    prox = cache("e265_proxy.parquet", lambda: proxy_target(C, [pd.Timestamp(x) for x in pdates]))
    tr = t[["symbol", "date", TARGET]]
    v = tr.merge(prox, on=["symbol", "date"])
    rho = v.groupby("date").apply(lambda g: g[TARGET].corr(g["proxy"], method="spearman"),
                                  include_groups=False)
    res["proxy_vs_target_spearman_mean"] = float(rho.mean())

    meta = pd.read_parquet(META)
    meta["date"] = pd.to_datetime(meta["date"])
    meta = meta.rename(columns={"prediction": "meta"})[["symbol", "date", "meta"]]

    L = lp.merge(prox[["symbol", "date", "proxy"]], on=["symbol", "date"], how="left")
    L = L.merge(tr, on=["symbol", "date"], how="left").merge(meta, on=["symbol", "date"], how="left")
    sc = []
    for s, g in L.groupby("slot"):
        row = pd.DataFrame({
            "corr_proxy": per_period_corr(g, "prediction", "proxy", "date"),
            "mmc_proxy": per_period_bmc(g, "prediction", "meta", "proxy", "date"),
            "corr_true": per_period_corr(g, "prediction", TARGET, "date"),
            "mmc_true": per_period_bmc(g, "prediction", "meta", TARGET, "date"),
        })
        row["slot"] = s
        sc.append(row)
    sc = pd.concat(sc).rename_axis("date").reset_index()
    sc = sc.merge(api[["slot", "live_date", "round", "resolved", "api_corr", "api_mmc", "source"]]
                  .rename(columns={"live_date": "date"}), on=["slot", "date"], how="left")
    sc.to_csv(os.path.join(OUT, "e265_live_scores.csv"), index=False)
    # meta model itself on the proxy / true target, plus the book's average prediction
    M = meta.merge(prox[["symbol", "date", "proxy"]], on=["symbol", "date"]).merge(tr, on=["symbol", "date"], how="left")
    meta_corr = pd.DataFrame({"meta_corr_proxy": per_period_corr(M, "meta", "proxy", "date"),
                              "meta_corr_true": per_period_corr(M, "meta", TARGET, "date")})
    meta_corr.to_csv(os.path.join(OUT, "e265_meta_corr.csv"))

    ok = sc.dropna(subset=["api_corr", "corr_proxy"])
    res["proxy_vs_api_corr_pearson"] = float(ok.api_corr.corr(ok.corr_proxy))
    okr = sc.dropna(subset=["corr_true", "corr_proxy"])
    res["proxy_vs_true_corr_pearson_live"] = float(okr.corr_true.corr(okr.corr_proxy))

    # 2 -----------------------------------------------------------------
    ep = sc[(sc.date >= EP[0]) & (sc.date <= EP[1])]
    pre = sc[(sc.date >= PRE[0]) & (sc.date <= PRE[1])]
    per_slot = pd.DataFrame({
        "ep_api_corr": ep.groupby("slot").api_corr.mean(),
        "ep_api_mmc": ep.groupby("slot").api_mmc.mean(),
        "ep_proxy_corr": ep.groupby("slot").corr_proxy.mean(),
        "ep_proxy_mmc": ep.groupby("slot").mmc_proxy.mean(),
        "pre_true_corr": pre.groupby("slot").corr_true.mean(),
        "bt_corr": bt.groupby("slot")["corr"].mean(),
        "bt_mmc": bt.groupby("slot")["mmc"].mean(),
    })
    n_ep = ep.date.nunique()
    pct = {}
    for s, g in bt.groupby("slot"):
        roll = g.set_index("date")["corr"].rolling(n_ep).mean().dropna()
        x = per_slot.loc[s, "ep_api_corr"] if s in per_slot.index else np.nan
        pct[s] = (roll < x).mean() if pd.notna(x) else np.nan
        per_slot.loc[s, "bt_roll_min"] = roll.min()
    per_slot["ep_pct_of_bt_rolling"] = pd.Series(pct)
    res["n_episode_dates"] = int(n_ep)
    res["episode_meta_corr_proxy"] = float(meta_corr.loc[EP[0]:EP[1], "meta_corr_proxy"].mean())
    res["pre_meta_corr_true"] = float(meta_corr.loc[PRE[0]:PRE[1], "meta_corr_true"].mean())
    res["bt_meta_corr_true_2025on"] = float(meta_corr.loc[:"2026-10-01", "meta_corr_true"].mean())

    # 3 -----------------------------------------------------------------
    drift = pd.read_csv(os.path.join(E263.OUT, "e263_corr_drift.csv"), index_col=0, parse_dates=True)
    knn = cache("e265_knn.parquet", lambda: knn_novelty(P, feats))
    per = cache("e265_persist.parquet", lambda: turnover(P, feats))
    S = pd.concat([drift, knn, per], axis=1)
    S.index = pd.to_datetime(S.index)
    S.to_csv(os.path.join(OUT, "e265_shift_series.csv"))
    hist = S.loc["2021-06-01":"2026-10-31"]
    eps = S.loc[EP[0]:EP[1]]
    shift_tab = []
    for c in ["corr_dist_z", "knn_z", "persist_z", "corr_dist", "knn", "persist"]:
        m = eps[c].mean()
        # percentile of the episode's mean among all rolling n_ep-date means in history
        roll = hist[c].rolling(n_ep).mean().dropna()
        shift_tab.append({"measure": c, "episode_mean": m, "hist_mean": hist[c].mean(),
                          "pct_of_rolling_means": (roll < m).mean()})
    shift_tab = pd.DataFrame(shift_tab)
    auc_tab = cache("e265_episode_auc.parquet", lambda: episode_auc(P, feats))
    hist_auc = pd.read_csv(os.path.join(E263.OUT, "e263_domain_auc_history.csv"))
    auc_tab["pct_vs_e263_history"] = [(hist_auc.auc < a).mean() for a in auc_tab.auc]

    # 4 -----------------------------------------------------------------
    bt_dates = sorted(set(bt.date) | set(sc.loc[sc.date < "2026-09-20", "date"]))
    if not os.path.exists(os.path.join(OUT, "e265_iw.parquet")):
        w, dauc = importance_weights(P, feats, bt_dates)
        pd.DataFrame({"w": w}).to_parquet(os.path.join(OUT, "e265_iw.parquet"))
        json.dump({"auc": dauc}, open(os.path.join(OUT, "e265_iw_auc.json"), "w"))
    w = pd.read_parquet(os.path.join(OUT, "e265_iw.parquet"))["w"]
    res["iw_domain_auc"] = json.load(open(os.path.join(OUT, "e265_iw_auc.json")))["auc"]
    res["iw_ess"] = float(w.sum() ** 2 / (w ** 2).sum())
    res["iw_n"] = int(len(w))
    iw = []
    for s, g in bt.groupby("slot"):
        g = g.set_index("date")
        ww = w.reindex(g.index).fillna(0)
        top = ww >= ww.quantile(.9)
        b, tt, _ = nw_t(g["corr"].to_numpy(), ww.to_numpy())
        iw.append({"slot": s, "bt_corr": g["corr"].mean(),
                   "iw_corr": np.average(g["corr"], weights=ww),
                   "top10pct_similar_corr": g.loc[top, "corr"].mean(),
                   "slope_corr_on_w": b[0], "t_slope": tt[0],
                   "bt_mmc": g["mmc"].mean(), "iw_mmc": np.average(g["mmc"], weights=ww)})
    iw = pd.DataFrame(iw).set_index("slot")
    iw = iw.join(per_slot[["ep_api_corr", "ep_api_mmc"]])
    # also on the live-resolved dates (Aug-Oct 2026), true target
    lr = sc[sc.date < "2026-10-05"].dropna(subset=["corr_true"])
    if len(lr):
        ww = w.reindex(lr.date.to_numpy()).fillna(0).to_numpy()
        res["iw_corr_live_resolved"] = float(np.average(lr.corr_true, weights=ww)) if ww.sum() > 0 else np.nan
    res["top_weight_dates"] = [str(d.date()) for d in w.sort_values().tail(15).index]

    # 5 -----------------------------------------------------------------
    PT = P.merge(tr, on=["symbol", "date"], how="left").merge(prox[["symbol", "date", "proxy"]],
                                                              on=["symbol", "date"], how="left")
    PT["y"] = PT[TARGET].where(PT[TARGET].notna(), PT["proxy"])
    IC = cache("e265_ic.parquet", lambda: ic_vectors(PT, feats, "y"))
    IC.index = pd.to_datetime(IC.index)
    ICp = cache("e265_ic_proxy.parquet", lambda: ic_vectors(PT[PT.date >= "2025-01-01"], feats, "proxy"))
    ICp.index = pd.to_datetime(ICp.index)
    al = alignment(IC)
    hist_ic = IC.loc["2021-06-01":"2026-09-30"].mean()
    ep_ic = ICp.loc[EP[0]:EP[1]].mean()
    pre_ic = IC.loc[PRE[0]:"2026-10-05"].mean()
    ic_tab = pd.DataFrame({"hist_mean_ic": hist_ic, "pre_episode_ic": pre_ic, "episode_ic_proxy": ep_ic})
    ic_tab["hist_ic_t"] = IC.loc["2021-06-01":"2026-09-30"].mean() / (
        IC.loc["2021-06-01":"2026-09-30"].std() / np.sqrt(len(IC.loc["2021-06-01":"2026-09-30"]) / 20))
    ic_tab = ic_tab.sort_values("hist_mean_ic")
    res["episode_ic_cosine_with_history"] = float(ep_ic @ hist_ic / (np.linalg.norm(ep_ic) * np.linalg.norm(hist_ic)))
    res["pre_ic_cosine_with_history"] = float(pre_ic @ hist_ic / (np.linalg.norm(pre_ic) * np.linalg.norm(hist_ic)))
    alp = pd.Series({d: ICp.loc[d] @ hist_ic / (np.linalg.norm(ICp.loc[d]) * np.linalg.norm(hist_ic))
                     for d in ICp.index}, name="ic_align_proxy")
    res["episode_ic_align_mean"] = float(alp.loc[EP[0]:EP[1]].mean())
    res["hist_ic_align_mean"] = float(al.loc["2022-01-01":"2026-09-30"].mean())
    res["hist_ic_align_pct_of_episode"] = float((al.loc["2022-01-01":"2026-09-30"]
                                                 .rolling(n_ep).mean() < res["episode_ic_align_mean"]).mean())

    # horse race on the backtest: book-median CORR per date
    book = bt.pivot(index="date", columns="slot", values="corr").median(1).rename("book_corr")
    H = pd.concat([book, al, S[["corr_dist_z", "knn_z", "persist_z"]], w.rename("iw")], axis=1).dropna()
    race = []
    for c in ["ic_align", "corr_dist_z", "knn_z", "persist_z", "iw"]:
        b, tt, r2 = nw_t(H["book_corr"], H[[c]])
        race.append({"regressor": c, "beta": b[0], "t_NW20": tt[0], "R2": r2,
                     "spearman": H["book_corr"].corr(H[c], method="spearman")})
    b, tt, r2 = nw_t(H["book_corr"], H[["corr_dist_z", "knn_z", "persist_z", "iw"]])
    race.append({"regressor": "all four shift measures", "beta": np.nan, "t_NW20": np.nan, "R2": r2,
                 "spearman": np.nan})
    b, tt, r2 = nw_t(H["book_corr"], H[["ic_align", "corr_dist_z", "knn_z", "persist_z", "iw"]])
    race.append({"regressor": "ic_align + four shift measures", "beta": np.nan, "t_NW20": np.nan,
                 "R2": r2, "spearman": np.nan})
    race = pd.DataFrame(race)
    res["horse_race_n"] = int(len(H))
    # do shift measures move IC alignment? (is the concept change itself shift-driven)
    J = pd.concat([al, S[["corr_dist_z", "knn_z", "persist_z"]]], axis=1).dropna()
    res["corr_icalign_vs_shift"] = {c: float(J["ic_align"].corr(J[c], method="spearman"))
                                    for c in ["corr_dist_z", "knn_z", "persist_z"]}

    # exposures of the live predictions vs the slots' backtest forecasts
    expo = []
    for s, g in L.merge(P[["symbol", "date"] + feats], on=["symbol", "date"]).groupby("slot"):
        e = g.groupby("date").apply(lambda x: x[feats].corrwith(x["prediction"], method="spearman"),
                                    include_groups=False)
        a = e.loc[PRE[0]:PRE[1]].mean()
        b_ = e.loc[EP[0]:EP[1]].mean()
        expo.append({"slot": s, "exposure_cos_episode_vs_pre": float(a @ b_ / (np.linalg.norm(a) * np.linalg.norm(b_))),
                     "exposure_norm_pre": float(np.linalg.norm(a)), "exposure_norm_episode": float(np.linalg.norm(b_)),
                     "predicted_corr_from_ic_pre": float(a @ pre_ic), "predicted_corr_from_ic_episode": float(b_ @ ep_ic)})
    expo = pd.DataFrame(expo).set_index("slot")

    # ridge on 22 features: history fit vs the episode's own fit
    Ht = PT[(PT.date >= "2023-10-01") & (PT.date <= "2026-09-30")].dropna(subset=[TARGET])
    Et = PT[(PT.date >= EP[0]) & (PT.date <= EP[1])].dropna(subset=["proxy"])
    Xh, Xe = Ht[feats].fillna(.5).to_numpy(), Et[feats].fillna(.5).to_numpy()
    bh = ridge_fit(Xh, Ht[TARGET].to_numpy())
    be = ridge_fit(Xe, Et["proxy"].to_numpy())
    res["ridge_coef_cosine_hist_vs_episode"] = float(bh @ be / (np.linalg.norm(bh) * np.linalg.norm(be)))
    Et = Et.assign(p_hist=Xe @ bh, p_ep=Xe @ be)
    Ht = Ht.assign(p_hist=Xh @ bh)
    res["ridge_hist_corr_in_history"] = float(per_period_corr(Ht, "p_hist", TARGET, "date").mean())
    res["ridge_hist_corr_in_episode"] = float(per_period_corr(Et, "p_hist", "proxy", "date").mean())
    res["ridge_episode_insample_corr"] = float(per_period_corr(Et, "p_ep", "proxy", "date").mean())
    coef = pd.DataFrame({"hist": bh, "episode": be}, index=feats)

    # 6 -----------------------------------------------------------------
    btc = C["BTC"].dropna()
    res["btc_ret_episode"] = float(btc.loc["2026-11-05":"2026-12-04"].iloc[-1] / btc.loc["2026-11-05":].iloc[0] - 1)
    res["btc_ret_pre"] = float(btc.loc["2026-08-26":"2026-11-04"].iloc[-1] / btc.loc["2026-08-26":].iloc[0] - 1)
    disp = prox.groupby("date")["ret"].agg(lambda r: r.clip(-.9, 3).std())
    disp.to_csv(os.path.join(OUT, "e265_dispersion.csv"))

    # 7 -----------------------------------------------------------------
    # matched-age provisional CORR: the same scoring day of each round
    ir = cache("e265_intraround_all.parquet", intraround_all)
    c = ir[ir.name == "corr"].pivot_table(index=["slot", "round"], columns="day", values="v")
    age = []
    for k in [3, 5, 8, 10, 12, 15]:
        pre_k = c.loc[(slice(None), slice(1355, 1389)), k].groupby(level=0).mean()
        ep_k = c.loc[(slice(None), slice(1391, 1409)), k].groupby(level=0).mean()
        bt_k = c.loc[(slice(None), slice(1340, 1389)), k]
        age.append({"day": k, "pre_1355_1389": pre_k.mean(), "episode_1391_1409": ep_k.mean(),
                    "n_episode_rounds": int(c.loc[(slice(None), slice(1391, 1409)), k].notna()
                                            .groupby(level=1).any().sum()),
                    "slots_episode_below_pre": int((ep_k < pre_k.reindex(ep_k.index)).sum()), "n_slots": int(ep_k.notna().sum())})
    age = pd.DataFrame(age)
    # resolved-to-be CORR of rounds 1391-1392 (train already holds their full target)
    res["true_corr_1391_1392"] = float(sc[sc["round"].isin([1391, 1392])].corr_true.mean())
    res["api_corr_1391_1392"] = float(sc[sc["round"].isin([1391, 1392])].api_corr.mean())
    res["proxy_corr_1391_1392"] = float(sc[sc["round"].isin([1391, 1392])].corr_proxy.mean())

    # ICs on the TRUE target over the crash onset (live dates 10-20..11-04, rounds 1381-1392)
    onset_ic = IC.loc["2026-10-20":"2026-11-04"].mean()
    ic_tab["onset_ic_true"] = onset_ic
    res["onset_ic_cosine_with_history"] = float(onset_ic @ hist_ic / (np.linalg.norm(onset_ic) * np.linalg.norm(hist_ic)))
    res["onset_ic_align_mean"] = float(al.loc["2026-10-20":"2026-11-04"].mean())

    # backtest CORR by the BTC return over the target window (ex post regime)
    bclose = btc_long()
    fwd = pd.Series({d: bclose.asof(d + pd.Timedelta(days=30)) / bclose.asof(d + pd.Timedelta(days=2)) - 1
                     for d in book.index}, name="btc_fwd")
    B = pd.concat([book, fwd, H["ic_align"] if "ic_align" in H else al], axis=1).dropna(subset=["book_corr", "btc_fwd"])
    B["bucket"] = pd.cut(B.btc_fwd, [-1, -.2, -.1, 0, .1, .2, 5])
    btc_tab = B.groupby("bucket", observed=True).agg(n=("book_corr", "size"), book_corr=("book_corr", "mean"),
                                                      ic_align=("ic_align", "mean"))
    b_, t_, r2_ = nw_t(B["book_corr"], B[["btc_fwd"]])
    res["book_corr_on_btc_fwd"] = {"beta": float(b_[0]), "t": float(t_[0]), "r2": float(r2_)}
    E = pd.concat([S[["corr_dist_z", "knn_z"]], fwd], axis=1).dropna()
    res["shift_vs_btc_fwd_spearman"] = {c_: float(E[c_].corr(E.btc_fwd, method="spearman"))
                                        for c_ in ["corr_dist_z", "knn_z"]}
    res["onset_btc_fwd_mean"] = float(pd.Series({d: bclose.asof(d + pd.Timedelta(days=30)) /
                                                 bclose.asof(d + pd.Timedelta(days=2)) - 1
                                                 for d in pd.date_range("2026-10-20", "2026-11-04", freq="B")}).mean())
    age.to_csv(os.path.join(OUT, "e265_matched_age.csv"), index=False)
    btc_tab.to_csv(os.path.join(OUT, "e265_btc_buckets.csv"))
    B.to_csv(os.path.join(OUT, "e265_book_btc.csv"))
    print("\n== matched age\n", age.round(4).to_string())
    print("\n== btc buckets\n", btc_tab.round(4).to_string())

    # 8 -----------------------------------------------------------------
    # book exposures (mean per-date rank of every submitted slot) and a first-order
    # split of the change in sum(exposure x IC) into an exposure channel (the
    # covariates moved, payoffs held at history) and a payoff channel (the ICs moved)
    m = lp.merge(P[["symbol", "date"] + feats], on=["symbol", "date"])
    m["r"] = m.groupby(["slot", "date"]).prediction.rank(pct=True)
    bk = m.groupby(["date", "symbol"]).agg(**{f: (f, "first") for f in feats}, pred=("r", "mean")).reset_index()
    e = bk.groupby("date").apply(lambda g: g[feats].corrwith(g.pred, method="spearman"), include_groups=False)
    ex = pd.DataFrame({"pre": e.loc[PRE[0]:"2026-10-19"].mean(), "onset": e.loc["2026-10-20":"2026-11-04"].mean(),
                       "episode": e.loc[EP[0]:EP[1]].mean()})
    ex = ex.join(ic_tab[["hist_mean_ic", "onset_ic_true", "episode_ic_proxy"]])
    ex["group"] = ex.index.str.replace("feature_", "").str.replace(r"_(avg|ewa)?_?\d+d$", "", regex=True)
    dec = []
    for win, icn in [("onset", "onset_ic_true"), ("episode", "episode_ic_proxy")]:
        d_ = pd.DataFrame({"exposure_channel": (ex[win] - ex.pre) * ex.hist_mean_ic,
                           "payoff_channel": ex[win] * (ex[icn] - ex.hist_mean_ic), "group": ex.group})
        g_ = d_.groupby("group").sum()
        g_.loc["TOTAL"] = g_.sum()
        g_["window"] = win
        dec.append(g_)
    dec = pd.concat(dec)
    res["exposure_ic_base"] = float((ex.pre * ex.hist_mean_ic).sum())
    ex.to_csv(os.path.join(OUT, "e265_book_exposure.csv"))
    dec.to_csv(os.path.join(OUT, "e265_decomposition.csv"))
    print("\n== decomposition\n", dec.round(4).to_string())

    # write ---------------------------------------------------------------
    per_slot.to_csv(os.path.join(OUT, "e265_per_slot.csv"))
    shift_tab.to_csv(os.path.join(OUT, "e265_shift_table.csv"), index=False)
    auc_tab.to_csv(os.path.join(OUT, "e265_episode_auc.csv"), index=False)
    iw.to_csv(os.path.join(OUT, "e265_iw_backtest.csv"))
    ic_tab.to_csv(os.path.join(OUT, "e265_ic_table.csv"))
    race.to_csv(os.path.join(OUT, "e265_horse_race.csv"), index=False)
    expo.to_csv(os.path.join(OUT, "e265_exposure.csv"))
    coef.to_csv(os.path.join(OUT, "e265_ridge_coef.csv"))
    pd.concat([al, alp], axis=1).to_csv(os.path.join(OUT, "e265_ic_align.csv"))
    w.to_csv(os.path.join(OUT, "e265_iw_weights.csv"))
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))
    for name, df in [("per slot", per_slot), ("shift", shift_tab), ("auc", auc_tab), ("iw", iw),
                     ("ic", ic_tab), ("race", race), ("exposure", expo)]:
        print("\n==", name)
        print(df.round(4).to_string())


if __name__ == "__main__":
    main()
