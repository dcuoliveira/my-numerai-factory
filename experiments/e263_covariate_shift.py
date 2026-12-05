"""
E263: measure covariate shift in Numerai Crypto from the live covariates.

Each Numerai Crypto feature is rank-binned per date (5/20/50/20/5), so its
marginal is the same on every date by construction. A per-feature PSI or KS
between train and live is therefore degenerate. Shift can still show up in
four places, and this script measures each of them:

  A. feed parity   live_history vs train.parquet on the (symbol, date) cells
                   both files carry, as the agreement rate per feature and per date
  B. universe      symbols per date, entrants, tenure, neutral 0.5 and NaN rates
  C. joint law     each date's 22x22 Spearman matrix, its distance to a trailing
                   reference and a z-score against that distance's own history
  D. adversarial   a LightGBM domain classifier between a trailing 250-date
                   window and the next 20 dates. Its historical AUC is the null
                   for the AUC of the post-train live window.
  E. usefulness    do the historical shift series line up with the realized
                   payout of deployed slots? Includes a nearest-regime analogue
                   for the latest live date.

    python3 experiments/e263_covariate_shift.py

Writes results/reports/crypto/e263_covariate_shift/ (csv, png, summary.json).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.getcwd())

OUT = "results/reports/crypto/e263_covariate_shift"
TRAIN = "data/crypto/v2.0/train.parquet"
LIVE = "data/crypto/live/live_history.parquet"
REF = 250          # trailing reference length (dates)
WIN = 20           # comparison window (dates)
GAP = 0            # dates skipped between reference and window
SLOTS = ["CURUPIRA_01", "CURUPIRA_05", "CURUPIRA_08", "CU_SA_IA_BO_01"]
SEED = 0


def load():
    t = pd.read_parquet(TRAIN).reset_index()
    l = pd.read_parquet(LIVE)
    feats = [c for c in t if c.startswith("feature_")]
    t["date"] = pd.to_datetime(t["date"])
    l["date"] = pd.to_datetime(l["date"])
    return t, l, feats


# ----------------------------------------------------------------------- A --
def parity(t, l, feats):
    m = t.merge(l, on=["symbol", "date"], suffixes=("_t", "_l"))
    per_feat = {}
    for f in feats:
        a, b = m[f + "_t"], m[f + "_l"]
        both_nan = a.isna() & b.isna()
        per_feat[f] = float(((a == b) | both_nan).mean())
    eq = np.column_stack([((m[f + "_t"] == m[f + "_l"]) | (m[f + "_t"].isna() & m[f + "_l"].isna()))
                          for f in feats])
    m["row_agree"] = eq.mean(1)
    per_date = m.groupby("date")["row_agree"].mean()
    tdates = set(t.date.unique())
    ldates = sorted(l.date.unique())
    cover = pd.DataFrame({
        "date": ldates,
        "in_train": [d in tdates for d in ldates],
        "n_live": l.groupby("date").size().reindex(ldates).values,
        "n_train": t.groupby("date").size().reindex(ldates).values,
        "n_matched": m.groupby("date").size().reindex(ldates).values,
    })
    return per_feat, per_date, cover, m


# ----------------------------------------------------------------------- B --
def panel(t, l, feats):
    """Train rows, then live rows for dates after the train file ends."""
    tail = l[l.date > t.date.max()].copy()
    tail["src"] = "live"
    p = t[["symbol", "date"] + feats].copy()
    p["src"] = "train"
    return pd.concat([p, tail[["symbol", "date"] + feats + ["src"]]], ignore_index=True)


def universe(p, feats):
    p = p.sort_values(["date", "symbol"])
    first = p.groupby("symbol")["date"].transform("min")
    dates = np.array(sorted(p.date.unique()))
    didx = {d: i for i, d in enumerate(dates)}
    p = p.assign(tenure=p.date.map(didx) - first.map(didx))
    rows = []
    prev = None
    for d, g in p.groupby("date"):
        s = set(g.symbol)
        X = g[feats].to_numpy()
        rows.append({
            "date": d, "src": g.src.iloc[0], "n": len(s),
            "entrants": len(s - prev) if prev is not None else np.nan,
            "exits": len(prev - s) if prev is not None else np.nan,
            "median_tenure": float(g.tenure.median()),
            "share_new_lt60": float((g.tenure < 60).mean()),
            "nan_rate": float(np.isnan(X).mean()),
            "all_neutral_rows": float((np.nan_to_num(X, nan=.5) == .5).all(1).mean()),
        })
        prev = s
    return pd.DataFrame(rows).set_index("date")


# ----------------------------------------------------------------------- C --
def corr_vectors(p, feats):
    iu = np.triu_indices(len(feats), 1)
    out = {}
    for d, g in p.groupby("date"):
        X = g[feats].fillna(.5).to_numpy()
        if len(X) < 30:
            continue
        r = spearmanr(X).correlation
        out[d] = np.nan_to_num(r[iu])
    return pd.DataFrame(out).T.sort_index()


def corr_drift(V):
    """Distance of each date's corr vector to the mean of the REF dates before it."""
    A = V.to_numpy()
    d = np.full(len(A), np.nan)
    for i in range(REF, len(A)):
        ref = A[i - REF:i].mean(0)
        d[i] = np.sqrt(((A[i] - ref) ** 2).sum())
    s = pd.Series(d, V.index, name="corr_dist")
    # z against the distance's own trailing history (ex ante)
    mu = s.shift(1).rolling(REF, min_periods=60).mean()
    sd = s.shift(1).rolling(REF, min_periods=60).std()
    return pd.DataFrame({"corr_dist": s, "corr_dist_z": (s - mu) / sd})


def analogues(V, target_date, k=20, exclude_last=WIN):
    A = V.loc[:target_date].iloc[:-exclude_last - 1]
    dist = np.sqrt(((A.to_numpy() - V.loc[target_date].to_numpy()) ** 2).sum(1))
    return pd.Series(dist, A.index).nsmallest(k)


# ----------------------------------------------------------------------- D --
def domain_auc(p, feats, ref_dates, win_dates, n_max=60000, folds=4):
    a = p[p.date.isin(ref_dates)]
    b = p[p.date.isin(win_dates)]
    rng = np.random.default_rng(SEED)
    if len(a) > n_max:
        a = a.iloc[rng.choice(len(a), n_max, replace=False)]
    df = pd.concat([a.assign(y=0), b.assign(y=1)])
    X = df[feats].to_numpy(np.float32)
    y = df.y.to_numpy()
    # fold by DATE so no date is split across train and test
    ud = np.array(sorted(df.date.unique()))
    fold_of = {d: i % folds for i, d in enumerate(rng.permutation(ud))}
    f = df.date.map(fold_of).to_numpy()
    pred = np.zeros(len(df))
    imp = np.zeros(len(feats))
    w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)
    for k in range(folds):
        tr, te = f != k, f == k
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                               min_child_samples=200, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, verbose=-1, random_state=SEED, n_jobs=8)
        m.fit(X[tr], y[tr], sample_weight=w[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
        imp += m.booster_.feature_importance("gain")
    return roc_auc_score(y, pred), pd.Series(imp / imp.sum(), feats)


def adversarial(p, feats):
    dates = np.array(sorted(p.date.unique()))
    last_train = p[p.src == "train"].date.max()
    live_win = dates[dates > last_train]
    hist = []
    for i in range(REF, len(dates) - WIN - 1, WIN):
        if dates[i + WIN - 1] > last_train:
            break
        auc, _ = domain_auc(p, feats, dates[i - REF:i], dates[i + GAP:i + GAP + WIN])
        hist.append({"anchor": dates[i], "end": dates[i + WIN - 1], "auc": auc})
    hist = pd.DataFrame(hist).set_index("anchor")
    i0 = int(np.searchsorted(dates, live_win[0]))
    live_auc, live_imp = domain_auc(p, feats, dates[i0 - REF:i0], live_win)
    # the train window directly before it, as a like-for-like baseline
    j0 = i0 - len(live_win)
    prev_auc, prev_imp = domain_auc(p, feats, dates[j0 - REF:j0], dates[j0:i0])
    return hist, {"live_auc": live_auc, "live_dates": [str(live_win[0])[:10], str(live_win[-1])[:10]],
                  "n_live_dates": int(len(live_win)), "prev_window_auc": prev_auc}, live_imp, prev_imp


# ----------------------------------------------------------------------- E --
def slot_payouts():
    from src.analysis import slots
    out = {}
    for s in SLOTS:
        r = slots.slot_series(s)
        if r is not None:
            pay = r.payout.copy()
            pay.index = pd.to_datetime(pay.index)
            out[s] = pay
    return out


def nw_t(x, y, lag=WIN):
    """Newey-West t of the slope of y on standardized x (overlapping targets)."""
    x = (x - x.mean()) / x.std()
    y = y - y.mean()
    b = (x * y).sum() / (x * x).sum()
    e = y - b * x
    u = (x * e).to_numpy()
    n = len(u)
    s = (u * u).sum()
    for L in range(1, lag + 1):
        s += 2 * (1 - L / (lag + 1)) * (u[L:] * u[:-L]).sum()
    se = np.sqrt(s) / (x * x).sum()
    return b, b / se


def usefulness(drift, univ, hist, pays):
    rows = []
    signals = {
        "corr_dist": drift.corr_dist, "corr_dist_z": drift.corr_dist_z,
        "entrants": univ.entrants.rolling(WIN).sum(), "share_new_lt60": univ.share_new_lt60,
        "all_neutral_rows": univ.all_neutral_rows,
    }
    for slot, pay in pays.items():
        fwd = pay.rolling(WIN).mean().shift(-(WIN - 1))     # mean payout over [t, t+19]
        for name, sig in signals.items():
            j = pd.concat([sig.rename("s"), pay.rename("p"), fwd.rename("f")], axis=1).dropna()
            if len(j) < 60:
                continue
            b_same, t_same = nw_t(j.s, j.p)
            b_fwd, t_fwd = nw_t(j.s, j.f)
            rows.append({"slot": slot, "signal": name, "n": len(j),
                         "rho_same": spearmanr(j.s, j.p).correlation, "t_same": t_same,
                         "rho_fwd20": spearmanr(j.s, j.f).correlation, "t_fwd20": t_fwd})
        # window AUC vs mean payout on that window
        w = []
        for a, r in hist.iterrows():
            seg = pay.loc[a:r.end]
            if len(seg) >= WIN // 2:
                w.append((r.auc, seg.mean()))
        if len(w) >= 8:
            w = np.array(w)
            rows.append({"slot": slot, "signal": "domain_auc(window)", "n": len(w),
                         "rho_same": spearmanr(w[:, 0], w[:, 1]).correlation, "t_same": np.nan,
                         "rho_fwd20": np.nan, "t_fwd20": np.nan})
    return pd.DataFrame(rows)


def plots(drift, univ, hist, live, parity_date, pays, cover):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.analysis import btc_regimes as br
    bears = br.bear_periods()
    fig, ax = plt.subplots(5, 1, figsize=(11, 15), sharex=False)
    lt = univ[univ.src == "train"].index.max()

    def mark(a):
        a.axvline(lt, color="k", ls="--", lw=.8)
        lo, hi = univ.index.min(), univ.index.max()
        br.shade_bears(a, bears, lo, hi)

    ax[0].plot(drift.index, drift.corr_dist, lw=.7)
    ax[0].set_title("C. distance of the per-date feature Spearman matrix to its trailing %d-date mean" % REF)
    mark(ax[0])
    ax[1].plot(drift.index, drift.corr_dist_z, lw=.7)
    ax[1].axhline(2, color="r", lw=.6)
    ax[1].set_title("C. same, z-scored against its own trailing history")
    mark(ax[1])
    ax[2].plot(hist.index, hist.auc, "o-", ms=3, label="train window vs next %d dates" % WIN)
    ax[2].axhline(live["live_auc"], color="r", label="post-train live window (%d dates): %.3f" %
                  (live["n_live_dates"], live["live_auc"]))
    ax[2].axhline(.5, color="grey", lw=.6)
    ax[2].set_title("D. domain-classifier AUC (trailing %d dates vs window)" % REF)
    ax[2].legend(fontsize=8)
    mark(ax[2])
    ax[3].plot(univ.index, univ.share_new_lt60, lw=.7, label="share of symbols with < 60 dates of tenure")
    ax[3].plot(univ.index, univ.all_neutral_rows, lw=.7, label="share of all-0.5 rows")
    ax[3].set_title("B. universe")
    ax[3].legend(fontsize=8)
    mark(ax[3])
    ax[4].plot(parity_date.index, parity_date.values, "o-", ms=3)
    ax[4].set_title("A. live vs train feature agreement on shared (symbol, date) cells")
    ax[4].set_ylim(min(.9, parity_date.min() - .02), 1.005)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e263_shift_panels.png"), dpi=110)

    fig, ax = plt.subplots(len(pays), 1, figsize=(11, 3 * len(pays)))
    for a, (s, pay) in zip(np.atleast_1d(ax), pays.items()):
        j = pd.concat([drift.corr_dist_z, pay.rolling(WIN).mean().shift(-(WIN - 1))], axis=1).dropna()
        a.plot(j.index, j.iloc[:, 1], lw=.8, label="%s fwd-20 mean payout" % s)
        a2 = a.twinx()
        a2.plot(j.index, j.iloc[:, 0], lw=.5, color="C1", alpha=.7, label="corr_dist_z")
        a.legend(loc="upper left", fontsize=8)
        a2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e263_shift_vs_payout.png"), dpi=110)


def main():
    os.makedirs(OUT, exist_ok=True)
    t, l, feats = load()
    per_feat, per_date, cover, m = parity(t, l, feats)
    pd.Series(per_feat).sort_values().to_csv(os.path.join(OUT, "e263_parity_by_feature.csv"))
    cover.to_csv(os.path.join(OUT, "e263_parity_coverage.csv"), index=False)
    per_date.to_csv(os.path.join(OUT, "e263_parity_by_date.csv"))
    print("A. parity: %d matched cells over %d dates; agreement min/median %.4f / %.4f"
          % (len(m), per_date.size, min(per_feat.values()), np.median(list(per_feat.values()))))

    p = panel(t, l, feats)
    univ = universe(p, feats)
    univ.to_csv(os.path.join(OUT, "e263_universe.csv"))
    V = corr_vectors(p, feats)
    drift = corr_drift(V)
    drift.to_csv(os.path.join(OUT, "e263_corr_drift.csv"))
    last = V.index.max()
    an = analogues(V, last)
    an.to_csv(os.path.join(OUT, "e263_analogues_latest.csv"))
    print("C. latest live date %s corr_dist %.3f z %.2f" % (last.date(), drift.corr_dist.iloc[-1], drift.corr_dist_z.iloc[-1]))

    hist, live, live_imp, prev_imp = adversarial(p, feats)
    hist.to_csv(os.path.join(OUT, "e263_domain_auc_history.csv"))
    pd.DataFrame({"live": live_imp, "prev_window": prev_imp}).sort_values("live", ascending=False) \
        .to_csv(os.path.join(OUT, "e263_domain_importance.csv"))
    live["hist_auc_pct_rank"] = float((hist.auc < live["live_auc"]).mean())
    print("D. live AUC %.3f (hist median %.3f, p95 %.3f, pct rank %.2f); previous window %.3f"
          % (live["live_auc"], hist.auc.median(), hist.auc.quantile(.95), live["hist_auc_pct_rank"], live["prev_window_auc"]))

    pays = slot_payouts()
    use = usefulness(drift, univ, hist, pays)
    use.to_csv(os.path.join(OUT, "e263_usefulness.csv"), index=False)
    print(use.round(3).to_string())

    an_pay = {}
    for s, pay in pays.items():
        hit = pay.reindex(an.index).dropna()
        an_pay[s] = {"n_analogue_dates_scored": int(hit.size),
                     "analogue_mean": float(hit.mean()) if hit.size else None,
                     "all_mean": float(pay.mean())}

    summary = {"parity_by_feature": per_feat, "parity_n_cells": int(len(m)),
               "live": live, "hist_auc": hist.auc.describe().to_dict(),
               "latest": {"date": str(last.date()), "corr_dist": float(drift.corr_dist.iloc[-1]),
                          "corr_dist_z": float(drift.corr_dist_z.iloc[-1]),
                          "corr_dist_hist_pct": float((drift.corr_dist.dropna() < drift.corr_dist.iloc[-1]).mean())},
               "analogue_payout": an_pay,
               "universe_tail": univ.tail(25).reset_index().astype(str).to_dict("records")}
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    plots(drift, univ, hist, live, per_date, pays, cover)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
