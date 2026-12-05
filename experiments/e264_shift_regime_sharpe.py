"""
E264: CORR and sharpe.p of every submitted slot in covariate-shift vs normal periods.

Slots: registry.ORDER minus NOT_SUBMITTED. Series: each slot's per_period file, i.e.
slots.slot_run. Shift labels come from E263's feature-only series
(results/reports/crypto/e263_covariate_shift/):

  z1     corr_dist_z >= 1     (primary)
  z15    corr_dist_z >= 1.5
  auc    the date falls in a 20-date domain-classifier window whose AUC >= the
         historical median AUC

CORR uses every period the slot has a resolved target. payout / sharpe.p use the
periods where the meta model is available too. For these 26 slots both sets are the
same, because every backtest forecast starts after the meta history does (2024-05-07).

    python3 experiments/e264_shift_regime_sharpe.py
"""
import base64
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.live import registry as R                       # noqa: E402
from src.analysis import slots                           # noqa: E402
from src.analysis.results_table import charged_corr, target_of   # noqa: E402
from src.prediction.metrics import summarize             # noqa: E402

E263 = "results/reports/crypto/e263_covariate_shift"
OUT = "results/reports/crypto/e264_shift_regime_sharpe"
BOOK = None
COMMON = ("2025-01-01", "2026-02-19")
LAG = 20


def labels():
    d = pd.read_csv(os.path.join(E263, "e263_corr_drift.csv"), index_col=0, parse_dates=True)
    h = pd.read_csv(os.path.join(E263, "e263_domain_auc_history.csv"), index_col=0, parse_dates=["end"])
    h.index = pd.to_datetime(h.index)
    lab = pd.DataFrame(index=d.index)
    lab["z1"] = d.corr_dist_z >= 1
    lab["z15"] = d.corr_dist_z >= 1.5
    lab["auc"] = False
    med = h.auc.median()
    for a, r in h.iterrows():
        if r.auc >= med:
            lab.loc[a:r.end, "auc"] = True
    lab["auc_covered"] = False
    for a, r in h.iterrows():
        lab.loc[a:r.end, "auc_covered"] = True
    lab = lab[d.corr_dist_z.notna()]
    return lab


def nw_gap_t(x, flag, lag=LAG):
    """Newey-West t of the mean difference shift - normal (regression on a dummy)."""
    y = x.to_numpy(float)
    f = flag.to_numpy(float)
    X = np.column_stack([np.ones_like(f), f])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, lag + 1):
        G = u[L:].T @ u[:-L]
        S += (1 - L / (lag + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    V = XtXi @ S @ XtXi
    return b[1], b[1] / np.sqrt(V[1, 1])


BOOK_BMC = os.path.join(OUT, "e264_bmc_book.csv")


def book_bmc(sub):
    """
    BMC of each slot against the BOOK CONSENSUS: on each date, the mean of the
    per-date percentile ranks of every OTHER submitted slot's prediction
    (leave-one-out, so a slot is never scored against itself). Each slot is
    scored on its own target over the dates its forecast covers. On those dates
    the consensus is built from whichever other slots also cover them, so before
    2025-01-01 and after 2026-02-19 it holds 24-25 slots, and 25 in between.
    Cached to e264_bmc_book.csv.
    """
    if os.path.exists(BOOK_BMC):
        return pd.read_csv(BOOK_BMC, index_col=0, parse_dates=True)
    from src.prediction.metrics import per_period_bmc, per_period_corr
    preds, frames = {}, {}
    for s in sub:
        model, run, _ = slots.slot_run(s)
        f = pd.read_csv("results/forecast/crypto/%s/%s.csv" % (model, run), comment="#")
        f["date"] = pd.to_datetime(f["date"])
        tgt = [c for c in f if c.startswith("target_")][0]
        f = f[["symbol", "date", "prediction", tgt] + (["meta_model"] if "meta_model" in f else [])]
        f["rank"] = f.groupby("date")["prediction"].rank(pct=True)
        frames[s] = (f, tgt)
        preds[s] = f.set_index(["symbol", "date"])["rank"]
    R_ = pd.DataFrame(preds)
    tot, cnt = R_.sum(1, min_count=1), R_.notna().sum(1)
    out = {}
    for s in sub:
        f, tgt = frames[s]
        idx = f.set_index(["symbol", "date"]).index
        own = R_[s].reindex(idx).to_numpy()
        loo = ((tot.reindex(idx) - own) / (cnt.reindex(idx) - 1)).to_numpy()
        f = f.assign(book=loo)
        out[s] = per_period_bmc(f, "prediction", "book", tgt, "date")
        if "meta_model" in f and s == sub[0]:
            # wiring check: the same function on the meta model must reproduce the stored mmc
            m = per_period_bmc(f, "prediction", "meta_model", tgt, "date")
            model, run, _ = slots.slot_run(s)
            st = pd.read_csv("results/per_period/crypto/%s/%s.csv" % (model, run), parse_dates=["date"]).set_index("date")["mmc"]
            gap = float((m - st.reindex(m.index)).abs().max())
            print("BMC wiring check on %s: max |recomputed mmc - stored mmc| = %.2e" % (s, gap))
            assert gap < 1e-9
    out = pd.DataFrame(out)
    out.index.name = "date"
    out.to_csv(BOOK_BMC)
    return out


def series(name):
    model, run, _ = slots.slot_run(name)
    f = pd.read_csv("results/per_period/crypto/%s/%s.csv" % (model, run))
    f["date"] = pd.to_datetime(f["date"])
    f = f.set_index("date").sort_index()
    corr = charged_corr(f)
    out = pd.DataFrame({"corr": corr})
    out["payout"] = (0.1 * corr + f["mmc"]).where(f["mmc"].notna())
    out["mmc"] = f["mmc"]
    out["bmc_book"] = BOOK.get(name)
    return out, target_of("crypto", model, run)


def regime_rows(name, s, tgt, lab, label, window):
    j = s.join(lab[[label]], how="inner")
    if window:
        j = j.loc[window[0]:window[1]]
    row = {"slot": name, "tgt": tgt[-2:] if tgt else "?", "staked": name in slots._staked()}
    for k, m in (("shift", j[label]), ("normal", ~j[label])):
        c = j.loc[m, "corr"].dropna()
        p = j.loc[m, "payout"].dropna()
        sc, sp = summarize(c), summarize(p)
        row["n_%s" % k] = len(c)
        row["CORR_%s" % k] = sc["mean"]
        row["c.sharpe_%s" % k] = sc["sharpe"]
        row["n_pay_%s" % k] = len(p)
        row["payout_%s" % k] = sp["mean"]
        row["p.sharpe_%s" % k] = sp["sharpe"]
        row["MMC_%s" % k] = j.loc[m, "mmc"].dropna().mean()
        row["BMC_%s" % k] = j.loc[m, "bmc_book"].dropna().mean()
    jc = j.dropna(subset=["corr"])
    row["dCORR"], row["t_dCORR"] = nw_gap_t(jc["corr"], jc[label])
    jp = j.dropna(subset=["payout"])
    row["dpay"], row["t_dpay"] = nw_gap_t(jp["payout"], jp[label])
    row["window"] = "%s..%s" % (str(j.index.min())[:10], str(j.index.max())[:10])
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    lab = labels()
    sub = [s for s in R.ORDER if s not in R.NOT_SUBMITTED]
    global BOOK
    BOOK = book_bmc(sub)
    data = {s: series(s) for s in sub}
    tables = {}
    for label in ("z1", "z15", "auc"):
        lb = lab if label != "auc" else lab[lab.auc_covered]
        for wname, window in (("native", None), ("common", COMMON)):
            rows = [regime_rows(s, *data[s], lb, label, window) for s in sub]
            t = pd.DataFrame(rows).sort_values("p.sharpe_normal", ascending=False)
            t.to_csv(os.path.join(OUT, "e264_%s_%s.csv" % (label, wname)), index=False)
            tables[(label, wname)] = t
    t = tables[("z1", "native")]
    cols = ["slot", "tgt", "n_shift", "n_normal", "CORR_shift", "CORR_normal", "t_dCORR",
            "p.sharpe_shift", "p.sharpe_normal", "payout_shift", "payout_normal", "t_dpay"]
    print(t[cols].round(4).to_string(index=False))
    report(tables, lab)


def fmt(t, cols):
    t = t[cols].copy()
    t["staked"] = t.pop("staked").map({True: "$", False: ""}) if "staked" in t else ""
    return t.to_html(index=False, border=0, float_format=lambda x: "%.4f" % x)


PLOTS = [("p.sharpe", "p.sharpe (0.1*CORR + MMC, meta-model sample)"),
         ("MMC", "mean MMC (meta-model sample)"),
         ("CORR", "mean CORR (every resolved period)"),
         ("BMC", "mean BMC vs leave-one-out book consensus")]
LABEL_NAMES = {"z1": "corr_dist_z >= 1", "auc": "domain-AUC window >= median"}


def plot(tables, metric, title, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    for ax, w in zip(axes, ("native", "common")):
        t = tables[(label, w)].sort_values("%s_normal" % metric)
        y = np.arange(len(t))
        ax.barh(y - .2, t["%s_normal" % metric], .4, label="normal")
        ax.barh(y + .2, t["%s_shift" % metric], .4, label="shift (%s)" % LABEL_NAMES[label])
        ax.set_yticks(y)
        ax.set_yticklabels(t.slot, fontsize=7)
        ax.set_title("%s by regime, %s window" % (title, w), fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "e264_%s_%s.png" % (metric.replace(".", ""), label))
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return base64.b64encode(open(p, "rb").read()).decode()


def report(tables, lab):
    figs = "".join(
        '<h3>%s: %s</h3><figure><img style="width:100%%" src="data:image/png;base64,%s"></figure>'
        % (LABEL_NAMES[label], title, plot(tables, metric, title, label))
        for label in ("z1", "auc") for metric, title in PLOTS)
    cols = ["slot", "tgt", "staked", "n_shift", "n_normal", "CORR_shift", "CORR_normal", "dCORR", "t_dCORR",
            "c.sharpe_shift", "c.sharpe_normal", "MMC_shift", "MMC_normal", "BMC_shift", "BMC_normal", "p.sharpe_shift", "p.sharpe_normal",
            "payout_shift", "payout_normal", "dpay", "t_dpay"]
    lines = []
    for (label, w), t in tables.items():
        lines.append("<tr><td>%s</td><td>%s</td><td>%d / %d</td><td>%d of %d</td><td>%d of %d</td>"
                     "<td>%.3f</td><td>%.3f</td><td>%d</td><td>%d</td></tr>" % (
                         label, w, t.n_shift.median(), t.n_normal.median(),
                         (t["p.sharpe_shift"] < t["p.sharpe_normal"]).sum(), len(t),
                         (t["CORR_shift"] < t["CORR_normal"]).sum(), len(t),
                         t["p.sharpe_shift"].median(), t["p.sharpe_normal"].median(),
                         (t.t_dpay <= -2).sum(), (t.t_dCORR <= -2).sum()))
    sections = []
    for label, desc in (("z1", "corr_dist_z &ge; 1 (primary)"), ("z15", "corr_dist_z &ge; 1.5"),
                        ("auc", "domain-AUC window &ge; historical median (dates covered by a window only)")):
        for w in ("native", "common"):
            sections.append("<h3>%s, %s window</h3>%s" % (desc, w, fmt(tables[(label, w)], cols)))
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>E264 shift-regime sharpe</title>
<style>body{{font-family:sans-serif;max-width:1400px;margin:auto;padding:14px;font-size:12px}}
table{{border-collapse:collapse}}td,th{{padding:2px 6px;border-bottom:1px solid #ddd;text-align:right}}
.verdict{{background:#f4f4f4;padding:8px 12px;border-left:4px solid #555}}</style></head><body>
<h1>E264: submitted slots in covariate-shift vs normal periods</h1>
<p>26 slots = <code>registry.ORDER</code> minus <code>NOT_SUBMITTED</code>. Shift labels come from E263 and use features only, no targets.
<b>CORR</b> uses every period with a resolved target. <b>payout / sharpe.p</b> use the periods where the meta model is available.
For these slots the two samples are the same: every backtest forecast starts on or after 2024-07-25 and the meta history starts on 2024-05-07,
so there is no CORR history before the meta model without refitting the slots. Native windows: 510, 470 or 297 periods.
Common window: {COMMON[0]}..{COMMON[1]} (297 periods, all 26 present). <code>t_dCORR</code> and <code>t_dpay</code>: Newey-West lag-20 t of shift minus normal.
SACI_03 is scored on the 60-day label (<code>tgt</code> 60). $ = staked.</p>
<h2>Summary</h2>
<table><tr><th>label</th><th>window</th><th>median n shift / normal</th><th>p.sharpe lower in shift</th><th>CORR lower in shift</th>
<th>median p.sharpe shift</th><th>median p.sharpe normal</th><th>t_dpay &le; -2</th><th>t_dCORR &le; -2</th></tr>{''.join(lines)}</table>
<p><b>BMC (book consensus).</b> On each date the reference is the mean per-date percentile rank of every OTHER submitted slot's prediction
(leave-one-out), scored with the same <code>correlation_contribution</code> as MMC over every date the slot has a forecast. It measures what a slot
adds beyond the rest of our own book, which is a different question from MMC. Why not the repo's own BMC: In Numerai Crypto the repo's BMC reference (<code>load_reference</code>) IS the published meta model,
so the stored <code>bmc</code> series equals <code>mmc</code> exactly (max |bmc - mmc| = 0). Its sample is also the meta-model sample, because no slot has a
forecast on dates before the meta model. A BMC on a longer window would need both a non-meta benchmark and slot forecasts before 2024-07-25, which means refitting the slots.</p>
<h2>Regime bars</h2>{figs}
<h2>Per slot (sorted by p.sharpe in normal periods)</h2>{''.join(sections)}
</body></html>"""
    p = os.path.join(OUT, "E264_shift_regime_sharpe.html")
    open(p, "w").write(html)
    print(p)


if __name__ == "__main__":
    main()
