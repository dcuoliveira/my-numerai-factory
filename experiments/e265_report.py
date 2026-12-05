"""E265 report: read e265_shift_explains_live.py's outputs, draw the figures and
write E265_shift_explains_live.html (then `python3 -m src.analysis.html_pdf`)."""
import base64
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

sys.path.insert(0, os.getcwd())
from src.analysis.btc_regimes import bear_periods, shade_bears   # noqa: E402

OUT = "results/reports/crypto/e265_shift_explains_live"
EP = ("2026-11-03", "2026-11-27")
ONSET = ("2026-10-20", "2026-11-04")


def rd(name, **kw):
    return pd.read_csv(os.path.join(OUT, name), **kw)


def img(name):
    b = base64.b64encode(open(os.path.join(OUT, name), "rb").read()).decode()
    return '<figure><img style="width:100%%" src="data:image/png;base64,%s"></figure>' % b


def fmt(d, f="%.3f"):
    return d.to_html(float_format=lambda x: f % x, border=0, na_rep="-")


def span(ax):
    ax.axvspan(pd.Timestamp(EP[0]), pd.Timestamp(EP[1]), color="C3", alpha=.12, label="episode (rounds 1391-1409)")
    ax.axvspan(pd.Timestamp("2026-09-10"), pd.Timestamp("2026-11-02"), color="C2", alpha=.08,
               label="Sep-Oct 2026 shift (best live rounds)")


def btc_series():
    """Spot BTC close, extended with the daily-refreshed JACI price store."""
    from src.analysis.btc_regimes import btc_close
    a = btc_close()
    a.index = pd.to_datetime(a.index)
    j = pd.read_parquet("data/crypto/live/jaci_prices.parquet", columns=["symbol", "date", "close"])
    j = j[j.symbol == "BTC"].assign(date=lambda x: pd.to_datetime(x.date)).set_index("date")["close"].dropna()
    return pd.concat([a[a.index < j.index[0]], j]).sort_index()


def figures():
    sc = rd("e265_live_scores.csv", parse_dates=["date"])
    ir = pd.read_parquet(os.path.join(OUT, "e265_intraround_all.parquet"))
    B = rd("e265_book_btc.csv", index_col=0, parse_dates=True)
    btc = btc_series()

    # 1. the episode ------------------------------------------------------
    g = sc.groupby("date").agg(api=("api_corr", "mean"), true=("corr_true", "mean"),
                               apimmc=("api_mmc", "mean")).loc["2026-08-20":]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    ax[0].plot(g.index, g.api, "o-", ms=3, label="API CORR (resolved or provisional), slot mean")
    ax[0].plot(g.index, g.true, "s", ms=4, mfc="none", label="rescored on train.parquet target")
    ax[0].plot(g.index, g.apimmc, "o-", ms=3, color="C1", label="API MMC, slot mean")
    ax[0].axhline(0, color="k", lw=.5)
    span(ax[0])
    a2 = ax[0].twinx()
    b = btc.loc["2026-08-20":]
    a2.plot(b.index, b / 1000, color="grey", lw=.8)
    a2.set_ylabel("BTC close (k USD)", color="grey")
    ax[0].legend(fontsize=7, loc="lower left")
    ax[0].set_title("Live rounds by live date")
    c = ir[ir.name == "corr"].pivot_table(index=["slot", "round"], columns="day", values="v")
    pre = c.loc[(slice(None), slice(1355, 1389)), :].mean()
    ep = c.loc[(slice(None), slice(1391, 1409)), :].mean()
    old = c.loc[(slice(None), slice(1340, 1354)), :].mean()
    ax[1].plot(pre.index, pre, "o-", label="rounds 1355-1389 (resolved)")
    ax[1].plot(old.index, old, "o-", color="grey", label="rounds 1340-1354 (resolved)")
    ax[1].plot(ep.index, ep, "o-", color="C3", label="rounds 1391-1409 (provisional)")
    ax[1].axhline(0, color="k", lw=.5)
    ax[1].set_xlabel("scoring day of the round")
    ax[1].set_ylabel("provisional CORR, mean of slots")
    ax[1].set_title("Matched age: CORR on the same scoring day")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e265_episode.png"), dpi=110)
    plt.close(fig)

    # 2. shift measures ---------------------------------------------------
    S = rd("e265_shift_series.csv", index_col=0, parse_dates=True).loc["2024-01-01":]
    auc = rd("e265_episode_auc.csv", parse_dates=["start", "end"])
    hist = pd.read_csv("results/reports/crypto/e263_covariate_shift/e263_domain_auc_history.csv", parse_dates=["anchor", "end"])
    fig, ax = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    per = bear_periods(close=btc)
    for a, col, title in [(ax[0], "corr_dist_z", "Spearman-matrix distance, z (E263)"),
                          (ax[1], "knn_z", "kNN novelty of the date's rows vs trailing 250 dates, z"),
                          (ax[2], "persist_z", "cross-sectional feature persistence D vs D-5, z (low = fast reshuffle)")]:
        a.plot(S.index, S[col], lw=.7)
        a.plot(S.index, S[col].rolling(19).mean(), lw=1.4, color="k")
        a.axhline(0, color="k", lw=.4)
        a.set_title(title, fontsize=10)
        shade_bears(a, per, S.index[0], S.index[-1])
        span(a)
    h = hist[hist.anchor >= "2024-01-01"]
    ax[3].plot(h.end, h.auc, "o-", ms=3, label="E263 window AUC")
    ax[3].plot(auc.end, auc.auc, "s", color="C3", label="E265 windows from Jun 2026 (last = episode)")
    ax[3].axhline(hist.auc.median(), color="grey", lw=.6, ls="--", label="E263 median")
    ax[3].set_title("domain-classifier AUC: 19-20 date window vs its trailing 250 dates", fontsize=10)
    ax[3].legend(fontsize=7)
    span(ax[3])
    ax[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e265_shift_series.png"), dpi=110)
    plt.close(fig)

    # 3. importance weighting --------------------------------------------
    iw = rd("e265_iw_backtest.csv", index_col=0).sort_values("bt_corr")
    fig, ax = plt.subplots(figsize=(14, 5))
    y = np.arange(len(iw))
    ax.barh(y - .27, iw.bt_corr, .27, label="backtest CORR, unweighted")
    ax.barh(y, iw.iw_corr, .27, label="backtest CORR weighted to the episode's covariates (covariate-shift prediction)")
    ax.barh(y + .27, iw.ep_api_corr, .27, color="C3", label="episode, API provisional CORR")
    ax.set_yticks(y)
    ax.set_yticklabels(iw.index, fontsize=7)
    ax.axvline(0, color="k", lw=.5)
    ax.legend(fontsize=8)
    ax.set_title("What covariate shift alone predicts for the episode vs what happened")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e265_iw.png"), dpi=110)
    plt.close(fig)

    # 4. ICs and decomposition -------------------------------------------
    ic = rd("e265_ic_table.csv", index_col=0)
    dec = rd("e265_decomposition.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.4, 1]})
    y = np.arange(len(ic))
    ax[0].barh(y - .27, ic.hist_mean_ic, .27, label="history 2021-06..2026-09 (true target)")
    ax[0].barh(y, ic.onset_ic_true, .27, label="onset 10-20..11-04 (true target)")
    ax[0].barh(y + .27, ic.episode_ic_proxy, .27, label="episode 11-03..11-27 (price proxy)")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(ic.index.str.replace("feature_", ""), fontsize=7)
    ax[0].axvline(0, color="k", lw=.5)
    ax[0].legend(fontsize=7)
    ax[0].set_title("per-feature IC (Spearman with the target), mean per date")
    on = dec[dec.window == "onset"].drop(columns="window").drop("TOTAL")
    ep_ = dec[dec.window == "episode"].drop(columns="window").drop("TOTAL")
    y = np.arange(len(on))
    ax[1].barh(y - .2, on.exposure_channel, .2, color="C0", label="exposure channel, onset")
    ax[1].barh(y, on.payoff_channel, .2, color="C3", label="payoff channel, onset (true)")
    ax[1].barh(y + .2, ep_.payoff_channel, .2, color="C3", alpha=.45, label="payoff channel, episode (proxy)")
    ax[1].barh(y + .4, ep_.exposure_channel, .2, color="C0", alpha=.45, label="exposure channel, episode")
    ax[1].set_yticks(y + .1)
    ax[1].set_yticklabels(on.index, fontsize=8)
    ax[1].axvline(0, color="k", lw=.5)
    ax[1].legend(fontsize=7)
    ax[1].set_title("change in sum(book exposure x IC), by feature group")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e265_ic.png"), dpi=110)
    plt.close(fig)

    # 5. book CORR vs IC alignment and shift ------------------------------
    al = rd("e265_ic_align.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    H = B.join(S[["corr_dist_z", "knn_z"]]).dropna()
    for a, col, lab in [(ax[0], "ic_align", "IC alignment with history (ex post)"),
                        (ax[1], "corr_dist_z", "corr_dist_z (feature-only)"),
                        (ax[2], "knn_z", "kNN novelty z (feature-only)")]:
        a.scatter(H[col], H.book_corr, s=5, alpha=.5)
        a.set_xlabel(lab)
        a.set_ylabel("book-median backtest CORR")
        a.set_title("Spearman %.2f" % H[col].corr(H.book_corr, method="spearman"), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e265_race.png"), dpi=110)
    plt.close(fig)


def main():
    figures()
    s = json.load(open(os.path.join(OUT, "summary.json")))
    shift = rd("e265_shift_table.csv").set_index("measure")
    auc = rd("e265_episode_auc.csv")
    iw = rd("e265_iw_backtest.csv", index_col=0)
    race = rd("e265_horse_race.csv").set_index("regressor")
    age = rd("e265_matched_age.csv").set_index("day")
    btc = rd("e265_btc_buckets.csv", index_col=0)
    dec = rd("e265_decomposition.csv", index_col=0)
    per_slot = rd("e265_per_slot.csv", index_col=0)
    ic = rd("e265_ic_table.csv", index_col=0)
    ex = rd("e265_book_exposure.csv", index_col=0)
    tot = dec.loc["TOTAL"].set_index("window")
    ep_auc = auc[auc.episode].iloc[0]
    prev = auc[~auc.episode].tail(2)
    pct = lambda x: "%d%%" % round(100 * x)
    vol_on = ic.loc[ic.index.str.startswith("feature_volume"), "onset_ic_true"].mean()
    vol_h = ic.loc[ic.index.str.startswith("feature_volume"), "hist_mean_ic"].mean()
    vexp_pre = ex.loc[ex.index.str.startswith("feature_volume"), "pre"].mean()
    vexp_ep = ex.loc[ex.index.str.startswith("feature_volume"), "episode"].mean()
    iw_med = iw.iw_corr.median()
    top_med = iw.top10pct_similar_corr.median()

    score = pd.DataFrame([
        ["Spearman-matrix distance z (E263)", "%.2f, %s pct of 19-date means" % (shift.loc["corr_dist_z", "episode_mean"], pct(shift.loc["corr_dist_z", "pct_of_rolling_means"])),
         "mildly", "R2 %.3f on backtest CORR; z>=1 dates had LOWER CORR for 24/26 slots but no |t|>=2 (E264)" % race.loc["corr_dist_z", "R2"]],
        ["kNN novelty z (new)", "%.2f, %s pct" % (shift.loc["knn_z", "episode_mean"], pct(shift.loc["knn_z", "pct_of_rolling_means"])),
         "no", "R2 %.3f, t %.1f" % (race.loc["knn_z", "R2"], race.loc["knn_z", "t_NW20"])],
        ["feature persistence z (new)", "%.2f, %s pct" % (shift.loc["persist_z", "episode_mean"], pct(shift.loc["persist_z", "pct_of_rolling_means"])),
         "no", "R2 %.3f, t %.1f" % (race.loc["persist_z", "R2"], race.loc["persist_z", "t_NW20"])],
        ["domain AUC of the episode window", "%.3f, %s pct of E263 windows; the two windows before: %s" % (ep_auc.auc, pct(ep_auc.pct_vs_e263_history), ", ".join("%.3f" % a for a in prev.auc)),
         "yes, less than Sep-Oct", "high-AUC windows carried lower CORR in E264, but the Sep-Oct windows (AUC 0.90, 0.89) carried the best live CORR on record"],
        ["importance-weighted backtest (new)", "domain AUC %.3f, ESS %d of %d dates" % (s["iw_domain_auc"], s["iw_ess"], s["iw_n"]),
         "-", "predicts CORR %.3f (median slot), top-10%% most episode-like dates %.3f; slope of CORR on similarity POSITIVE (t %.1f)" % (iw_med, top_med, race.loc["iw", "t_NW20"])],
    ], columns=["measure", "episode reading", "elevated?", "does it explain CORR?"])

    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>E265 does covariate shift explain the live drawdown</title>
<style>body{{font-family:sans-serif;max-width:1150px;margin:auto;padding:16px;font-size:12.5px}}
table{{border-collapse:collapse;margin-bottom:8px}}td,th{{padding:2px 7px;border-bottom:1px solid #ddd;text-align:right}}
td:first-child,th:first-child{{text-align:left}}
.verdict{{background:#f4f4f4;padding:8px 12px;border-left:4px solid #b22}} h2{{margin-top:22px}}</style></head><body>
<h1>E265: does covariate shift explain the poor provisional rounds?</h1>
<p>Episode: rounds 1391-1409, live dates {EP[0]}..{EP[1]} ({s['n_episode_dates']} rounds), 25-26 submitted slots. All of them
were real model fits in those rounds (round report source <code>model</code>, no fallbacks). BTC fell {-s['btc_ret_episode']:.0%}
from 2026-11-05 to 12-04. Five covariate-shift measures are set against a rival explanation: the payoff of the features
(P(y|x)) changed. Analysis only; nothing fitted for submission.</p>

<div class="verdict"><b>Verdict: covariate shift is not a good explanation. The drop is a change in what the features pay, led by volume, in a BTC crash.</b>
<ul>
<li><b>The drop is real, not just a young provisional score.</b> On the same scoring day, the episode rounds sit far below the rounds before them, for 25 of 25 slots at every day checked
(day 10: {age.loc[10,'episode_1391_1409']:.3f} vs {age.loc[10,'pre_1355_1389']:.3f}). Rounds 1391-1392 already have their full target in <code>train.parquet</code>:
they will resolve near CORR {s['true_corr_1391_1392']:.3f} (provisional today {s['api_corr_1391_1392']:.3f}), which is weak but positive.</li>
<li><b>The covariates moved only a little, and less than before.</b> Every shift measure reads at the 50th-85th percentile of its history in the episode.
The large shift was Sep-Oct 2026 (corr_dist_z &gt; 3, domain AUC 0.90 and 0.89, the 97th and 92nd percentiles), and those rounds had the best live CORR on record (0.25-0.35).</li>
<li><b>Dates with covariates like the episode were good dates.</b> Importance-weighting each slot's backtest to the episode's covariate distribution gives CORR {iw_med:.3f}
(median slot), above the unweighted {iw.bt_corr.median():.3f}. The 10% most episode-like dates average {top_med:.3f}. Covariate shift alone predicts no drop at all,
while the episode scored about 0.</li>
<li><b>Shift measures do not explain backtest CORR.</b> On {s['horse_race_n']} backtest dates, the four feature-only measures together explain R² {race.loc['all four shift measures','R2']:.3f} of book CORR.
The ex-post alignment of the day's feature ICs with their history explains {race.loc['ic_align','R2']:.2f} (t {race.loc['ic_align','t_NW20']:.1f}). Shift adds
{race.loc['ic_align + four shift measures','R2']-race.loc['ic_align','R2']:.3f} on top of it. IC alignment is close to mechanical, since it uses the target. That is the point:
the variation in CORR lives in the payoffs, not in the covariates.</li>
<li><b>What changed is the payoff.</b> On the TRUE target over the crash onset ({ONSET[0]}..{ONSET[1]}), the four volume features flipped from IC {vol_h:+.3f} to {vol_on:+.3f}.
Volatility became more negative and size weaker. The price proxy shows the same in the episode. The book is long volume (exposure {vexp_pre:+.2f} before, {vexp_ep:+.2f} in the episode).
In a first-order split of the change in sum(exposure x IC), the exposure channel (covariates moved, payoffs held) is {tot.loc['onset','exposure_channel']:+.3f} (onset) / {tot.loc['episode','exposure_channel']:+.3f} (episode),
slightly helpful. The payoff channel is {tot.loc['onset','payoff_channel']:+.3f} / {tot.loc['episode','payoff_channel']:+.3f}, and volume alone is
{dec[(dec.index=='volume')&(dec.window=='onset')].payoff_channel.iloc[0]:+.3f} / {dec[(dec.index=='volume')&(dec.window=='episode')].payoff_channel.iloc[0]:+.3f}.</li>
<li><b>The models behaved as usual.</b> Each slot's live feature-exposure vector in the episode has cosine about 0.91 with its pre-episode vector, and the covariate shift
the domain classifier sees (momentum_20d co-ranking) sits on features whose payoff stayed near zero.</li>
<li><b>A crash alone is not the explanation either.</b> In the backtest, dates with BTC down &gt;20% over the target window had book CORR {btc.iloc[0]['book_corr']:.3f} (n {int(btc.iloc[0]['n'])}),
close to the overall mean. And the current BTC bear leg began 2026-09-21: its first half carried the best live CORR on record. This crash was bad because of how it repriced liquidity, not because it was a crash.</li>
</ul>
<b>Implications.</b> Re-weighting the training rows toward the live covariates (Shimodaira-style), or gating on a shift monitor, would not have helped here:
the weighting points at historically GOOD dates. The exposure to watch is volume/liquidity. The live signal of trouble is the realized payoff of the features
on recently resolved dates. That is not covariate shift, and a monitor of the features alone cannot see it.</div>

<h2>1. The episode</h2>{img('e265_episode.png')}
<p>Left: slot-mean CORR by live date, from the API (resolved up to round 1389, provisional after). Squares: the same live predictions rescored on
<code>train.parquet</code>'s target, which reproduces the resolved API values exactly. Right: provisional CORR by scoring day of the round,
so young and old rounds are compared at the same age.</p>
<h3>Matched age</h3>{fmt(age)}
<h3>Per slot</h3><p><code>ep_*</code>: episode means (API, or the price proxy). <code>pre_true_corr</code>: live rounds 2026-08-24..10-30 on the true target.
<code>ep_pct_of_bt_rolling</code>: share of 19-date rolling means of the slot's backtest that are below its episode API CORR.</p>{fmt(per_slot.sort_values('ep_api_corr'))}

<h2>2. Covariate-shift measures</h2>{img('e265_shift_series.png')}
<p>Shaded grey: BTC bear legs (btc_regimes). Red band: the episode. Green band: the Sep-Oct shift. Black line: 19-date rolling mean.</p>
{fmt(score.set_index('measure'), '%s')}
<h3>Episode means against history</h3>{fmt(shift)}
<h3>Domain AUC, windows from Jun 2026</h3>{fmt(auc.set_index('start'))}

<h2>3. Importance-weighted backtest: what covariate shift alone predicts</h2>
<p>A LightGBM domain classifier separates the episode's rows from every backtest date's rows (5-fold by date). Its out-of-fold odds, averaged per date and clipped at the
99th percentile, re-weight each slot's backtest CORR. If the episode's poor CORR came from where its covariates sit, the weighted CORR would fall. It rises.</p>
{img('e265_iw.png')}{fmt(iw.sort_values('iw_corr'))}

<h2>4. The rival: the features' payoffs changed</h2>{img('e265_ic.png')}
<p>IC = per-date Spearman between a feature and the target. History and onset use the real target. The episode uses the price proxy (see caveats).
Exposure = per-date Spearman between the book's mean prediction rank and the feature. The split is first order and ignores the correlation between features,
so read it as direction and size order, not an exact accounting.</p>
{fmt(ic)}{fmt(ex.drop(columns='group'))}{fmt(dec)}
<h3>Horse race on backtest dates</h3>{img('e265_race.png')}{fmt(race)}
<p>Correlation of IC alignment with the shift measures across dates (Spearman): {', '.join('%s %.2f' % kv for kv in s['corr_icalign_vs_shift'].items())}.
The payoff changes do not come with covariate shift.</p>
<h3>Backtest CORR by BTC return over the target window</h3>{fmt(btc)}

<h2>Caveats</h2>
<ul>
<li><b>Proxy target.</b> close(D+2)&rarr;close(min(D+30, 12-04)) from spot prices, binned 5/20/50/20/5. Per-date Spearman with the real target averages
{s['proxy_vs_target_spearman_mean']:.2f} (0.84 in Nov 2026), and on resolved live rounds it reproduces the slots' CORR (Pearson {s['proxy_vs_true_corr_pearson_live']:.2f}).
In the episode it reads HIGH: on rounds 1391-1392 it gives {s['proxy_corr_1391_1392']:.3f} where the real target gives {s['true_corr_1391_1392']:.3f}.
Everything that matters for the verdict is therefore read on the real target (onset window, rounds 1391-1392, backtests) or on the API's own scores.
The proxy-based episode ICs agree in direction with the onset's real-target ICs.</li>
<li>The episode is one event, 19 overlapping rounds of a 20-day target: about one independent observation. The IC flip is measured, not forecast.</li>
<li>IC alignment uses the target, so its R² is an ex-post explanation and not a usable signal.</li>
<li>Exposure and decomposition use the live prediction files in <code>results/live/&lt;round&gt;/</code>. Rounds 1368-1380 uploaded the CURUPIRA_02 sibling
for most slots, so the API scores for those rounds describe that model. The files score the slots' own fits.</li>
</ul>
<p>Runner <code>experiments/e265_shift_explains_live.py</code>; report <code>experiments/e265_report.py</code>.</p>
</body></html>"""
    path = os.path.join(OUT, "E265_shift_explains_live.html")
    open(path, "w").write(html)
    print(path)


if __name__ == "__main__":
    main()
