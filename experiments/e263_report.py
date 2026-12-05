"""E263 report: read e263_covariate_shift.py's outputs and write E263_covariate_shift.html (then html_pdf)."""
import base64
import json
import os

import pandas as pd

OUT = "results/reports/crypto/e263_covariate_shift"


def img(name):
    b = base64.b64encode(open(os.path.join(OUT, name), "rb").read()).decode()
    return '<figure><img style="width:100%%" src="data:image/png;base64,%s"></figure>' % b


def main():
    s = json.load(open(os.path.join(OUT, "summary.json")))
    use = pd.read_csv(os.path.join(OUT, "e263_usefulness.csv"))
    imp = pd.read_csv(os.path.join(OUT, "e263_domain_importance.csv"), index_col=0).head(8)
    cov = pd.read_csv(os.path.join(OUT, "e263_parity_coverage.csv"))
    hist = s["hist_auc"]
    live = s["live"]
    lat = s["latest"]
    an = pd.DataFrame(s["analogue_payout"]).T
    use = use.sort_values(["signal", "slot"])
    nsig = int((use.t_fwd20.abs() >= 2).sum()) + int((use.t_same.abs() >= 2).sum())
    ntest = int(use.t_fwd20.notna().sum() + use.t_same.notna().sum())
    fmt = lambda d: d.to_html(float_format=lambda x: "%.3f" % x, border=0, na_rep="-")
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>E263 covariate shift</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:auto;padding:16px;font-size:13px}}
table{{border-collapse:collapse}}td,th{{padding:2px 8px;border-bottom:1px solid #ddd;text-align:right}}
.verdict{{background:#f4f4f4;padding:8px 12px;border-left:4px solid #555}}</style></head><body>
<h1>E263: covariate shift measured from the live covariates</h1>
<p>Train: <code>data/crypto/v2.0/train.parquet</code> (to 2026-11-04). Live: <code>data/crypto/live/live_history.parquet</code>
(2026-09-03..2026-12-04, {len(cov)} dates of 300 coins). Post-train live window: {live['live_dates'][0]}..{live['live_dates'][1]}
({live['n_live_dates']} dates). Analysis only. Nothing here was fitted for submission.</p>
<div class="verdict"><b>Reading.</b>
<ul>
<li>Every feature is rank-binned per date, so each one's marginal is identical on every date (5/20/50/20/5).
PSI, KS and mean-shift tests on single features are degenerate here and measure nothing. Shift can only appear in the feed, the universe or the joint law.</li>
<li><b>Feed parity:</b> on the {s['parity_n_cells']:,} (symbol, date) cells the live feed and train.parquet share, all 22 features agree on 100% of cells.
The train file is the live feed archived as it was, with no revisions, so there is no train/serve skew to correct.</li>
<li><b>Universe:</b> 300 coins every live date. About 4 entrants a day, as in training, and NaN and all-0.5 rates at historical levels.</li>
<li><b>Joint law:</b> on {lat['date']} the Spearman-matrix distance is at the {lat['corr_dist_hist_pct']:.0%} historical percentile (z {lat['corr_dist_z']:.2f}).
The large break was Sep–Oct 2026 (z &gt; 3, the largest since 2021), and it is inside the training data. The live window has settled since.</li>
<li><b>Adversarial validation:</b> live AUC {live['live_auc']:.3f} against a historical median of {hist['50%']:.3f}
(75th percentile {hist['75%']:.3f}, max {hist['max']:.3f}, {int(hist['count'])} windows). That puts it at the {live['hist_auc_pct_rank']:.0%} percentile.
The window just before it scored {live['prev_window_auc']:.3f}. Raw AUC means nothing here: any month is ~0.8 separable from the 250 dates before it.
Read it only against its own history.</li>
<li><b>Does shift predict payout?</b> No reliable link. {nsig} of {ntest} tests reach |t| &ge; 2 (NW lag 20), about what chance gives with correlated tests.
The signs disagree across slots, and the window-AUC rank correlations swing from -0.23 to +0.17 on 24–26 windows. The shift series are monitors, not a stake or risk signal.</li>
</ul></div>
<h2>Panels</h2>{img('e263_shift_panels.png')}
<p>Shaded: BTC-USD bear periods (&ge; 20% falls, <code>btc_regimes</code>). Dashed line: last train date.</p>
<h2>What separates the live window (domain-classifier gain share)</h2>{fmt(imp)}
<p>In the live window the classifier keys on short momentum (momentum_20d) and bollinger_20d. In the window before, it keyed on momentum_60d and close_ewa_20d.
The shift is in how the momentum horizons co-rank, not in size or volume.</p>
<h2>Shift vs realized payout</h2>
<p><code>t_same</code>: payout on the same date. <code>t_fwd20</code>: mean payout over the next 20 dates. Newey-West, lag 20.</p>{fmt(use.set_index(['signal','slot']))}
{img('e263_shift_vs_payout.png')}
<h2>Nearest historical regimes to {lat['date']}</h2>
<p>These are the 20 dates whose feature correlation matrix is closest to the latest live date, all in Feb 2026, so this is ONE episode and not 20 observations.
Slot payout on those dates against the slot's full-series mean:</p>{fmt(an)}
<h2>Ways to use the live covariates for shift</h2>
<ol>
<li><b>Parity check, each round:</b> once train.parquet is refreshed, compare its new dates cell by cell with the archived live rows.
Any disagreement is a feed revision. Cheap and exact, so it belongs in the round report.</li>
<li><b>Joint-law monitor:</b> score each live date's Spearman-matrix distance to its trailing 250 dates and z-score it against that distance's own history. It needs no target, works from day one, and flags regime breaks like Sep 2026.</li>
<li><b>Adversarial validation:</b> a domain classifier between the trailing train window and the accumulated live window, read against the historical window-vs-window AUC. Its feature importances say which co-ranking moved.</li>
<li><b>Universe drift:</b> entrants, tenure and neutral-row share. They are cheap to track but have been flat live.</li>
<li><b>Regime analogues:</b> nearest historical dates in correlation space. Useful as a description, but analogues cluster in a single episode, so they carry about one observation of evidence.</li>
</ol>
<p>Not done here: importance-weighting training rows by the domain classifier's odds (Shimodaira-style covariate-shift correction). Given the null payout link, it is unlikely to pay. It would be a separate numbered study with a paired backtest.</p>
</body></html>"""
    path = os.path.join(OUT, "E263_covariate_shift.html")
    open(path, "w").write(html)
    print(path)


if __name__ == "__main__":
    main()
