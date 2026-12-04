"""E255 scoring: seed-averaged RFF / ROCKET rows (heads C, A, FE) against E247 / E254 rows and references,
on one common sample, with E247's scorer. Writes random_features/E255_section.html for E247's PDF."""
import json

import numpy as np
import pandas as pd

import e247_v20_tsfm_norms as M
import e249_rff_momentum3 as R

N = M.N
ROOT = M.ROOT/'random_features'
PANEL = M.ROOT/'panel_fe'
TARGET = M.TARGET
HEAD_NAME = {'C': 'per-asset C', 'A': 'per-asset A', 'FE': 'panel + FE'}


def score():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.analysis.btc_regimes import BEAR_DROP, bear_periods, bear_summary, describe, shade_bears
    from src.analysis.cross_target import newey_west
    bears = bear_periods(); M.BEARS_CACHE = bears
    jobs = [(c, h, s) for c in R.CONFIGS for h in R.HEADS for s in R.SEEDS]
    missing = [f'{c}_{h}_s{s}' for c, h, s in jobs if not (ROOT/'fits'/f'{c}_{h}_s{s}'/'COMPLETE.json').exists()]
    assert not missing, missing

    base = pd.read_parquet(M.ROOT/'momentum_baseline.parquet')            # E247 per-asset feature ridge, all test rows
    rows = {}                                                              # key -> (meta, predictions frame)
    for c in R.CONFIGS:
        for h in R.HEADS:
            fs = [pd.read_parquet(ROOT/'fits'/f'{c}_{h}_s{s}'/'predictions.parquet') for s in R.SEEDS]
            f = fs[0].copy(); f['prediction'] = np.mean([x.prediction.to_numpy() for x in fs], axis=0)
            rows[f'{c} {h}'] = (dict(family=c.split('_')[0].upper(), config=c, head=h), f)
    rows['feature ridge A'] = (dict(family='reference', config='v2.0 feature ridge', head='A'), base)
    rows['feature ridge FE'] = (dict(family='reference', config='v2.0 feature ridge', head='FE'),
                                pd.read_parquet(PANEL/'fits'/'e254_feature_ridge_FE'/'predictions.parquet'))
    p = pd.read_parquet(M.ROOT/'panel.parquet', columns=['row', 'ucid', 'final_fit', TARGET])
    common_fit = np.load(M.SCR/'common_rows.npy')
    mean = p[common_fit & p.final_fit.to_numpy() & np.isfinite(p[TARGET])].groupby('ucid')[TARGET].mean()
    am = base.copy(); am['prediction'] = am.ucid.map(mean).to_numpy(float)
    rows['asset mean'] = (dict(family='reference', config='per-asset historical mean', head='-'), am)
    grid = json.loads((M.ROOT/'grid.json').read_text())
    for m, n in M.RECOMMENDED.items():
        cid = next(c['id'] for c in grid if c['model'] == m and c['standardization'] == n)
        rows[f'{m} {n} C'] = (dict(family='TSFM', config=f'{m} {n}', head='C'), pd.read_parquet(M.ROOT/'fits'/cid/'predictions.parquet'))
        rows[f'{m} {n} FE'] = (dict(family='TSFM', config=f'{m} {n}', head='FE'),
                               pd.read_parquet(PANEL/'fits'/f'e254_{m}_{n}_FE'/'predictions.parquet'))

    common = set.intersection(*[set(f.loc[np.isfinite(f.prediction), 'row']) for _, f in rows.values()])
    streams = {k: M.daily_scores(f, base, common) for k, (_, f) in rows.items()}
    dates = sorted(set.intersection(*[set(s.index) for s in streams.values()]))
    pay = {k: (.1*s['corr']+s.mmc).loc[dates] for k, s in streams.items()}
    refs = {'per-asset FR': 'feature ridge A', 'panel FR': 'feature ridge FE', 'asset mean': 'asset mean'}
    out = []
    for k, (meta, _) in rows.items():
        r = dict(row=k, **meta, head_name=HEAD_NAME.get(meta['head'], meta['head']), **M.summarize(streams[k].loc[dates]),
                 **M.bear_stats(pay[k], bear_summary), n=len(dates))
        for lab, ref in refs.items():
            if k != ref:
                r[f'dpay vs {lab}'], r[f't vs {lab}'] = newey_west((pay[k]-pay[ref]).to_numpy(), lag=20)
        out.append(r)
    t = pd.DataFrame(out).sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    t.to_csv(ROOT/'E255_summary.csv', index=False)
    daily = pd.DataFrame(pay); daily.index = pd.DatetimeIndex(daily.index); daily.to_csv(ROOT/'E255_daily_payout.csv', index_label='date')
    n_rows = int(base[base.row.isin(common) & base.date.isin(dates)].shape[0])

    # FE vs asset mean: daily-payout correlation (E249 found 0.9999 on momentum3)
    fe_rho = {k: float(np.corrcoef(daily[k], daily['asset mean'])[0, 1]) for k in daily if k.endswith(' FE')}
    t['rho vs asset mean'] = t.row.map(fe_rho)

    # figures
    rf = t[t.family.isin(['RFF', 'ROCKET'])]
    fig, ax = plt.subplots(figsize=(17, 6.5), layout='constrained')
    xx = np.arange(len(R.CONFIGS))
    for i, (h, c) in enumerate(zip(R.HEADS, ['tab:gray', 'tab:blue', 'tab:red'])):
        v = rf[rf['head'].eq(h)].set_index('config').payout.reindex(R.CONFIGS)
        ax.bar(xx+(i-1)*.27, v, .27, color=c, label=HEAD_NAME[h])
    for lab, ref, ls in [('per-asset feature ridge', 'feature ridge A', '--'), ('panel FE feature ridge', 'feature ridge FE', ':'),
                         ('per-asset historical mean', 'asset mean', '-.')]:
        ax.axhline(daily[ref].mean(), color='black', ls=ls, lw=1.2, label=f'{lab} {daily[ref].mean():.4f}')
    ax.axhline(0, color='k', lw=.6)
    ax.set_xticks(xx, R.CONFIGS, rotation=40, ha='right'); ax.set_ylabel('Mean daily payout'); ax.grid(alpha=.2, axis='y')
    ax.set_title('E255: RFF / ROCKET on v2.0 features (5-seed average), by head'); ax.legend(fontsize=8, ncol=2)
    fig.savefig(ROOT/'E255_heads.png', dpi=150); plt.close(fig)

    best = [t[(t.family == f) & (t['head'] == h)].iloc[0] for f in ['RFF', 'ROCKET'] for h in R.HEADS]
    best += [t[(t.family == 'TSFM') & (t['head'] == h)].iloc[0] for h in ['C', 'FE']]
    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
    for c, r in zip(plt.get_cmap('tab10')(np.arange(len(best))), best):
        ax.plot(daily.index, daily[r.row].cumsum(), color=c, lw=1.6, label=f'best {r.family} {r.head_name}: {r.config}  {r.payout:.4f}')
    for lab, ref, ls in [('per-asset feature ridge', 'feature ridge A', '--'), ('panel FE feature ridge', 'feature ridge FE', ':'),
                         ('per-asset historical mean', 'asset mean', '-.')]:
        ax.plot(daily.index, daily[ref].cumsum(), color='black', ls=ls, lw=1.8, label=f'{lab} {daily[ref].mean():.4f}')
    shade_bears(ax, bears, daily.index[0], daily.index[-1])
    ax.set(title='E255: best row of each generator x head, with the references (shaded = BTC-USD bear markets)', xlabel='Date',
           ylabel='Cumulative payout score (0.1 CORR + proxy MMC)')
    ax.grid(alpha=.2); ax.legend(fontsize=8, loc='upper left')
    fig.savefig(ROOT/'E255_cumulative_best.png', dpi=150); plt.close(fig)

    f5 = lambda x: f'{x:.5f}' if isinstance(x, float) and np.isfinite(x) else ('' if isinstance(x, float) else str(x))
    cols = ['family', 'config', 'head_name', 'corr', 'mmc', 'payout', 'sharpe.p', 'bear p.sharpe', 'maxdd.p', 'bear dd(pay)', 'calmar',
            'burn(d)', 'dpay vs per-asset FR', 't vs per-asset FR', 'dpay vs panel FR', 't vs panel FR', 'dpay vs asset mean',
            't vs asset mean', 'rho vs asset mean', 'n']
    tab = lambda df: df[cols].to_html(index=False, formatters={k: f5 for k in cols}, na_rep='')
    by_head = (t[t.family.isin(['RFF', 'ROCKET'])].groupby(['family', 'head_name']).payout
               .agg(['max', 'median', 'min']).reset_index())
    html = ('<h1 style="page-break-before:always">E255 — RFF and ROCKET as feature generators on the v2.0 features</h1>'
            '<p>E249\'s random-feature generators, rerun on this report\'s v2.0 panel and training rows (E249 itself ran only on momentum3). '
            'Nothing is trained in the representation; W is drawn once per seed. <b>RFF</b>: sqrt(2/D)·cos(Wx+b) on the 22 v2.0 features '
            'minus 0.5; rbf (Gaussian W) or laplace (Cauchy W), lengthscale = 1× or 2× the median pairwise distance of 3,000 training rows; '
            'D = 256 / 1024 / 4096. <b>ROCKET</b>: D/2 random causal dilated convolution kernels over each asset\'s own rows on 23 channels '
            '(22 features and the target resolved by each date, 35-day wall), PPV and max over the trailing 256 rows, pooled-standardised — '
            'the same information the TSFMs see. 15 configurations × 5 seeds, each through three ridge heads: <b>per-asset C</b> (E247\'s '
            'design-C per-asset dual ridge), <b>per-asset A</b> (per-asset dual ridge on the asset\'s own representation) and <b>panel + FE</b> '
            '(E254\'s pooled ridge with asset fixed effects). Predictions are averaged over the 5 seeds. References: the per-asset and '
            'panel-FE feature ridges, the per-asset historical mean of training labels, and the four recommended-norm TSFM rows under '
            'both heads. '
            f'Every row is on the same {n_rows:,} asset-dates / {len(dates)} dates. dpay / t: paired NW20. rho vs asset mean: correlation of '
            f'daily payouts with the per-asset mean (FE rows). Bear columns: {int(t.bear_n.iloc[0])} dates in BTC-USD bear markets '
            f'(≥ {BEAR_DROP:.0%} fall): {describe(bears, daily.index[0], daily.index[-1])}.</p>'
            '<h2>Payout range by generator and head</h2>'
            + by_head.to_html(index=False, formatters={k: f5 for k in by_head.columns})
            + '<img src="random_features/E255_heads.png"><img src="random_features/E255_cumulative_best.png">'
            + '<h2>All rows, by payout</h2>' + tab(t)
            + '<p>The generator configuration (kernel, bandwidth, width) is not chosen on validation; "best" rows are picked on the test '
              'window across 12 RFF / 3 ROCKET configurations.</p>')
    (ROOT/'E255_section.html').write_text(html)
    M.E.save(ROOT/'COMPLETE.json', dict(experiment='E255', rows=len(t), dates=len(dates), common_rows=n_rows))
    pd.set_option('display.width', 260)
    print(t[['row', 'corr', 'mmc', 'payout', 'sharpe.p', 'maxdd.p', 'dpay vs per-asset FR', 't vs per-asset FR', 'dpay vs panel FR',
             't vs panel FR', 'dpay vs asset mean', 't vs asset mean', 'rho vs asset mean']].round(4).to_string(index=False))
    print(by_head.round(4).to_string(index=False))
