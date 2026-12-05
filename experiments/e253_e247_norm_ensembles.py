"""E253: every 1-9 member rank blend of E247's per-standardization 4-TSFM averages and the v2.0 feature ridge.

Elements (9): for each of E247's 8 H standardizations, the per-date equal-weight mean of the 4 TSFMs'
(Chronos-2, t0, Timestral, TabPFN-TS) prediction ranks; plus the v2.0 feature ridge. Ensembles = every
non-empty subset (511), equal weight per element on per-date ranks -- a PREDICTION-level blend.
Scored with E247's scorer (E150 matrix_scores) on E247's common sample; the singleton feature ridge and a
single-TSFM control must reproduce E247's daily payouts. Writes ensembles/ and an HTML section that
E247's score() inlines into E247_v20_tsfm_norms.pdf.

    python3 experiments/e253_e247_norm_ensembles.py
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]

import itertools  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e247_v20_tsfm_norms as M  # noqa: E402
from e150_finish_scoring import matrix_scores  # noqa: E402
from src.analysis.btc_regimes import BEAR_DROP, bear_periods, bear_summary, describe, shade_bears  # noqa: E402
from src.analysis.cross_target import newey_west  # noqa: E402

ROOT = M.ROOT
OUT = ROOT/'ensembles'
TARGET = M.TARGET
FR = 'feature ridge'


def load():
    base = pd.read_parquet(ROOT/'momentum_baseline.parquet')
    grid = json.loads((ROOT/'grid.json').read_text())
    assert all((ROOT/'fits'/c['id']/'COMPLETE.json').exists() for c in grid), 'E247 fits incomplete'
    preds = {c['id']: pd.read_parquet(ROOT/'fits'/c['id']/'predictions.parquet').set_index('row').prediction for c in grid}
    common = set(base.loc[np.isfinite(base.prediction), 'row'])
    for f in preds.values():
        common &= set(f.index[np.isfinite(f.to_numpy())])
    g = base[base.row.isin(common) & np.isfinite(base[TARGET]) & np.isfinite(base.meta_model)]
    g = g[['row', 'date', 'ucid', TARGET, 'meta_model', 'prediction']].sort_values(['date', 'ucid']).reset_index(drop=True)
    g = g[g.groupby('date').row.transform('size') >= 10].reset_index(drop=True)
    rk = lambda col: g.assign(_v=col).groupby('date')._v.rank(method='average', pct=True).to_numpy()
    ranks = {c['id']: rk(preds[c['id']].reindex(g.row).to_numpy()) for c in grid}
    elements = {n: np.mean([ranks[c['id']] for c in grid if c['standardization'] == n], axis=0) for n in M.NORMS}
    elements[FR] = rk(g.prediction.to_numpy())
    check = next(c['id'] for c in grid if c['model'] == 't0' and c['standardization'] == 'rolling')
    return g, elements, ranks[check], check


def score_all(g, X, W):
    """Per-date CORR / MMC of every column of X @ W (rows of X = asset-dates of g)."""
    corr, mmc, dates = [], [], []
    y_all, m_all = g[TARGET].to_numpy(), g.meta_model.to_numpy()
    for d, idx in g.groupby('date', sort=True).indices.items():
        c, m = matrix_scores(X[idx] @ W, y_all[idx], m_all[idx])
        corr.append(np.nan_to_num(c)); mmc.append(m); dates.append(d)
    return pd.DataFrame(corr, index=dates), pd.DataFrame(mmc, index=dates)


def stats(pay, corr, mmc):
    cum = np.r_[0., pay.cumsum()]; dd = float((np.maximum.accumulate(cum)-cum).max())
    b = bear_summary(pd.DataFrame(dict(payout=pay.to_numpy()), index=pd.DatetimeIndex(pay.index)), BEARS)
    return {'corr': corr.mean(), 'mmc': mmc.mean(), 'payout': pay.mean(), 'sharpe.p': pay.mean()/pay.std(ddof=0),
            'bear p.sharpe': b['bear_payout_sharpe'], 'maxdd.p': dd, 'bear dd(pay)': b['bear_payout_maxdd'],
            'calmar': pay.mean()/dd if dd > 0 else np.nan, 'burn(d)': int((pay < 0).sum()), 'bear_n': b['bear_n']}


def main():
    global BEARS
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    BEARS = bear_periods()
    g, elements, check_rank, check_id = load()
    names = list(elements)
    X = np.column_stack([elements[n] for n in names])
    combos = [c for k in range(1, len(names)+1) for c in itertools.combinations(range(len(names)), k)]
    W = np.zeros((len(names), len(combos)))
    for j, c in enumerate(combos):
        W[list(c), j] = 1/len(c)
    # last column = single-TSFM control (t0 rolling)
    Wc = np.zeros((len(names)+1, len(combos)+1)); Wc[:len(names), :len(combos)] = W; Wc[-1, -1] = 1
    corr, mmc = score_all(g, np.column_stack([X, check_rank]), Wc)
    pay = .1*corr+mmc

    # reproduction gates against E247's stored daily payouts
    ref = pd.read_csv(ROOT/f'{getattr(M, "STUDY", "E247")}_daily_payout.csv', index_col='date', parse_dates=['date'])
    pay.index = pd.DatetimeIndex(pay.index); corr.index = mmc.index = pay.index
    assert pay.index.equals(ref.index), (len(pay.index), len(ref.index))
    j_fr = combos.index((names.index(FR),))
    gate = dict(feature_ridge=float(np.abs(pay[j_fr]-ref['v2.0 feature ridge']).max()),
                t0_rolling=float(np.abs(pay[len(combos)]-ref[check_id]).max()))
    assert max(gate.values()) < 1e-9, gate
    pay, corr, mmc = pay.iloc[:, :len(combos)], corr.iloc[:, :len(combos)], mmc.iloc[:, :len(combos)]

    label = [' + '.join(names[i] for i in c) for c in combos]
    single = {names[c[0]]: j for j, c in enumerate(combos) if len(c) == 1}
    half = len(pay)//2; h1, h2 = pay.index[:half], pay.index[half:]
    rows = []
    for j, c in enumerate(combos):
        r = dict(ensemble=label[j], k=len(c), **stats(pay[j], corr[j], mmc[j]))
        r['dpay_fr'], r['t_fr'] = (np.nan, np.nan) if c == (names.index(FR),) else newey_west((pay[j]-pay[j_fr]).to_numpy(), lag=20)
        best = max(c, key=lambda i: pay[single[names[i]]].mean())
        r['best member'] = names[best]
        r['dpay_best'], r['t_best'] = (np.nan, np.nan) if len(c) == 1 else newey_west((pay[j]-pay[single[names[best]]]).to_numpy(), lag=20)
        r['pay_h1'], r['pay_h2'] = pay.loc[h1, j].mean(), pay.loc[h2, j].mean()
        r['n'] = len(pay); r['col'] = j
        rows.append(r)
    t = pd.DataFrame(rows).sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    t.drop(columns='col').to_csv(OUT/'E253_ensembles.csv', index=False)
    pay.set_axis(label, axis=1).to_csv(OUT/'E253_daily_payout.csv', index_label='date')

    # split half: choose on H1, read H2
    sel = []
    for scope, sub in [('all 511', t), ('size >= 2', t[t.k >= 2])]:
        pick = sub.sort_values('pay_h1', ascending=False).iloc[0]
        rank_h2 = int((t.pay_h2 > pick.pay_h2).sum()) + 1
        d, tt = newey_west((pay.loc[h2, pick.col]-pay.loc[h2, j_fr]).to_numpy(), lag=20)
        sel.append(dict(scope=scope, pick=pick.ensemble, pay_h1=pick.pay_h1, pay_h2=pick.pay_h2, h2_rank=f'{rank_h2} / {len(t)}',
                        fr_h2=pay.loc[h2, j_fr].mean(), dpay_h2_vs_fr=d, t=tt))
    sel = pd.DataFrame(sel)
    rho = float(t[['pay_h1', 'pay_h2']].rank().corr().iloc[0, 1])
    by_k = t.groupby('k').head(1).sort_values('k')

    # E256 (forward window): the blends as ranked on E247's window, read forward -- E253's pick fixed in advance
    prior_html = ''
    if getattr(M, 'VARIANT', ''):
        prev = pd.read_csv(M.E247_ROOT/'ensembles'/'E253_ensembles.csv')[['ensemble', 'payout']].rename(columns={'payout': 'payout E247'})
        both = t.merge(prev, on='ensemble', how='left', validate='1:1')
        both['rank fwd'] = both.payout.rank(ascending=False, method='min').astype(int)
        both['rank E247'] = both['payout E247'].rank(ascending=False, method='min').astype(int)
        rho_prior = float(both[['payout', 'payout E247']].corr(method='spearman').iloc[0, 1])
        fixed = []
        for _, r in both.sort_values('rank E247').head(5).iterrows():
            d, tt = newey_west((pay[r['col']]-pay[j_fr]).to_numpy(), lag=20)
            fixed.append({'ensemble': r.ensemble, 'rank E247': int(r['rank E247']), 'payout E247': r['payout E247'], 'payout fwd': r.payout,
                          'rank fwd': f"{int(r['rank fwd'])} / {len(both)}", 'dpay vs FR fwd': d, 't': tt})
        full = M.VARIANT == 'full'
        both.drop(columns='col').to_csv(OUT/('E253_full_vs_E247.csv' if full else 'E253_forward_vs_E247.csv'), index=False)
        prior_html = ((('<h2>Blends chosen on E247\'s window, read on the full window</h2>'
                       f'<p>The five best blends on E247\'s 2025-01-01..2026-02-19 window (E253\'s pick first), read on the full 2025-01-01..2026-11-03 '
                       f'window, which contains that window (the "fwd" columns here mean full window). Spearman correlation of payout across all 511 '
                       f'blends, E247 window vs full window: {rho_prior:+.2f}.</p>') if full else
                      ('<h2>Blends chosen on E247\'s window, read on the forward window</h2>'
                      f'<p>The five best blends on E247\'s 2025-01-01..2026-02-19 window (E253\'s pick first), fixed before these dates were '
                      f'scored. Spearman correlation of payout across all 511 blends, E247 window vs forward window: {rho_prior:+.2f}.</p>'))
                      + pd.DataFrame(fixed).to_html(index=False, float_format=lambda v: f'{v:.5f}'))

    # plots
    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
    jit = np.random.default_rng(0).uniform(-.18, .18, len(t))
    ax.scatter(t.k+jit, t.payout, s=10, alpha=.45, c=t.ensemble.str.contains(FR).map({True: 'tab:red', False: 'tab:blue'}))
    ax.plot(by_k.k, by_k.payout, 'k-o', lw=1.2, ms=4, label='best per size')
    ax.axhline(t.loc[t.ensemble.eq(FR), 'payout'].iloc[0], color='black', ls='--', lw=1, label='feature ridge alone')
    ax.scatter([], [], c='tab:red', s=10, label='contains feature ridge'); ax.scatter([], [], c='tab:blue', s=10, label='TSFM elements only')
    ax.set(xlabel='Number of elements in the blend', ylabel='Mean daily payout', title='E253: all 511 rank blends, payout by blend size')
    ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(OUT/'E253_payout_by_size.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
    for c, r in zip(plt.get_cmap('viridis')(np.linspace(0, .9, len(by_k))), by_k.itertuples()):
        ax.plot(pay.index, pay[r.col].cumsum(), color=c, lw=1.6, label=f'k={r.k}: {r.ensemble}  {r.payout:.4f}')
    ax.plot(pay.index, pay[j_fr].cumsum(), color='black', ls='--', lw=2, label=f'feature ridge alone {pay[j_fr].mean():.4f}')
    shade_bears(ax, BEARS, pay.index[0], pay.index[-1])
    ax.set(title='E253: cumulative payout of the best blend of each size (shaded = BTC-USD bear markets)', xlabel='Date',
           ylabel='Cumulative payout score (0.1 CORR + proxy MMC)')
    ax.grid(alpha=.2); ax.legend(fontsize=7.5, loc='upper left')
    fig.savefig(OUT/'E253_cumulative_best_by_size.png', dpi=150); plt.close(fig)

    # HTML section inlined by E247's report
    fmt5 = lambda x: f'{x:.5f}' if isinstance(x, float) and np.isfinite(x) else ('' if isinstance(x, float) else str(x))
    cols = ['ensemble', 'k', 'corr', 'mmc', 'payout', 'sharpe.p', 'bear p.sharpe', 'maxdd.p', 'bear dd(pay)', 'calmar', 'burn(d)',
            'dpay_fr', 't_fr', 'best member', 'dpay_best', 't_best', 'n']
    tab = lambda df, c: df[c].to_html(index=False, formatters={k: fmt5 for k in c}, na_rep='')
    n_beat = int(((t.k >= 2) & (t.dpay_best > 0)).sum()); n_t2 = int(((t.k >= 2) & (t.t_best >= 2)).sum())
    n_fr2 = int((t.t_fr >= 2).sum())
    html = ('<h1 style="page-break-before:always">E253 — ensembles of the per-standardization 4-TSFM averages and the feature ridge</h1>'
            '<p>Nine elements: for each of the 8 standardizations, the per-date equal-weight mean of the four TSFMs\' prediction ranks; '
            'plus the v2.0 feature ridge. Every non-empty subset (2<sup>9</sup>−1 = 511, sizes 1–9) is an equal-weight average of the '
            'elements\' per-date ranks — a prediction-level blend, so its payout is not the average of its members\' payouts. '
            f'Same scorer and sample as E247 ({len(g):,} asset-dates, {len(pay)} dates); the singleton feature ridge and a single-TSFM '
            f'control (t0 rolling) reproduce E247\'s daily payouts to {max(gate.values()):.1e}. dpay_fr / t_fr: paired NW20 vs the feature '
            'ridge; dpay_best / t_best: vs the blend\'s best member (best by full-window payout). '
            f'bear columns: the {int(t.bear_n.iloc[0])} dates in BTC-USD bear markets (≥ {BEAR_DROP:.0%} fall): '
            f'{describe(BEARS, pay.index[0], pay.index[-1])}.</p>'
            f'<p><b>Counts.</b> {n_beat} of 502 multi-element blends pay more than their best member, {n_t2} of them at t ≥ 2; '
            f'{n_fr2} of 510 rows beat the feature ridge at t ≥ 2.</p>'
            + prior_html
            + '<h2>Top 25 blends by payout</h2>' + tab(t.head(25), cols)
            + '<h2>Best blend of each size</h2>' + tab(by_k, cols)
            + '<h2>Singletons</h2>' + tab(t[t.k.eq(1)], cols)
            + '<img src="ensembles/E253_payout_by_size.png" style="width:75%"><img src="ensembles/E253_cumulative_best_by_size.png">'
            + '<h2>Split-half check</h2>'
            f'<p>Blends ranked on the first {half} dates ({h1[0]:%Y-%m-%d}..{h1[-1]:%Y-%m-%d}); the pick is read on the last '
            f'{len(h2)} ({h2[0]:%Y-%m-%d}..{h2[-1]:%Y-%m-%d}). Spearman correlation of first- and second-half payout across all 511: {rho:.2f}.</p>'
            + sel.to_html(index=False, formatters={k: fmt5 for k in sel.columns}, na_rep='')
            + '<p>Choosing the best of 511 blends on a test window E247 already inspected is in-sample; the split half is the only '
              'out-of-selection read, and it is one split of 297 overlapping 20-day-label dates.</p>')
    (OUT/'E253_section.html').write_text(html)
    M.E.save(OUT/'COMPLETE.json', dict(experiment='E253', blends=len(t), dates=len(pay), rows=len(g), gate=gate, spearman_h1_h2=rho))
    pd.set_option('display.width', 250)
    print(t[cols[:13]].head(25).to_string(index=False))
    print(by_k[cols[:13]].to_string(index=False))
    print(sel.to_string(index=False)); print('rho', rho, 'gate', gate, 'beat best', n_beat, n_t2, 'beat fr t>=2', n_fr2)


if __name__ == '__main__':
    main()
