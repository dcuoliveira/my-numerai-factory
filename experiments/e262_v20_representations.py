"""E262: the v2.0 representations report, refactored -- every model tried, grouped views, ensembles up to 10 members.

    E247_VARIANT=full python3 experiments/e262_v20_representations.py [--workers 8] [--beam 100]

Universe (112 rows), all on E261's full out-of-sample window 2025-01-01..2026-11-03 and one common sample:
  * 32 TSFM x H-standardization rows, per-asset design-C ridge (E247/E256 fits)
  * the same 32 on E254's pooled panel ridge with asset fixed effects
  * 45 RFF / ROCKET rows (E255: 15 generator configs x heads C / A / FE, predictions averaged over 5 seeds)
  * references: per-asset feature ridge, panel-FE feature ridge, per-asset historical mean of training labels
Nothing is refitted: predictions come from E261's joined files.

Ensembles are equal-weight averages of per-date prediction ranks (as E253). C(112, 10) is ~4e13, so the search is a
beam search: keep the best `beam` blends of each size, extend each by every row, score, keep the best again, up to
size 10. It runs twice: on the full window (an in-sample upper bound -- the blends are chosen on the dates they are
scored on) and on E247's window only, whose picks are then read on E256's forward window 2026-02-20..2026-11-03.
Scorer: E150 matrix_scores (E247's), payout = 0.1 CORR + proxy MMC per date; singletons are checked against
E247's daily_scores.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]
assert os.environ.get('E247_VARIANT') == 'full', 'run with E247_VARIANT=full (E261 full-window predictions)'

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e247_v20_tsfm_norms as M  # noqa: E402
import e249_rff_momentum3 as R  # noqa: E402
from e150_finish_scoring import matrix_scores  # noqa: E402
from src.analysis.btc_regimes import BEAR_DROP, bear_periods, bear_summary, describe, shade_bears  # noqa: E402
from src.analysis.cross_target import newey_west  # noqa: E402

SRC = M.ROOT                                                    # E261 joined predictions
OUT = REPO/'results/reports/crypto/e262_v20_representations'
TARGET = M.TARGET
FORWARD_FROM = M.FORWARD_FROM
TSFM_NAME = {'timestral': 'Timestral', 't0': 't0', 'chronos2': 'Chronos-2', 'tabpfnts': 'TabPFN-TS'}
HEAD = {'C': 'per-asset C', 'A': 'per-asset A', 'FE': 'panel + FE'}
GROUP_ORDER = ['Timestral', 't0', 'Chronos-2', 'TabPFN-TS', 'RFF', 'ROCKET', 'feature ridge', 'asset mean']
COLORS = {'Timestral': '#1f77b4', 't0': '#ff7f0e', 'Chronos-2': '#2ca02c', 'TabPFN-TS': '#d62728', 'RFF': '#9467bd',
          'ROCKET': '#8c564b', 'feature ridge': '#7f7f7f', 'asset mean': '#000000'}
HEAD_COLORS = {'per-asset C': '#1f77b4', 'panel + FE': '#d62728', 'per-asset A': '#2ca02c', '-': '#000000'}


# ---------------------------------------------------------------- universe
def rows():
    """name -> (meta, frame[row, prediction])"""
    out = {}
    grid = json.loads((SRC/'grid.json').read_text())
    for c in grid:
        m, n = c['model'], c['standardization']
        g = TSFM_NAME[m]
        out[f'{g} {n} · C'] = (dict(group=g, kind='TSFM', head=HEAD['C'], standardization=n),
                              pd.read_parquet(SRC/'fits'/c['id']/'predictions.parquet'))
        out[f'{g} {n} · FE'] = (dict(group=g, kind='TSFM', head=HEAD['FE'], standardization=n),
                               pd.read_parquet(SRC/'panel_fe'/'fits'/f'e254_{m}_{n}_FE'/'predictions.parquet'))
    for c in R.CONFIGS:
        for h in R.HEADS:
            fs = [pd.read_parquet(SRC/'random_features'/'fits'/f'{c}_{h}_s{s}'/'predictions.parquet') for s in R.SEEDS]
            f = fs[0].copy(); f['prediction'] = np.mean([x.prediction.to_numpy() for x in fs], axis=0)
            out[f'{c} · {h}'] = (dict(group=c.split('_')[0].upper(), kind='random features', head=HEAD[h], standardization='-'), f)
    base = pd.read_parquet(SRC/'momentum_baseline.parquet')
    out['feature ridge · A'] = (dict(group='feature ridge', kind='reference', head=HEAD['A'], standardization='-'), base)
    out['feature ridge · FE'] = (dict(group='feature ridge', kind='reference', head=HEAD['FE'], standardization='-'),
                                 pd.read_parquet(SRC/'panel_fe'/'fits'/'e254_feature_ridge_FE'/'predictions.parquet'))
    p = pd.read_parquet(SRC/'panel.parquet', columns=['row', 'ucid', 'final_fit', TARGET])
    common_fit = np.load(M.SCR/'common_rows.npy')
    mean = p[common_fit & p.final_fit.to_numpy() & np.isfinite(p[TARGET])].groupby('ucid')[TARGET].mean()
    am = base.copy(); am['prediction'] = am.ucid.map(mean).to_numpy(float)
    out['asset mean'] = (dict(group='asset mean', kind='reference', head='-', standardization='-'), am)
    return out, base


def matrix(universe, base):
    common = set.intersection(*[set(f.loc[np.isfinite(f.prediction), 'row']) for _, f in universe.values()])
    g = base[base.row.isin(common) & np.isfinite(base[TARGET]) & np.isfinite(base.meta_model)]
    g = g[['row', 'date', 'ucid', TARGET, 'meta_model']].sort_values(['date', 'ucid']).reset_index(drop=True)
    g = g[g.groupby('date').row.transform('size') >= 10].reset_index(drop=True)
    names = list(universe)
    X = np.empty((len(g), len(names)))
    for j, k in enumerate(names):
        v = universe[k][1].set_index('row').prediction.reindex(g.row).to_numpy()
        X[:, j] = g.assign(_v=v).groupby('date')._v.rank(method='average', pct=True).to_numpy()
    assert np.isfinite(X).all()
    return g, names, X, common


# ---------------------------------------------------------------- scoring (parallel over dates)
_G = {}


def _score_days(args):
    days, W = args
    X, y, m, idx = _G['X'], _G['y'], _G['m'], _G['idx']
    corr, mmc = [], []
    for d in days:
        i = idx[d]
        c, mm = matrix_scores(X[i] @ W, y[i], m[i])
        corr.append(np.nan_to_num(c)); mmc.append(mm)
    return np.array(corr), np.array(mmc)


def score_cols(W, days, pool, workers):
    """(n_days x n_cols) CORR and MMC of the rank blends X @ W on the given day indices."""
    chunks = [days[i::workers] for i in range(workers)]
    res = list(pool.map(_score_days, [(c, W) for c in chunks]))
    corr = np.empty((len(days), W.shape[1])); mmc = np.empty_like(corr)
    for c, (a, b) in zip(chunks, res):
        pos = [days.index(d) for d in c]
        corr[pos], mmc[pos] = a, b
    return corr, mmc


def weights(sets, n):
    W = np.zeros((n, len(sets)))
    for j, s in enumerate(sets):
        W[list(s), j] = 1/len(s)
    return W


def beam_search(days, n, beam, pool, workers, max_k=10, keep=60):
    """Returns {k: [(frozenset, payout), ...]} best `keep` blends per size, ranked on mean daily payout over `days`."""
    best = {}
    sets = [frozenset([j]) for j in range(n)]
    for k in range(1, max_k+1):
        corr, mmc = score_cols(weights(sets, n), days, pool, workers)
        pay = (.1*corr+mmc).mean(0)
        order = np.argsort(-pay)
        best[k] = [(sets[j], float(pay[j])) for j in order[:keep]]
        frontier = [sets[j] for j in order[:beam]]
        print(f'beam k={k}: {len(sets)} blends scored, best {pay[order[0]]:.5f}', flush=True)
        if k == max_k:
            break
        sets = sorted({s | {j} for s in frontier for j in range(n) if j not in s}, key=sorted)
    return best


# ---------------------------------------------------------------- statistics
def stats(pay, corr, mmc):
    cum = np.r_[0., pay.cumsum()]; dd = float((np.maximum.accumulate(cum)-cum).max())
    b = bear_summary(pd.DataFrame(dict(payout=pay.to_numpy()), index=pd.DatetimeIndex(pay.index)), BEARS)
    return {'corr': corr.mean(), 'mmc': mmc.mean(), 'payout': pay.mean(), 'sharpe.p': pay.mean()/pay.std(ddof=0),
            'maxdd.p': dd, 'bear p.sharpe': b['bear_payout_sharpe'], 'bear dd(pay)': b['bear_payout_maxdd'],
            'calmar': pay.mean()/dd if dd > 0 else np.nan, 'burn(d)': int((pay < 0).sum()), 'bear_n': b['bear_n']}


def fmt_table(t, cols, digits=5):
    f = {c: (lambda v: f'{v:.{digits}f}' if isinstance(v, (float, np.floating)) and np.isfinite(v) else
             ('' if isinstance(v, (float, np.floating)) else str(v))) for c in cols}
    return t[cols].to_html(index=False, formatters=f, na_rep='', escape=True)


def main(workers, beam):
    global BEARS
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    BEARS = bear_periods(); M.BEARS_CACHE = BEARS
    started = time.time()
    universe, base = rows()
    g, names, X, common = matrix(universe, base)
    meta = pd.DataFrame([dict(name=k, **universe[k][0]) for k in names])
    dates = sorted(g.date.unique()); n = len(names)
    idx = g.groupby('date', sort=True).indices
    _G.update(X=X, y=g[TARGET].to_numpy(), m=g.meta_model.to_numpy(), idx=[idx[d] for d in dates])
    all_days = list(range(len(dates)))
    old_days = [i for i, d in enumerate(dates) if pd.Timestamp(d) < FORWARD_FROM]
    fwd_days = [i for i, d in enumerate(dates) if pd.Timestamp(d) >= FORWARD_FROM]
    dindex = pd.DatetimeIndex(dates)
    print(f'{n} rows, {len(g):,} asset-dates, {len(dates)} dates ({len(old_days)} E247 window + {len(fwd_days)} forward)', flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:            # fork: workers inherit _G
        # ---- standalone rows
        corr, mmc = score_cols(np.eye(n), all_days, pool, workers)
        C = pd.DataFrame(corr, index=dindex, columns=names); Mm = pd.DataFrame(mmc, index=dindex, columns=names)
        P = .1*C+Mm
        # check: singletons reproduce E247's daily_scores on the same rows
        for k in ['t0 rolling · C', 'asset mean', 'rff_rbf_bw1_d1024 · FE']:
            s = M.daily_scores(universe[k][1], base, common).loc[dates]
            np.testing.assert_allclose((.1*s['corr']+s.mmc).to_numpy(), P[k].to_numpy(), atol=1e-9)
        # ---- ensembles
        full = beam_search(all_days, n, beam, pool, workers)
        early = beam_search(old_days, n, beam, pool, workers)
        picked = sorted({s for k in full for s, _ in full[k][:15]} | {s for k in early for s, _ in early[k][:15]}, key=sorted)
        corr, mmc = score_cols(weights(picked, n), all_days, pool, workers)
    EP = pd.DataFrame(.1*corr+mmc, index=dindex); EC = pd.DataFrame(corr, index=dindex); EM = pd.DataFrame(mmc, index=dindex)
    col = {s: j for j, s in enumerate(picked)}
    label = lambda s: ' + '.join(sorted((names[i] for i in s), key=lambda x: -P[x].mean()))
    old_i, fwd_i = dindex[old_days], dindex[fwd_days]

    # ---- 1. table of every model
    asset_mean = P['asset mean']
    t = []
    for k in names:
        r = dict(meta[meta.name == k].iloc[0]); r.update(stats(P[k], C[k], Mm[k]))
        r['payout E247 win'] = P.loc[old_i, k].mean(); r['payout fwd'] = P.loc[fwd_i, k].mean()
        if k != 'asset mean':
            r['dpay vs asset mean'], r['t'] = newey_west((P[k]-asset_mean).to_numpy(), lag=20)
        t.append(r)
    t = pd.DataFrame(t).sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    t.insert(0, 'rank', np.arange(1, len(t)+1))
    t.to_csv(OUT/'E262_all_models.csv', index=False)
    P.to_csv(OUT/'E262_daily_payout.csv', index_label='date')
    order = t.name.tolist()
    cols1 = ['rank', 'name', 'group', 'head', 'standardization', 'corr', 'mmc', 'payout', 'sharpe.p', 'maxdd.p', 'bear p.sharpe',
             'bear dd(pay)', 'calmar', 'burn(d)', 'payout E247 win', 'payout fwd', 'dpay vs asset mean', 't']

    # ---- 2. cumulative payout of everything
    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
    shade_bears(ax, BEARS, dindex[0], dindex[-1])
    for k in order[::-1]:
        grp = meta.set_index('name').group[k]
        ref = grp in ('feature ridge', 'asset mean')
        ax.plot(dindex, P[k].cumsum(), color=COLORS[grp], lw=2.2 if ref else .8, alpha=1 if ref else .55,
                ls='--' if k == 'feature ridge · A' else '-', zorder=3 if ref else 2)
    for grp in GROUP_ORDER:
        ax.plot([], [], color=COLORS[grp], lw=2, label=f'{grp} ({int((meta.group == grp).sum())})')
    ax.legend(loc='upper left', fontsize=9); ax.grid(alpha=.2)
    ax.set(title='Cumulative payout of every model tried (112 rows; references thick; shaded = BTC-USD bear markets)',
           xlabel='Date', ylabel='Cumulative payout (0.1 CORR + proxy MMC)')
    fig.savefig(OUT/'E262_cumulative_all.png', dpi=140); plt.close(fig)

    # ---- 3. correlation heatmap, ordered by group then payout
    hm = sorted(names, key=lambda k: (GROUP_ORDER.index(meta.set_index('name').group[k]), -P[k].mean()))
    cm = P[hm].corr(); cm.to_csv(OUT/'E262_payout_correlation.csv')
    fig, ax = plt.subplots(figsize=(17, 15.5), layout='constrained')
    im = ax.imshow(cm.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(hm, rotation=90, fontsize=4.2)
    ax.set_yticks(range(n)); ax.set_yticklabels(hm, fontsize=4.2)
    edges = np.cumsum([sum(meta.set_index('name').group[k] == grp for k in hm) for grp in GROUP_ORDER])[:-1]
    for e in edges:
        ax.axhline(e-.5, color='k', lw=.8); ax.axvline(e-.5, color='k', lw=.8)
    fig.colorbar(im, ax=ax, shrink=.6, label='Pearson correlation of daily payout')
    ax.set_title('Daily-payout correlation between every model (blocks = representation groups, payout-descending within a block)')
    fig.savefig(OUT/'E262_payout_correlation.png', dpi=150); plt.close(fig)

    # ---- 4-6. boxplots
    def boxplot(frame, by, cats, title, path, hue='head'):
        fig, ax = plt.subplots(figsize=(13, 6), layout='constrained')
        data = [frame.loc[frame[by] == c, 'payout'].to_numpy() for c in cats]
        ax.boxplot(data, positions=range(len(cats)), widths=.55, showfliers=False, medianprops=dict(color='k'))
        rng = np.random.default_rng(0)
        for i, c in enumerate(cats):
            sub = frame[frame[by] == c]
            ax.scatter(i+rng.uniform(-.18, .18, len(sub)), sub.payout, s=16, alpha=.8, zorder=3,
                       c=[HEAD_COLORS[h] for h in sub[hue]])
        for h, colr in HEAD_COLORS.items():
            if (frame[hue] == h).any():
                ax.scatter([], [], c=colr, s=16, label=h)
        ax.axhline(t.loc[t.name == 'asset mean', 'payout'].iloc[0], color='k', ls=':', lw=1, label='per-asset historical mean')
        ax.set_xticks(range(len(cats))); ax.set_xticklabels([f'{c}\n(n={int((frame[by] == c).sum())})' for c in cats])
        ax.set(title=title, ylabel='Mean daily payout'); ax.grid(alpha=.2, axis='y'); ax.legend(fontsize=8, title='head')
        fig.savefig(path, dpi=140); plt.close(fig)
        return frame.groupby(by).payout.describe()[['count', 'mean', '50%', 'min', 'max']].reindex(cats)

    groups_present = [grp for grp in GROUP_ORDER if (t.group == grp).any()]
    by_group = boxplot(t, 'group', groups_present, 'Payout by representation group (every model; points coloured by head)',
                       OUT/'E262_box_group.png')
    ts = t[t.kind == 'TSFM']
    norms = ts.groupby('standardization').payout.median().sort_values(ascending=False).index.tolist()
    by_norm = boxplot(ts, 'standardization', norms, 'Payout by H standardization (TSFM rows, both heads; RFF/ROCKET have none)',
                      OUT/'E262_box_norm.png')
    tsfms = ts.groupby('group').payout.median().sort_values(ascending=False).index.tolist()
    by_tsfm = boxplot(ts, 'group', tsfms, 'Payout by TSFM (8 standardizations x 2 heads each)', OUT/'E262_box_tsfm.png')
    for frame, f in [(by_group, 'group'), (by_norm, 'norm'), (by_tsfm, 'tsfm')]:
        frame.to_csv(OUT/f'E262_box_{f}.csv')

    # ---- 7. ensembles (full-window search) + best standalone in the same table
    best_single = t.name.iloc[0]
    erows = []
    seen = []
    for s in [s for k in range(2, 11) for s, _ in full[k][:1]] + sorted({s for k in range(2, 11) for s, _ in full[k][:15]},
                                                                     key=lambda s: -EP[col[s]].mean())[:15]:
        if s in seen:
            continue
        seen.append(s)
        j = col[s]
        r = dict(ensemble=label(s), k=len(s), **stats(EP[j], EC[j], EM[j]),
                 **{'payout E247 win': EP.loc[old_i, j].mean(), 'payout fwd': EP.loc[fwd_i, j].mean()})
        r['dpay vs best single'], r['t'] = newey_west((EP[j]-P[best_single]).to_numpy(), lag=20)
        erows.append(r)
    ens = pd.DataFrame(erows).sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    single_row = dict(ensemble=f'[best standalone] {best_single}', k=1, **stats(P[best_single], C[best_single], Mm[best_single]),
                      **{'payout E247 win': P.loc[old_i, best_single].mean(), 'payout fwd': P.loc[fwd_i, best_single].mean()})
    ens = pd.concat([ens, pd.DataFrame([single_row])], ignore_index=True)
    ens.to_csv(OUT/'E262_ensembles_full.csv', index=False)
    best_by_k = pd.DataFrame([dict(k=k, payout=full[k][0][1], best=label(full[k][0][0])) for k in range(1, 11)])
    best_by_k.to_csv(OUT/'E262_best_by_size.csv', index=False)

    # ---- honest check: chosen on E247's window, read on the forward window
    single_early = max(names, key=lambda k: P.loc[old_i, k].mean())
    hrows = []
    for s in sorted({s for k in range(2, 11) for s, _ in early[k][:15]}, key=lambda s: -EP.loc[old_i, col[s]].mean())[:5]:
        j = col[s]
        d, tt = newey_west((EP.loc[fwd_i, j]-P.loc[fwd_i, single_early]).to_numpy(), lag=20)
        hrows.append(dict(ensemble=label(s), k=len(s), **{'payout E247 win (chosen)': EP.loc[old_i, j].mean(),
                     'payout fwd': EP.loc[fwd_i, j].mean(), 'sharpe.p fwd': EP.loc[fwd_i, j].mean()/EP.loc[fwd_i, j].std(ddof=0),
                     'dpay fwd vs early single': d, 't': tt}))
    hrows.append(dict(ensemble=f'[best standalone on E247 window] {single_early}', k=1,
                      **{'payout E247 win (chosen)': P.loc[old_i, single_early].mean(), 'payout fwd': P.loc[fwd_i, single_early].mean(),
                         'sharpe.p fwd': P.loc[fwd_i, single_early].mean()/P.loc[fwd_i, single_early].std(ddof=0)}))
    fwd_best = max(names, key=lambda k: P.loc[fwd_i, k].mean())
    hrows.append(dict(ensemble=f'[best standalone on the forward window, hindsight] {fwd_best}', k=1,
                      **{'payout E247 win (chosen)': P.loc[old_i, fwd_best].mean(), 'payout fwd': P.loc[fwd_i, fwd_best].mean(),
                         'sharpe.p fwd': P.loc[fwd_i, fwd_best].mean()/P.loc[fwd_i, fwd_best].std(ddof=0)}))
    honest = pd.DataFrame(hrows); honest.to_csv(OUT/'E262_ensembles_chosen_early_read_forward.csv', index=False)

    # ---- 8. cumulative: top 5 ensembles + top 5 standalone
    top_e = [s for s in sorted({s for k in range(2, 11) for s, _ in full[k][:15]}, key=lambda s: -EP[col[s]].mean())][:5]
    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
    shade_bears(ax, BEARS, dindex[0], dindex[-1])
    cmap = plt.get_cmap('Reds')
    for i, s in enumerate(top_e):
        j = col[s]
        ax.plot(dindex, EP[j].cumsum(), color=cmap(.9-.12*i), lw=2,
                label=f'E{i+1} (k={len(s)}) {EP[j].mean():.4f}')
    bmap = plt.get_cmap('Blues')
    for i, k in enumerate(order[:5]):
        ax.plot(dindex, P[k].cumsum(), color=bmap(.9-.12*i), lw=1.6, ls='--', label=f'{k} {P[k].mean():.4f}')
    ax.plot(dindex, P['asset mean'].cumsum(), color='k', lw=1.2, ls=':', label=f'asset mean {P["asset mean"].mean():.4f}')
    ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.2)
    ax.set(title='Top 5 ensembles (solid red, chosen on the full window) vs top 5 standalone rows (dashed blue)',
           xlabel='Date', ylabel='Cumulative payout')
    fig.savefig(OUT/'E262_cumulative_top.png', dpi=140); plt.close(fig)
    key = pd.DataFrame([dict(id=f'E{i+1}', k=len(s), payout=EP[col[s]].mean(), members=label(s)) for i, s in enumerate(top_e)])

    # ---- page
    bear_txt = describe(BEARS, dindex[0], dindex[-1])
    e_cols = ['ensemble', 'k', 'corr', 'mmc', 'payout', 'sharpe.p', 'maxdd.p', 'bear p.sharpe', 'bear dd(pay)', 'calmar', 'burn(d)',
              'payout E247 win', 'payout fwd', 'dpay vs best single', 't']
    h_cols = ['ensemble', 'k', 'payout E247 win (chosen)', 'payout fwd', 'sharpe.p fwd', 'dpay fwd vs early single', 't']
    css = ('body{font-family:sans-serif;margin:20px;font-size:11.5px}table{border-collapse:collapse;font-size:8.5px;margin-bottom:10px}'
           'td,th{border:1px solid #ccc;padding:2px 4px}th{background:#f2f2f2}img{width:100%;page-break-inside:avoid}'
           'h2{page-break-before:always;margin-top:4px}h2.first{page-break-before:avoid}')
    html = (f'<html><head><meta charset="utf-8"><style>{css}</style></head><body>'
            '<h1>E262 — v2.0 representations: every model tried, and ensembles of up to 10 members</h1>'
            f'<p>Every representation model tried on the 22 native v2.0 features (E247 / E254 / E255), scored on the full out-of-sample '
            f'window {dindex[0].date()}..{dindex[-1].date()} ({len(dates)} dates: {len(old_days)} on E247\'s window, already inspected, '
            f'and {len(fwd_days)} on E256\'s forward window from {FORWARD_FROM.date()}, clean). Every row is on the same {len(g):,} '
            'asset-dates. Nothing is refitted.</p>'
            '<p><b>Inputs.</b> TSFM rows (Timestral, t0, Chronos-2, TabPFN-TS, frozen): each asset\'s resolved 20-day label history '
            '(labels through D&minus;35 calendar days) with its 22 v2.0 features as covariates, 256-date context; H = the pre-head state, '
            'one of 8 standardizations. RFF: random cosine features of the row\'s 22 bins. ROCKET: random dilated causal kernels over the '
            'asset\'s trailing 256 rows of the 22 bins plus the resolved-label channel. <b>Heads.</b> per-asset C = one ridge per asset '
            'on the design-C concatenation over training assets; per-asset A = one ridge per asset on its own representation; '
            'panel + FE = one pooled ridge with an unpenalised asset fixed effect. References: the same heads on the raw 22 features '
            '(feature ridge) and the per-asset historical mean of training labels.</p>'
            '<p>Payout = 0.1 CORR + proxy MMC (historical meta model) per date; sharpe.p = mean / population sd of daily payout; '
            'maxdd.p = deepest fall of cumulative payout; calmar = payout / maxdd.p; burn(d) = days with negative payout. '
            f'bear p.sharpe / bear dd(pay): the same on the {int(t.bear_n.iloc[0])} dates inside BTC-USD bear markets '
            f'(falls of at least {BEAR_DROP:.0%}, labelled ex post): {bear_txt}. Shaded on the cumulative plots. '
            'dpay / t: paired Newey-West (lag 20) daily-payout delta. "payout E247 win" / "payout fwd": the same row on the two parts of the window.</p>'
            '<h2 class="first">1. Every model tried, by payout</h2>'
            + fmt_table(t, cols1)
            + '<h2>2. Cumulative payout of everything</h2><img src="E262_cumulative_all.png">'
            + '<h2>3. Daily-payout correlation between every model</h2><img src="E262_payout_correlation.png">'
            + '<h2>4. Payout by representation group</h2><img src="E262_box_group.png">'
            + by_group.to_html(float_format=lambda v: f'{v:.5f}')
            + '<h2>5. Payout by H standardization</h2><p>TSFM rows only (4 TSFMs x 2 heads per standardization); RFF, ROCKET '
              'and the references have no H standardization.</p><img src="E262_box_norm.png">'
            + by_norm.to_html(float_format=lambda v: f'{v:.5f}')
            + '<h2>6. TSFMs: payout by model</h2><p>8 standardizations x 2 heads (per-asset C, panel + FE) per TSFM.</p>'
              '<img src="E262_box_tsfm.png">'
            + by_tsfm.to_html(float_format=lambda v: f'{v:.5f}')
            + '<h2>7. Ensembles of up to 10 members</h2>'
            f'<p>Equal-weight average of per-date prediction ranks over any subset of the {n} rows. Exhaustive search is infeasible '
            f'(C({n},10) &asymp; 4&middot;10<sup>13</sup>), so a beam search keeps the {beam} best blends of each size, extends each by '
            'every row, and keeps the best again, up to 10 members. The table holds the best blend of each size 2..10 and the 15 best '
            'overall, with the best standalone row as the last line; dpay / t vs that standalone. <b>These blends are chosen on the '
            'window they are scored on, so their payouts are upper bounds.</b></p>'
            + fmt_table(ens, e_cols)
            + '<p>Best payout by ensemble size (full-window search):</p>'
            + best_by_k.to_html(index=False, float_format=lambda v: f'{v:.5f}')
            + '<h3>Honest check: chosen on E247\'s window, read on the forward window</h3>'
            f'<p>The same beam search run on the {len(old_days)} dates up to {(FORWARD_FROM-pd.Timedelta(days=1)).date()} only; its 5 best '
            f'blends and the best standalone row on that window are then read on the {len(fwd_days)} forward dates, which played no part '
            'in the choice. dpay / t: paired NW20 on the forward dates vs the standalone chosen the same way. The last line is the best '
            'standalone on the forward window itself (hindsight, for scale).</p>'
            + fmt_table(honest, h_cols)
            + '<h2>8. Top 5 ensembles vs top 5 standalone rows</h2><img src="E262_cumulative_top.png">'
            + key.to_html(index=False, float_format=lambda v: f'{v:.5f}')
            + '<p>Historical comparison only: no live or investment-return claim. Pretrained TSFM checkpoints may overlap the history.</p>'
            + '</body></html>')
    page = OUT/'E262_v20_representations.html'; page.write_text(html)
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', 'lovelace', f'cd {REPO} && {M.E.PYTHON} -m src.analysis.html_pdf {page}'],
                       capture_output=True, text=True, timeout=900)
    M.E.save(OUT/'COMPLETE.json', dict(experiment='E262', rows=n, dates=len(dates), asset_dates=len(g), beam=beam,
             status='success' if r.returncode == 0 else 'pdf_failed', stderr=r.stderr[-2000:], seconds=time.time()-started,
             report=str(page.with_suffix('.pdf'))))
    print('E262 done', time.time()-started, 'pdf', r.returncode, r.stderr[-500:], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--beam', type=int, default=100)
    a = ap.parse_args()
    main(a.workers, a.beam)
