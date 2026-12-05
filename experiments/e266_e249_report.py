"""E266: the E249 report (momentum3 representations) rebuilt in E262's layout -- every model tried, grouped boxplots,
rank-blend ensembles of up to 10 members.

    python3 experiments/e266_e249_report.py [--workers 8] [--beam 100]

Universe (101 rows), every row E249's report scored, all on E206's common test sample (40,652 asset-dates, 297 dates,
2025-01-01..2026-02-19), nothing refitted:
  * TSFM ridge heads on the recommended H (chronos2/t0 rolling, timestral robust, tabpfnts asset):
    per-asset C and A (E206), panel + FE (E250)
  * 45 RFF / ROCKET ridge rows (E249: 15 generator configs x heads C / A / FE, predictions averaged over 5 seeds)
  * 42 E258 rows: LightGBM / TabNet / MLP tuned from scratch on 4 TSFM + 2 RFF representations, per-asset A, panel + FE,
    and (MLP) panel + learned asset embedding
  * references: the 33-bin momentum ridge (E206) and the per-asset historical mean of final-fit labels
  * 13 finished walk-forward sequence networks on the raw 33-bin momentum3 sequence (84 rows), 3-seed rank averages:
    E246 LSTM per-asset / plain panel x MSE / CORR / PAYOUT, E251 LSTM panel + FE / panel + EMB x the same three
    losses, E248 Transformer per-asset / PAYOUT (E259 / E260 are still running and are left out)
Ensembles: equal-weight per-date rank averages, beam search (as E262) over sizes 1..10 on the full window (in-sample
upper bound); the honest check runs the same search on the first half of the dates and reads its picks on the second.
The H-standardization boxplot reads E206's 48 per-asset C / A ridge fits (4 TSFMs x 6 standardizations x 2 heads), a
section of its own because E249's universe holds one standardization per TSFM.
Writes results/reports/crypto/e249_rff_momentum3/E249_rff_momentum3.{html,pdf} and E266_* tables / figures there.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e249_rff_momentum3 as W  # noqa: E402
import e245_dim_norm as R  # noqa: E402  (E206 scorer replay)
from e206_momentum3_tsfm import matrix_scores  # noqa: E402
from src.analysis.btc_regimes import BEAR_DROP, bear_periods, bear_summary, describe, shade_bears  # noqa: E402
from src.analysis.cross_target import newey_west  # noqa: E402

OUT = W.ROOT
E206 = W.E206
TARGET = W.TARGET
TSFM_NAME = {'timestral': 'Timestral', 't0': 't0', 'chronos2': 'Chronos-2', 'tabpfnts': 'TabPFN-TS'}
HEAD = {'C': 'per-asset C', 'A': 'per-asset A', 'FE': 'panel + FE', 'EMB': 'panel + EMB', 'P': 'panel'}
LEARNER = {'ridge': 'ridge', 'lgb': 'LightGBM', 'tabnet': 'TabNet', 'mlp': 'MLP'}
GROUP_ORDER = ['Timestral', 't0', 'Chronos-2', 'TabPFN-TS', 'RFF', 'ROCKET', 'LSTM', 'Transformer', 'momentum ridge', 'asset mean']
COLORS = {'Timestral': '#1f77b4', 't0': '#ff7f0e', 'Chronos-2': '#2ca02c', 'TabPFN-TS': '#d62728', 'RFF': '#9467bd',
          'ROCKET': '#8c564b', 'LSTM': '#e377c2', 'Transformer': '#17becf', 'momentum ridge': '#7f7f7f', 'asset mean': '#000000'}
HEAD_COLORS = {'per-asset C': '#1f77b4', 'panel + FE': '#d62728', 'per-asset A': '#2ca02c', 'panel + EMB': '#ff7f0e', 'panel': '#9467bd', '-': '#000000'}
LEARNER_MARK = {'ridge': 'o', 'LightGBM': 's', 'TabNet': '^', 'MLP': 'D', 'LSTM': 'v', 'Transformer': '*', '-': 'o'}
CRYPTO = REPO/'results/reports/crypto'
# finished walk-forward sequence networks: (architecture, head, loss, fit directory)
NETS = ([('LSTM', h, l, CRYPTO/'e246_lstm_walkforward'/'fits'/f'lstm_{a}_{l}') for a, h in [('asset', 'A'), ('panel', 'P')]
         for l in ['mse', 'corr', 'payout']]
        + [('LSTM', h, l, CRYPTO/'e251_lstm_panel_fe'/'fits'/f'lstm_{a}_{l}') for a, h in [('panelfe', 'FE'), ('panelemb', 'EMB')]
           for l in ['mse', 'corr', 'payout']]
        + [('Transformer', 'A', 'payout', CRYPTO/'e248_transformer_walkforward'/'fits'/'tf_asset_payout')])


def net_rows(base):
    """E246-family predictions are keyed by E246's covered_keys position; map them to E206's row ids via (ucid, date)."""
    k = pd.read_parquet(CRYPTO/'e246_lstm_walkforward'/'covered_keys.parquet')
    k = pd.DataFrame(dict(ucid=k.ucid.astype(str).to_numpy(), date=pd.to_datetime(k.date).to_numpy(), krow=np.arange(len(k))))
    b = pd.DataFrame(dict(row=base.row.to_numpy(), ucid=base.ucid.astype(str).to_numpy(), date=pd.to_datetime(base.date).to_numpy()))
    b = b.merge(k, on=['ucid', 'date'], how='left')
    out = {}
    for arch, h, loss, path in NETS:
        p = pd.read_parquet(path/'predictions.parquet').set_index('row').prediction
        v = p.reindex(b.krow.fillna(-1).astype(int)).to_numpy()
        out[f'{arch} · {HEAD[h].replace("panel + ", "panel ")} · {loss.upper()}'] = (
            dict(group=arch, kind='sequence net', learner=arch, head=HEAD[h], standardization='-', width=np.nan),
            pd.DataFrame(dict(row=b.row.to_numpy(), prediction=v)))
    return out


# ---------------------------------------------------------------- universe
def rep_label(rep):
    return TSFM_NAME.get(rep, rep)


def rows():
    """name -> (meta, frame[row, prediction])"""
    out = {}
    grid = {(c['model'], c['standardization'], c['design']): c['id'] for c in json.loads((E206/'grid.json').read_text())}
    for m, norm in W.RECOMMENDED.items():
        g = TSFM_NAME[m]
        for h, path in [('C', E206/'fits'/grid[(m, norm, 'C')]/'predictions.parquet'),
                        ('A', E206/'fits'/grid[(m, norm, 'A')]/'predictions.parquet'),
                        ('FE', OUT/'fits'/f'tsfm_{m}_FE'/'predictions.parquet')]:
            out[f'{g} {norm} · ridge {h}'] = (dict(group=g, kind='TSFM', learner='ridge', head=HEAD[h], standardization=norm,
                                                   width=np.nan), pd.read_parquet(path))
    for c in W.CONFIGS:
        for h in W.HEADS:
            fs = [pd.read_parquet(OUT/'fits'/f'{c}_{h}_s{s}'/'predictions.parquet') for s in W.SEEDS]
            f = fs[0][['row']].copy()
            f['prediction'] = np.mean([x.set_index('row').prediction.reindex(f.row).to_numpy() for x in fs], axis=0)
            out[f'{c} · ridge {h}'] = (dict(group='ROCKET' if c.startswith('rocket') else 'RFF', kind='random features',
                                            learner='ridge', head=HEAD[h], standardization='-', width=int(c.split('_d')[-1])), f)
    for rep in W.E258_REPS:
        for m, h in W.E258_HEADS:
            g = TSFM_NAME.get(rep, 'RFF')
            out[f'{rep_label(rep)}{" "+W.RECOMMENDED[rep] if rep in W.RECOMMENDED else ""} · {LEARNER[m]} {h}'] = (
                dict(group=g, kind='TSFM' if rep in TSFM_NAME else 'random features', learner=LEARNER[m], head=HEAD[h],
                     standardization=W.RECOMMENDED.get(rep, '-'), width=np.nan if rep in TSFM_NAME else 1024),
                pd.read_parquet(W.E258_ROOT/'fits'/f'{rep}_{m}_{h}'/'predictions.parquet'))
    base = pd.read_parquet(E206/'momentum_baseline.parquet')
    out['momentum ridge · A'] = (dict(group='momentum ridge', kind='reference', learner='ridge', head=HEAD['A'],
                                      standardization='-', width=np.nan), base[['row', 'prediction']])
    P = W.Panel(); fitm = P.fit_rows('final')
    means = pd.Series(P.y[fitm]).groupby(P.assets[fitm]).mean()
    am = base[['row', 'ucid']].assign(prediction=base.ucid.map(means).to_numpy(float))
    out.update(net_rows(base))
    out['asset mean'] = (dict(group='asset mean', kind='reference', learner='-', head='-', standardization='-', width=np.nan), am)
    return out, base, grid


def matrix(universe, base, common):
    for k, (_, f) in universe.items():
        miss = len(common-set(f.loc[np.isfinite(f.prediction), 'row']))
        assert not miss, (k, miss)
    g = base[base.row.isin(common) & np.isfinite(base[TARGET]) & np.isfinite(base.meta_model)]
    g = g[['row', 'date', 'ucid', TARGET, 'meta_model']].sort_values(['date', 'ucid']).reset_index(drop=True)
    g = g[g.groupby('date').row.transform('size') >= 10].reset_index(drop=True)
    names = list(universe)
    X = np.empty((len(g), len(names)))
    for j, k in enumerate(names):
        v = universe[k][1].set_index('row').prediction.reindex(g.row).to_numpy()
        X[:, j] = g.assign(_v=v).groupby('date')._v.rank(method='average', pct=True).to_numpy()
    assert np.isfinite(X).all()
    return g, names, X


# ---------------------------------------------------------------- scoring (parallel over dates), as E262
_G = {}


def _score_days(args):
    days, Wt = args
    X, y, m, idx = _G['X'], _G['y'], _G['m'], _G['idx']
    corr, mmc = [], []
    for d in days:
        i = idx[d]
        c, mm = matrix_scores(X[i] @ Wt, y[i], m[i])
        corr.append(np.nan_to_num(c)); mmc.append(mm)
    return np.array(corr), np.array(mmc)


def score_cols(Wt, days, pool, workers):
    chunks = [days[i::workers] for i in range(workers)]
    res = list(pool.map(_score_days, [(c, Wt) for c in chunks]))
    corr = np.empty((len(days), Wt.shape[1])); mmc = np.empty_like(corr)
    pos_of = {d: i for i, d in enumerate(days)}
    for c, (a, b) in zip(chunks, res):
        pos = [pos_of[d] for d in c]
        corr[pos], mmc[pos] = a, b
    return corr, mmc


def weights(sets, n):
    Wt = np.zeros((n, len(sets)))
    for j, s in enumerate(sets):
        Wt[list(s), j] = 1/len(s)
    return Wt


def beam_search(days, n, beam, pool, workers, max_k=10, keep=60):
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
    BEARS = bear_periods()
    started = time.time()
    universe, base, grid = rows()
    common = R.common_rows()
    g, names, X = matrix(universe, base, common)
    meta = pd.DataFrame([dict(name=k, **universe[k][0]) for k in names])
    mi = meta.set_index('name')
    dates = sorted(g.date.unique()); n = len(names)
    idx = g.groupby('date', sort=True).indices
    _G.update(X=X, y=g[TARGET].to_numpy(), m=g.meta_model.to_numpy(), idx=[idx[d] for d in dates])
    all_days = list(range(len(dates)))
    half = len(dates)//2
    h1_days, h2_days = all_days[:half], all_days[half:]
    dindex = pd.DatetimeIndex(dates)
    print(f'{n} rows, {len(g):,} asset-dates, {len(dates)} dates (H1 {len(h1_days)} + H2 {len(h2_days)})', flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        corr, mmc = score_cols(np.eye(n), all_days, pool, workers)
        C = pd.DataFrame(corr, index=dindex, columns=names); Mm = pd.DataFrame(mmc, index=dindex, columns=names)
        P = .1*C+Mm
        for k in ['t0 rolling · ridge C', 'asset mean', 'rff_rbf_bw1_d1024 · TabNet FE', 'Chronos-2 rolling · MLP EMB']:
            s = R.daily_scores(universe[k][1], base, common).loc[dates]
            np.testing.assert_allclose((.1*s['corr']+s.mmc).to_numpy(), P[k].to_numpy(), atol=1e-9)
        # parity with the previous E249 table (same rows, same scorer)
        old = pd.read_csv(OUT/'E249_table.csv', index_col=0)
        np.testing.assert_allclose(old.loc['asset_mean', 'payout'], P['asset mean'].mean(), atol=1e-9)
        np.testing.assert_allclose(old.loc['e258_rff_rbf_bw1_d1024_tabnet_FE', 'payout'], P['rff_rbf_bw1_d1024 · TabNet FE'].mean(), atol=1e-9)
        full = beam_search(all_days, n, beam, pool, workers)
        early = beam_search(h1_days, n, beam, pool, workers)
        picked = sorted({s for k in full for s, _ in full[k][:15]} | {s for k in early for s, _ in early[k][:15]}, key=sorted)
        corr, mmc = score_cols(weights(picked, n), all_days, pool, workers)
    EP = pd.DataFrame(.1*corr+mmc, index=dindex); EC = pd.DataFrame(corr, index=dindex); EM = pd.DataFrame(mmc, index=dindex)
    col = {s: j for j, s in enumerate(picked)}
    label = lambda s: ' + '.join(sorted((names[i] for i in s), key=lambda x: -P[x].mean()))
    h1_i, h2_i = dindex[h1_days], dindex[h2_days]

    # ---- 1. every model
    asset_mean = P['asset mean']
    t = []
    for k in names:
        r = dict(mi.loc[k]); r['name'] = k; r.update(stats(P[k], C[k], Mm[k]))
        r['payout H1'] = P.loc[h1_i, k].mean(); r['payout H2'] = P.loc[h2_i, k].mean()
        if k != 'asset mean':
            r['dpay vs asset mean'], r['t'] = newey_west((P[k]-asset_mean).to_numpy(), lag=20)
        t.append(r)
    t = pd.DataFrame(t).sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    t.insert(0, 'rank', np.arange(1, len(t)+1))
    t.to_csv(OUT/'E266_all_models.csv', index=False)
    P.to_csv(OUT/'E266_daily_payout.csv', index_label='date')
    order = t.name.tolist()
    cols1 = ['rank', 'name', 'group', 'learner', 'head', 'corr', 'mmc', 'payout', 'sharpe.p', 'maxdd.p', 'bear p.sharpe',
             'bear dd(pay)', 'calmar', 'burn(d)', 'payout H1', 'payout H2', 'dpay vs asset mean', 't']

    # ---- 2. cumulative payout of everything
    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
    shade_bears(ax, BEARS, dindex[0], dindex[-1])
    for k in order[::-1]:
        grp = mi.group[k]; ref = grp in ('momentum ridge', 'asset mean')
        ax.plot(dindex, P[k].cumsum(), color=COLORS[grp], lw=2.2 if ref else .8, alpha=1 if ref else .55,
                ls='--' if grp == 'momentum ridge' else '-', zorder=3 if ref else 2)
    for grp in GROUP_ORDER:
        ax.plot([], [], color=COLORS[grp], lw=2, label=f'{grp} ({int((meta.group == grp).sum())})')
    ax.legend(loc='upper left', fontsize=9); ax.grid(alpha=.2)
    ax.set(title=f'Cumulative payout of every model tried ({n} rows; references thick; shaded = BTC-USD bear markets)',
           xlabel='Date', ylabel='Cumulative payout (0.1 CORR + proxy MMC)')
    fig.savefig(OUT/'E266_cumulative_all.png', dpi=140); plt.close(fig)

    # ---- 3. correlation heatmap, ordered by group then payout
    hm = sorted(names, key=lambda k: (GROUP_ORDER.index(mi.group[k]), -P[k].mean()))
    cm = P[hm].corr(); cm.to_csv(OUT/'E266_payout_correlation.csv')
    fig, ax = plt.subplots(figsize=(17, 15.5), layout='constrained')
    im = ax.imshow(cm.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(hm, rotation=90, fontsize=4.4)
    ax.set_yticks(range(n)); ax.set_yticklabels(hm, fontsize=4.4)
    edges = np.cumsum([sum(mi.group[k] == grp for k in hm) for grp in GROUP_ORDER])[:-1]
    for e in edges:
        ax.axhline(e-.5, color='k', lw=.8); ax.axvline(e-.5, color='k', lw=.8)
    fig.colorbar(im, ax=ax, shrink=.6, label='Pearson correlation of daily payout')
    ax.set_title('Daily-payout correlation between every model (blocks = representation groups, payout-descending within a block)')
    fig.savefig(OUT/'E266_payout_correlation.png', dpi=150); plt.close(fig)

    # ---- 4+. boxplots
    am_pay = float(asset_mean.mean()); mr_pay = float(P['momentum ridge · A'].mean())

    def boxplot(frame, by, cats, title, path, hue='head', marker='learner'):
        fig, ax = plt.subplots(figsize=(13, 6), layout='constrained')
        data = [frame.loc[frame[by] == c, 'payout'].to_numpy() for c in cats]
        ax.boxplot(data, positions=range(len(cats)), widths=.55, showfliers=False, medianprops=dict(color='k'))
        rng = np.random.default_rng(0)
        for i, c in enumerate(cats):
            sub = frame[frame[by] == c]
            x = i+rng.uniform(-.18, .18, len(sub))
            for mk in sub[marker].unique():
                s = (sub[marker] == mk).to_numpy()
                ax.scatter(x[s], sub.payout[s], s=18, alpha=.85, zorder=3, marker=LEARNER_MARK.get(mk, 'o'),
                           c=[HEAD_COLORS[h] for h in sub[hue][s]])
        for h, colr in HEAD_COLORS.items():
            if (frame[hue] == h).any():
                ax.scatter([], [], c=colr, s=18, label=h)
        if marker == 'learner':
            for mk, sym in LEARNER_MARK.items():
                if mk != '-' and (frame[marker] == mk).any():
                    ax.scatter([], [], c='grey', marker=sym, s=18, label=mk)
        ax.axhline(am_pay, color='k', ls=':', lw=1, label=f'per-asset historical mean {am_pay:.4f}')
        ax.axhline(mr_pay, color='grey', ls='--', lw=1, label=f'momentum ridge {mr_pay:.4f}')
        ax.set_xticks(range(len(cats))); ax.set_xticklabels([f'{c}\n(n={int((frame[by] == c).sum())})' for c in cats])
        ax.set(title=title, ylabel='Mean daily payout'); ax.grid(alpha=.2, axis='y'); ax.legend(fontsize=7.5, ncol=2)
        fig.savefig(path, dpi=140); plt.close(fig)
        return frame.groupby(by).payout.describe()[['count', 'mean', '50%', 'min', 'max']].reindex(cats)

    mod = t[t.kind != 'reference']
    boxes = []
    groups = [grp for grp in GROUP_ORDER[:8] if (mod.group == grp).any()]
    boxes.append(('Payout by representation group', 'Every non-reference row; colour = head, marker = learner.',
                  boxplot(mod, 'group', groups, 'Payout by representation group (colour = head, marker = learner)', OUT/'E266_box_group.png'),
                  'E266_box_group.png'))
    ts = mod[mod.kind == 'TSFM']
    tsfms = ts.groupby('group').payout.median().sort_values(ascending=False).index.tolist()
    boxes.append(('TSFMs: payout by model', 'Each TSFM\'s recommended H through every learner and head (ridge C / A / FE, '
                  'LightGBM / TabNet A / FE, MLP A / FE / EMB): 10 rows per TSFM.',
                  boxplot(ts, 'group', tsfms, 'Payout by TSFM (all learners x heads)', OUT/'E266_box_tsfm.png'), 'E266_box_tsfm.png'))
    learners = ['ridge', 'LightGBM', 'TabNet', 'MLP', 'LSTM', 'Transformer']
    boxes.append(('Payout by learner', 'New view. Every non-reference row by the model fitted on the representation. Ridge carries '
                  'the 45 RFF / ROCKET configurations and the 12 TSFM rows; LightGBM / TabNet / MLP carry E258\'s 6 representations; '
                  'LSTM / Transformer read the raw 33-bin momentum3 sequence (one row per head x loss).',
                  boxplot(mod, 'learner', learners, 'Payout by learner (colour = head, marker = learner)', OUT/'E266_box_learner.png'),
                  'E266_box_learner.png'))
    heads = ['panel + FE', 'per-asset C', 'per-asset A', 'panel + EMB', 'panel']
    boxes.append(('Payout by head', 'New view. Per-asset (C on the design-C concatenation, A on the asset\'s own representation) '
                  'vs one pooled model with asset fixed effects (FE), a learned asset embedding (EMB: MLP, LSTM) or no asset part (panel: LSTM only).',
                  boxplot(mod, 'head', heads, 'Payout by head (colour = head, marker = learner)', OUT/'E266_box_head.png'),
                  'E266_box_head.png'))
    # learner x head on the same 6 representations (E258's), ridge included -- like for like
    same = mod[mod.name.map(lambda k: any(k.startswith(p) for p in ['Timestral', 't0', 'Chronos-2', 'TabPFN-TS',
                                                                    'rff_rbf_bw1_d1024 ', 'rff_laplace_bw1_d1024 ']))].copy()
    same['learner x head'] = same.learner+' '+same['head'].str.replace('per-asset ', '').str.replace('panel + ', '')
    lh = [f'{l} {h}' for l in learners for h in ['C', 'A', 'FE', 'EMB'] if (same['learner x head'] == f'{l} {h}').any()]
    boxes.append(('Learner x head on the same six representations', 'New view, like for like: only the 6 representations '
                  'E258 used (4 TSFMs at their recommended H, RFF rbf / laplace bw1 D1024), so every box holds the same inputs.',
                  boxplot(same, 'learner x head', lh, 'Learner x head on E258\'s six representations', OUT/'E266_box_learner_head.png'),
                  'E266_box_learner_head.png'))
    rf = mod[(mod.kind == 'random features') & (mod.learner == 'ridge')].copy()
    rf['generator x width'] = rf.name.str.split(' ').str[0].str.replace(r'_bw\d', '', regex=True)
    gw = [f'{k}_d{d}' for k in ['rff_rbf', 'rff_laplace', 'rocket'] for d in W.WIDTHS]
    boxes.append(('RFF / ROCKET: payout by generator and width', 'New view. Ridge rows only; each box pools the two RFF bandwidth '
                  'multiples (1, 2) over the three heads (ROCKET has no bandwidth: 3 rows per box).',
                  boxplot(rf, 'generator x width', gw, 'RFF / ROCKET by generator x width (ridge, heads pooled)', OUT/'E266_box_width.png'),
                  'E266_box_width.png'))
    # H standardization from E206's per-asset ridge fits (4 TSFMs x 6 norms x C / A)
    nrows = []
    for (m, norm, d), cid in grid.items():
        if d in ('C', 'A'):
            s = R.daily_scores(pd.read_parquet(E206/'fits'/cid/'predictions.parquet'), base, common).loc[dates]
            nrows.append(dict(name=f'{TSFM_NAME[m]} {norm} · ridge {d}', group=TSFM_NAME[m], standardization=norm, head=HEAD[d],
                              learner='ridge', payout=float((.1*s['corr']+s.mmc).mean())))
    nr = pd.DataFrame(nrows); nr.to_csv(OUT/'E266_norm_rows.csv', index=False)
    norms = nr.groupby('standardization').payout.median().sort_values(ascending=False).index.tolist()
    box_norm = boxplot(nr, 'standardization', norms, 'Payout by H standardization (E206 per-asset ridge, 4 TSFMs x C / A)',
                       OUT/'E266_box_norm.png')
    for i, (_, _, frame, f) in enumerate(boxes):
        frame.to_csv(OUT/f.replace('.png', '.csv'))
    box_norm.to_csv(OUT/'E266_box_norm.csv')

    # ---- ensembles, full-window search
    best_single = t.name.iloc[0]
    erows, seen = [], []
    for s in [s for k in range(2, 11) for s, _ in full[k][:1]] + sorted({s for k in range(2, 11) for s, _ in full[k][:15]},
                                                                     key=lambda s: -EP[col[s]].mean())[:15]:
        if s in seen:
            continue
        seen.append(s); j = col[s]
        r = dict(ensemble=label(s), k=len(s), **stats(EP[j], EC[j], EM[j]),
                 **{'payout H1': EP.loc[h1_i, j].mean(), 'payout H2': EP.loc[h2_i, j].mean()})
        r['dpay vs best single'], r['t'] = newey_west((EP[j]-P[best_single]).to_numpy(), lag=20)
        erows.append(r)
    ens = pd.DataFrame(erows).sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    ens = pd.concat([ens, pd.DataFrame([dict(ensemble=f'[best standalone] {best_single}', k=1,
                                             **stats(P[best_single], C[best_single], Mm[best_single]),
                                             **{'payout H1': P.loc[h1_i, best_single].mean(), 'payout H2': P.loc[h2_i, best_single].mean()})])],
                    ignore_index=True)
    ens.to_csv(OUT/'E266_ensembles_full.csv', index=False)
    best_by_k = pd.DataFrame([dict(k=k, payout=full[k][0][1], best=label(full[k][0][0])) for k in range(1, 11)])
    best_by_k.to_csv(OUT/'E266_best_by_size.csv', index=False)

    # ---- honest check: chosen on H1, read on H2
    single_early = max(names, key=lambda k: P.loc[h1_i, k].mean())
    hrows = []
    for s in sorted({s for k in range(2, 11) for s, _ in early[k][:15]}, key=lambda s: -EP.loc[h1_i, col[s]].mean())[:5]:
        j = col[s]
        d, tt = newey_west((EP.loc[h2_i, j]-P.loc[h2_i, single_early]).to_numpy(), lag=20)
        d2, t2 = newey_west((EP.loc[h2_i, j]-asset_mean.loc[h2_i]).to_numpy(), lag=20)
        hrows.append(dict(ensemble=label(s), k=len(s), **{'payout H1 (chosen)': EP.loc[h1_i, j].mean(),
                     'payout H2': EP.loc[h2_i, j].mean(), 'sharpe.p H2': EP.loc[h2_i, j].mean()/EP.loc[h2_i, j].std(ddof=0),
                     'dpay H2 vs H1 single': d, 't': tt, 'dpay H2 vs asset mean': d2, 't ': t2}))
    for tag, k in [('[best standalone on H1]', single_early), ('[asset mean]', 'asset mean'),
                   ('[best standalone on H2, hindsight]', max(names, key=lambda k: P.loc[h2_i, k].mean()))]:
        hrows.append(dict(ensemble=f'{tag} {k}' if k != 'asset mean' else tag, k=1,
                          **{'payout H1 (chosen)': P.loc[h1_i, k].mean(), 'payout H2': P.loc[h2_i, k].mean(),
                             'sharpe.p H2': P.loc[h2_i, k].mean()/P.loc[h2_i, k].std(ddof=0)}))
    honest = pd.DataFrame(hrows); honest.to_csv(OUT/'E266_ensembles_chosen_h1_read_h2.csv', index=False)

    # ---- top 5 ensembles vs top 5 standalone
    top_e = sorted({s for k in range(2, 11) for s, _ in full[k][:15]}, key=lambda s: -EP[col[s]].mean())[:5]
    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
    shade_bears(ax, BEARS, dindex[0], dindex[-1])
    cmap = plt.get_cmap('Reds')
    for i, s in enumerate(top_e):
        j = col[s]
        ax.plot(dindex, EP[j].cumsum(), color=cmap(.9-.12*i), lw=2, label=f'E{i+1} (k={len(s)}) {EP[j].mean():.4f}')
    bmap = plt.get_cmap('Blues')
    for i, k in enumerate(order[:5]):
        ax.plot(dindex, P[k].cumsum(), color=bmap(.9-.12*i), lw=1.6, ls='--', label=f'{k} {P[k].mean():.4f}')
    ax.plot(dindex, asset_mean.cumsum(), color='k', lw=1.2, ls=':', label=f'asset mean {am_pay:.4f}')
    ax.axvline(dindex[half], color='grey', lw=.8, ls='-.'); ax.text(dindex[half], ax.get_ylim()[1]*.97, ' H2 starts', fontsize=8)
    ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.2)
    ax.set(title='Top 5 ensembles (solid red, chosen on the full window) vs top 5 standalone rows (dashed blue)',
           xlabel='Date', ylabel='Cumulative payout')
    fig.savefig(OUT/'E266_cumulative_top.png', dpi=140); plt.close(fig)
    key = pd.DataFrame([dict(id=f'E{i+1}', k=len(s), payout=EP[col[s]].mean(), members=label(s)) for i, s in enumerate(top_e)])

    # ---- page
    bear_txt = describe(BEARS, dindex[0], dindex[-1])
    e_cols = ['ensemble', 'k', 'corr', 'mmc', 'payout', 'sharpe.p', 'maxdd.p', 'bear p.sharpe', 'bear dd(pay)', 'calmar', 'burn(d)',
              'payout H1', 'payout H2', 'dpay vs best single', 't']
    h_cols = ['ensemble', 'k', 'payout H1 (chosen)', 'payout H2', 'sharpe.p H2', 'dpay H2 vs H1 single', 't', 'dpay H2 vs asset mean', 't ']
    css = ('body{font-family:sans-serif;margin:20px;font-size:11.5px}table{border-collapse:collapse;font-size:8.5px;margin-bottom:10px}'
           'td,th{border:1px solid #ccc;padding:2px 4px}th{background:#f2f2f2}img{width:100%;page-break-inside:avoid}'
           'h2{page-break-before:always;margin-top:4px}h2.first{page-break-before:avoid}')
    fmt5 = lambda v: f'{v:.5f}'
    sections = ''
    for i, (title, txt, frame, f) in enumerate(boxes):
        sections += f'<h2>{4+i}. {title}</h2><p>{txt}</p><img src="{f}">' + frame.to_html(float_format=fmt5)
    nb = 4+len(boxes)
    sections += (f'<h2>{nb}. Payout by H standardization</h2><p>E249\'s universe holds one standardization per TSFM (the recommended '
                 f'one), so this view reads E206\'s {len(nr)} per-asset ridge fits on the same sample and dates: 4 TSFMs x '
                 f'{nr.standardization.nunique()} standardizations x heads C / A. These rows are not in the table, heatmap or ensembles.</p>'
                 '<img src="E266_box_norm.png">' + box_norm.to_html(float_format=fmt5))
    html = (f'<html><head><meta charset="utf-8"><style>{css}</style></head><body>'
            '<h1>E249 — momentum3 representations: every model tried, and ensembles of up to 10 members</h1>'
            f'<p>Every model tried in E249 / E250 / E258 on the momentum3 dataset (33 own-history momentum bins), plus the {int((mi.kind == "sequence net").sum())} '
            'finished walk-forward sequence networks (E246 / E248 / E251) on the same data, scored on E206\'s '
            f'test window {dindex[0].date()}..{dindex[-1].date()} ({len(dates)} dates). Every row is on the same {len(g):,} '
            f'asset-dates (E206\'s common test universe). Nothing is refitted. H1 / H2 = the first {len(h1_days)} and last '
            f'{len(h2_days)} dates (H2 from {dindex[half].date()}).</p>'
            '<p><b>Representations.</b> TSFM rows (Timestral, t0, Chronos-2, TabPFN-TS, frozen): each asset\'s momentum3 history, '
            'H = the pre-head state at the recommended standardization (Chronos-2 / t0 rolling, Timestral robust, TabPFN-TS asset). '
            'RFF: random cosine features of the row\'s 33 bins (rbf / laplace, bandwidth multiple 1 or 2, D = 256 / 1024 / 4096; '
            '5-seed mean). ROCKET: random dilated causal kernels over the asset\'s trailing 256 rows (D = 256 / 1024 / 4096; 5-seed mean). '
            '<b>Learners.</b> ridge (E206 / E249 / E250) and, on 6 representations, LightGBM / TabNet / MLP tuned from scratch (E258). '
            '<b>Sequence networks</b> (E246 / E248 / E251): an LSTM or Transformer reading each asset\'s last 84 rows of the 33 bins, '
            'refitted walk-forward every 6 months (2025-01, 2025-07, 2026-01 cover this window), early stopping 150 / 15, trained on '
            'MSE, -CORR or -PAYOUT (name suffix), 3-seed rank average; per-asset = an independent block per asset, panel = one shared '
            'net with no asset part. <b>Not like for like:</b> every other row (and the asset mean) is fitted once on data up to '
            '2024-11-27, so the networks see up to 13 months of later labels; their edge over those rows is partly that freshness. '
            'The Transformer panel + FE / EMB (E259) and the 1000-epoch LSTMs (E260) are still running and '
            'are not in this report. '
            '<b>Heads.</b> per-asset C = one model per asset on the design-C concatenation over training assets; per-asset A = one '
            'model per asset on its own representation; panel + FE = one pooled model with asset fixed effects (within transform for '
            'ridge, a learned per-asset bias for the LSTM); '
            'panel + EMB = one pooled MLP with a learned asset embedding. References: the 33-bin momentum ridge and the per-asset '
            'historical mean of training labels.</p>'
            '<p>Payout = 0.1 CORR + proxy MMC (historical meta model) per date; sharpe.p = mean / population sd of daily payout; '
            'maxdd.p = deepest fall of cumulative payout; calmar = payout / maxdd.p; burn(d) = days with negative payout. '
            f'bear p.sharpe / bear dd(pay): the same on the {int(t.bear_n.iloc[0])} dates inside BTC-USD bear markets '
            f'(falls of at least {BEAR_DROP:.0%}, labelled ex post): {bear_txt}. Shaded on the cumulative plots. '
            'dpay / t: paired Newey-West (lag 20) daily-payout delta. Every row has the same n, so calmar and burn(d) compare.</p>'
            '<h2 class="first">1. Every model tried, by payout</h2>'
            + fmt_table(t, cols1)
            + '<h2>2. Cumulative payout of everything</h2><img src="E266_cumulative_all.png">'
            + '<h2>3. Daily-payout correlation between every model</h2><img src="E266_payout_correlation.png">'
            + sections
            + f'<h2>{nb+1}. Ensembles of up to 10 members</h2>'
            f'<p>Equal-weight average of per-date prediction ranks over any subset of the {n} rows. Exhaustive search is infeasible '
            f'(C({n},10) &asymp; 10<sup>13</sup>), so a beam search keeps the {beam} best blends of each size, extends each by every row, '
            'and keeps the best again, up to 10 members. The table holds the best blend of each size 2..10 and the 15 best overall, '
            'with the best standalone row as the last line; dpay / t vs that standalone. <b>These blends are chosen on the window '
            'they are scored on, so their payouts are upper bounds.</b></p>'
            + fmt_table(ens, e_cols)
            + '<p>Best payout by ensemble size (full-window search):</p>'
            + best_by_k.to_html(index=False, float_format=fmt5)
            + '<h3>Honest check: chosen on H1, read on H2</h3>'
            f'<p>The same beam search run on the {len(h1_days)} H1 dates only; its 5 best blends and the best standalone row on H1 '
            f'are then read on the {len(h2_days)} H2 dates, which played no part in the choice. dpay / t: paired NW20 on H2 vs the '
            'standalone chosen the same way, and vs the per-asset mean. The last line is the best standalone on H2 itself '
            '(hindsight, for scale). The momentum3 data has no clean forward window yet, so this split stands in for E262\'s.</p>'
            + fmt_table(honest, h_cols)
            + f'<h2>{nb+2}. Top 5 ensembles vs top 5 standalone rows</h2><img src="E266_cumulative_top.png">'
            + key.to_html(index=False, float_format=fmt5)
            + '<p>Historical comparison only: no live or investment-return claim. Pretrained TSFM checkpoints may overlap the history.</p>'
            + '</body></html>')
    page = OUT/'E249_rff_momentum3.html'; page.write_text(html)
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', 'lovelace', f'cd {REPO} && /home/danielco/miniconda3/bin/python3 -m src.analysis.html_pdf {page}'],
                       capture_output=True, text=True, timeout=900)
    (OUT/'E266_COMPLETE.json').write_text(json.dumps(dict(experiment='E266', rows=n, dates=len(dates), asset_dates=len(g), beam=beam,
                                          status='success' if r.returncode == 0 else 'pdf_failed', stderr=r.stderr[-2000:],
                                          seconds=time.time()-started, report=str(page.with_suffix('.pdf'))), indent=1))
    print('E266 done', round(time.time()-started), 'pdf', r.returncode, r.stderr[-500:], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--beam', type=int, default=100)
    a = ap.parse_args()
    main(a.workers, a.beam)
