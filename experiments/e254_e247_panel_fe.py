"""E254: E247 rerun with a pooled panel ridge + asset fixed effects instead of per-asset design-C ridges.

Same frozen E247 states, 8 H standardizations, rolling-window choice (63/126/252 for rolling, 126 otherwise),
splits, label wall and common training rows. One pooled ridge per (TSFM, standardization) on each row's OWN
standardized H, with an unpenalised asset fixed effect through the within transform (E249/E250 pooled_fe:
demean H and target by the asset's fit-row means; assets with >= 60 fit rows). alpha from logspace(-4,8,49)
and window on POOLED 2024 validation MSE; fresh final fit. Baseline: the same head on the 22 v2.0 features,
per-asset z-scored as in E247's feature ridge.

    python3 experiments/e254_e247_panel_fe.py fitloop [--order t0,chronos2,...]   # claim-based worker
    python3 experiments/e254_e247_panel_fe.py fit --model t0 --norm rolling
    python3 experiments/e254_e247_panel_fe.py score                               # tables, plots, ensembles, PDF
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e247_v20_tsfm_norms as M  # noqa: E402

E, N = M.E, M.N
ROOT = M.ROOT/'panel_fe'
TARGET = M.TARGET
ALPHAS = np.logspace(-4, 8, 49)          # E249 FE_ALPHAS
MIN_FIT = 60
FR = 'feature ridge'
FR_TAG = 'e254_feature_ridge_FE'


def tag(model, norm):
    return f'e254_{model}_{norm}_FE'


def groups(p):
    return pd.Series(np.arange(len(p))).groupby(p.ucid.to_numpy(), sort=True).indices


def panel_fe(z, y, grp, fit, query, alphas):
    """Pooled ridge on within-asset demeaned rows; asset effect = asset's fit-row label mean (unpenalised).
    Returns predictions (n, len(alphas)) on query rows of assets with >= MIN_FIT fit rows, and the asset count."""
    D = z.shape[1]; G = np.zeros((D, D)); r = np.zeros(D); effects = {}
    for asset, idx in grp.items():
        fi = idx[fit[idx]]
        if len(fi) < MIN_FIT:
            continue
        x = np.asarray(z[fi], np.float64); m = x.mean(0); yb = float(y[fi].mean())
        x -= m; G += x.T@x; r += x.T@(y[fi]-yb); effects[asset] = (m, yb)
    s, v = np.linalg.eigh(G); proj = v.T@r
    coefs = v@(proj[:, None]/(np.maximum(s, 0)[:, None]+np.asarray(alphas)[None, :]))
    out = np.full((len(y), len(alphas)), np.nan)
    for asset, (m, yb) in effects.items():
        vi = grp[asset][query[grp[asset]]]
        if len(vi):
            out[vi] = (np.asarray(z[vi], np.float64)-m)@coefs+yb
    return out, len(effects)


def feature_matrix(p, fit):
    """22 v2.0 features, z-scored per asset with its own fit-row mean / sd (E206.momentum_baseline convention)."""
    cols = [c for c in p if c.startswith('feature_')]
    x = p[cols].to_numpy(np.float64); out = np.full(x.shape, np.nan)
    for asset, idx in groups(p).items():
        fi = idx[fit[idx]]
        if len(fi) < 2:
            continue
        m = x[fi].mean(0); sd = x[fi].std(0); sd[sd < N.FLOOR] = 1
        out[idx] = (x[idx]-m)/sd
    return out


def solve(model, norm, p, common, grp):
    """Selection over windows and alphas on pooled validation MSE, then the fresh final fit."""
    y = p[TARGET].to_numpy(np.float64); yfin = np.isfinite(y)
    choices = []
    windows = (N.ROLLING if norm == 'rolling' else [126]) if model != FR else [None]
    for phase in ['selection', 'final']:
        fit_flag = common & p['train' if phase == 'selection' else 'final_fit'].to_numpy() & yfin
        for window in (windows if phase == 'selection' else [chosen['window']]):
            if model == FR:
                z = feature_matrix(p, fit_flag); valid = p.covered.to_numpy() & np.isfinite(z).all(1)
            else:
                z = M.normalized_in_memory(model, norm, phase, window); valid = np.isfinite(z).all(1)
            fit = fit_flag & valid
            yy = np.where(yfin, y, 0.)
            if phase == 'selection':
                query = p.validation.to_numpy() & valid
                pred, n_assets = panel_fe(z, yy, grp, fit, query, ALPHAS)
                q = np.flatnonzero(query & yfin & np.isfinite(pred[:, 0]))
                loss = ((pred[q]-y[q, None])**2).mean(0); j = int(np.argmin(loss))
                choices.append(dict(window=window, alpha=float(ALPHAS[j]), mse=float(loss[j]), boundary=bool(j in (0, len(ALPHAS)-1)),
                                    validation_rows=int(len(q)), fit_assets=n_assets))
            else:
                query = p.test.to_numpy() & valid
                pred, n_assets = panel_fe(z, yy, grp, fit, query, [chosen['alpha']])
                final = dict(fit_assets=n_assets, fit_rows=int(fit.sum()))
            del z
        if phase == 'selection':
            chosen = min(choices, key=lambda c: (c['mse'], c['window'] or 0))
    return pred[:, 0], dict(selection=choices, chosen=chosen, final=final)


def fit(model, norm):
    name = FR_TAG if model == FR else tag(model, norm); dest = ROOT/'fits'/name
    if (dest/'COMPLETE.json').exists() or (dest/'FAILED.json').exists():
        return
    if not M.claim(dest):
        print('SKIP claimed elsewhere', name, flush=True); return
    started = time.time()
    try:
        p = pd.read_parquet(M.ROOT/'panel.parquet'); common = np.load(M.SCR/'common_rows.npy')
        pred, record = solve(model, norm, p, common, groups(p))
        out = p.loc[p.test, ['row', 'symbol', 'ucid', 'date', TARGET, 'meta_model']].copy()
        out['prediction'] = pred[p.test.to_numpy()]
        E.parquet(dest/'predictions.parquet', out)
        E.save(dest/'COMPLETE.json', dict(model=model, norm=norm, **record, predictions=int(np.isfinite(out.prediction).sum()),
                                          seconds=time.time()-started, host=os.uname().nodename, time=time.time()))
        print('FIT COMPLETE', name, record['chosen'], f'{time.time()-started:.0f}s', flush=True)
    except Exception as error:
        E.save(dest/'FAILED.json', dict(error=str(error), traceback=traceback.format_exc(), time=time.time()))
        raise
    finally:
        (dest/'CLAIM.json').unlink(missing_ok=True)


def configs(order=None):
    out = [(FR, 'features')]
    for m in (order or N.MODELS):
        out += [(m, n) for n in M.NORMS]
    return out


def fit_loop(order):
    for m, n in configs(order):
        try:
            fit(m, n)
        except Exception as error:
            print('FIT FAILED', m, n, error, flush=True)
    print('FIT_LOOP_DONE', flush=True)


# ------------------------------------------------------------------------------------------------ scoring
def score():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import e253_e247_norm_ensembles as EN
    from src.analysis.btc_regimes import BEAR_DROP, bear_periods, bear_summary, describe, shade_bears
    from src.analysis.cross_target import newey_west
    from e150_finish_scoring import matrix_scores  # noqa: F401  (EN.score_all uses it)
    bears = bear_periods(); M.BEARS_CACHE = bears; EN.BEARS = bears
    todo = configs()
    names = {(m, n): (FR_TAG if m == FR else tag(m, n)) for m, n in todo}
    missing = [t for t in names.values() if not (ROOT/'fits'/t/'COMPLETE.json').exists()]
    assert not missing, missing
    preds = {k: pd.read_parquet(ROOT/'fits'/t/'predictions.parquet') for k, t in names.items()}
    base = preds[(FR, 'features')]
    common = set.intersection(*[set(f.loc[np.isfinite(f.prediction), 'row']) for f in preds.values()])
    streams = {k: M.daily_scores(f, base, common) for k, f in preds.items()}
    dates = sorted(set.intersection(*[set(s.index) for s in streams.values()]))
    pay = {k: (.1*s['corr']+s.mmc).loc[dates] for k, s in streams.items()}
    rows = []
    for k, s in streams.items():
        r = dict(model=k[0], standardization=k[1], **M.summarize(s.loc[dates]), **M.bear_stats(pay[k], bear_summary), n=len(dates))
        rec = json.loads((ROOT/'fits'/names[k]/'COMPLETE.json').read_text())
        r.update(alpha=rec['chosen']['alpha'], window=rec['chosen']['window'] or '', boundary=rec['chosen']['boundary'])
        if k != (FR, 'features'):
            r['dpay'], r['t'] = newey_west((pay[k]-pay[(FR, 'features')]).to_numpy(), lag=20)
        rows.append(r)
    table = pd.DataFrame(rows).sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    table.to_csv(ROOT/'E254_summary.csv', index=False)
    daily = pd.DataFrame({f'{m} | {n}': v for (m, n), v in pay.items()}); daily.index = pd.DatetimeIndex(daily.index)
    daily.to_csv(ROOT/'E254_daily_payout.csv', index_label='date')
    frc = f'{FR} | features'
    pivot = table[table.model.ne(FR)].pivot(index='standardization', columns='model', values='payout').reindex(M.NORMS)

    # per-asset (E247) vs panel FE, on the intersection of both common samples
    grid = json.loads((M.ROOT/'grid.json').read_text())
    pa = {(c['model'], c['standardization']): pd.read_parquet(M.ROOT/'fits'/c['id']/'predictions.parquet') for c in grid}
    pa[(FR, 'features')] = pd.read_parquet(M.ROOT/'momentum_baseline.parquet')
    inter = common.copy()
    for f in pa.values():
        inter &= set(f.loc[np.isfinite(f.prediction), 'row'])
    sp = {k: M.daily_scores(f, base, inter) for k, f in preds.items()}
    sa = {k: M.daily_scores(f, base, inter) for k, f in pa.items()}
    idates = sorted(set.intersection(*[set(s.index) for s in list(sp.values())+list(sa.values())]))
    comp = []
    for k in preds:
        pp = (.1*sp[k]['corr']+sp[k].mmc).loc[idates]; aa = (.1*sa[k]['corr']+sa[k].mmc).loc[idates]
        d, t = newey_west((pp-aa).to_numpy(), lag=20)
        comp.append(dict(model=k[0], standardization=k[1], per_asset=aa.mean(), panel_fe=pp.mean(), dpay=d, t=t,
                         corr_pa=sa[k]['corr'].loc[idates].mean(), corr_fe=sp[k]['corr'].loc[idates].mean(),
                         mmc_pa=sa[k].mmc.loc[idates].mean(), mmc_fe=sp[k].mmc.loc[idates].mean(),
                         rho_daily=float(np.corrcoef(pp, aa)[0, 1]), n=len(idates)))
    comp = pd.DataFrame(comp).sort_values('panel_fe', ascending=False).reset_index(drop=True)
    comp.to_csv(ROOT/'E254_panel_vs_per_asset.csv', index=False)
    n_inter = int(sum(len(g) for _, g in base[base.row.isin(inter)].groupby('date') if g.date.iloc[0] in set(idates)))

    colors = {'chronos2': 'tab:blue', 't0': 'tab:orange', 'timestral': 'tab:green', 'tabpfnts': 'tab:purple'}
    t0_, t1_ = daily.index[0], daily.index[-1]
    rec = {m: M.RECOMMENDED[m] for m in N.MODELS}
    # 1) cumulative by standardization, panel FE
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), layout='constrained', sharey=True)
    for ax, n in zip(axes.ravel(), M.NORMS):
        sub = table[table.standardization.eq(n)].sort_values('payout', ascending=False)
        for r in sub.itertuples():
            ax.plot(daily.index, daily[f'{r.model} | {n}'].cumsum(), color=colors[r.model], lw=2.2 if rec[r.model] == n else 1.3,
                    label=f'{r.model} {r.payout:.4f}'+(' (rec.)' if rec[r.model] == n else ''))
        ax.plot(daily.index, daily[frc].cumsum(), color='black', ls='--', lw=1.8, label=f'panel feature ridge {daily[frc].mean():.4f}')
        shade_bears(ax, bears, t0_, t1_)
        ax.set_title(n); ax.grid(alpha=.2); ax.legend(fontsize=7, loc='upper left'); ax.tick_params(axis='x', labelrotation=30, labelsize=7)
    fig.suptitle('E254 panel FE ridge: cumulative payout by H standardization, one line per TSFM (dashed = panel FE feature ridge; shaded = BTC-USD bear markets)')
    fig.savefig(ROOT/'E254_cumulative_by_norm.png', dpi=150); plt.close(fig)
    # 2) per-asset vs panel, by model
    fig, axes = plt.subplots(1, 5, figsize=(22, 5.5), layout='constrained', sharey=True)
    for ax, m in zip(axes, N.MODELS+[FR]):
        sub = comp[comp.model.eq(m)].set_index('standardization').reindex(M.NORMS if m != FR else ['features'])
        xx = np.arange(len(sub))
        ax.bar(xx-.2, sub.per_asset, .4, label='per-asset ridge (E247)', color='tab:gray')
        ax.bar(xx+.2, sub.panel_fe, .4, label='panel ridge + FE (E254)', color='tab:red')
        for i, r in enumerate(sub.itertuples()):
            ax.text(i+.2, max(r.panel_fe, 0)+.001, f't{r.t:+.1f}', ha='center', fontsize=7, rotation=90)
        ax.set_xticks(xx, sub.index, rotation=45, ha='right'); ax.set_title(m); ax.grid(alpha=.2, axis='y'); ax.axhline(0, color='k', lw=.6)
    axes[0].set_ylabel('Mean daily payout'); axes[0].legend(fontsize=8)
    fig.suptitle(f'Per-asset ridge vs panel ridge + FE, same {len(idates)} dates (label = NW20 t of panel minus per-asset)')
    fig.savefig(ROOT/'E254_panel_vs_per_asset.png', dpi=150); plt.close(fig)
    # 3) per-norm 4-TSFM average of payouts, and its correlation
    norm_avg = pd.DataFrame({n: daily[[f'{m} | {n}' for m in N.MODELS]].mean(axis=1) for n in M.NORMS})
    order = list(norm_avg.mean().sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
    for c, n in zip(plt.get_cmap('tab10')(np.arange(len(order))), order):
        ax.plot(norm_avg.index, norm_avg[n].cumsum(), color=c, lw=1.8, ls=':' if n in N.ROW_NORMS else '-', label=f'{n} {norm_avg[n].mean():.4f}')
    ax.plot(daily.index, daily[frc].cumsum(), color='black', ls='--', lw=2.2, label=f'panel feature ridge {daily[frc].mean():.4f}')
    shade_bears(ax, bears, t0_, t1_)
    ax.set(title='E254 panel FE: cumulative payout of the 4-TSFM average, by H standardization (dotted = per-row norms; shaded = BTC-USD bear markets)',
           xlabel='Date', ylabel='Cumulative payout score (0.1 CORR + proxy MMC)')
    ax.grid(alpha=.2); ax.legend(loc='upper left', fontsize=9)
    fig.savefig(ROOT/'E254_cumulative_norm_average.png', dpi=150); plt.close(fig)
    cm = norm_avg[order].assign(**{'panel feature ridge': daily[frc]}).corr(); cm.to_csv(ROOT/'E254_norm_average_correlation.csv')
    fig, ax = plt.subplots(figsize=(9, 7.5), layout='constrained')
    ax.imshow(cm.to_numpy(), vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(len(cm)), cm.columns, rotation=45, ha='right'); ax.set_yticks(range(len(cm)), cm.index)
    for i in range(len(cm)):
        for j in range(len(cm)):
            v = cm.iat[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=9, color='white' if abs(v) > .6 else 'black')
    ax.set_title('E254 panel FE: correlation of DAILY payouts (4-TSFM average per norm, panel feature ridge)')
    fig.savefig(ROOT/'E254_norm_average_correlation.png', dpi=150); plt.close(fig)

    # 4) E253's 511 rank blends on the 9 panel elements
    g = base[base.row.isin(common) & np.isfinite(base[TARGET]) & np.isfinite(base.meta_model)]
    g = g[['row', 'date', 'ucid', TARGET, 'meta_model']].sort_values(['date', 'ucid']).reset_index(drop=True)
    g = g[g.groupby('date').row.transform('size') >= 10].reset_index(drop=True)
    rk = lambda v: g.assign(_v=v).groupby('date')._v.rank(method='average', pct=True).to_numpy()
    ranks = {k: rk(f.set_index('row').prediction.reindex(g.row).to_numpy()) for k, f in preds.items()}
    el = {n: np.mean([ranks[(m, n)] for m in N.MODELS], axis=0) for n in M.NORMS}; el[FR] = ranks[(FR, 'features')]
    en = list(el); X = np.column_stack([el[n] for n in en])
    combos = [c for k in range(1, len(en)+1) for c in itertools.combinations(range(len(en)), k)]
    W = np.zeros((len(en), len(combos)))
    for j, c in enumerate(combos):
        W[list(c), j] = 1/len(c)
    corr, mmc = EN.score_all(g, X, W); bp = .1*corr+mmc
    bp.index = pd.DatetimeIndex(bp.index); corr.index = mmc.index = bp.index
    j_fr = combos.index((en.index(FR),))
    gate = float(np.abs(bp[j_fr]-daily[frc]).max()); assert gate < 1e-9, gate
    label = [' + '.join(en[i] for i in c) for c in combos]
    single = {en[c[0]]: j for j, c in enumerate(combos) if len(c) == 1}
    half = len(bp)//2; h1, h2 = bp.index[:half], bp.index[half:]
    er = []
    for j, c in enumerate(combos):
        r = dict(ensemble=label[j], k=len(c), **EN.stats(bp[j], corr[j], mmc[j]))
        r['dpay_fr'], r['t_fr'] = (np.nan, np.nan) if j == j_fr else newey_west((bp[j]-bp[j_fr]).to_numpy(), lag=20)
        best = max(c, key=lambda i: bp[single[en[i]]].mean()); r['best member'] = en[best]
        r['dpay_best'], r['t_best'] = (np.nan, np.nan) if len(c) == 1 else newey_west((bp[j]-bp[single[en[best]]]).to_numpy(), lag=20)
        r['pay_h1'], r['pay_h2'] = bp.loc[h1, j].mean(), bp.loc[h2, j].mean(); r['n'] = len(bp); r['col'] = j
        er.append(r)
    et = pd.DataFrame(er).sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    et.drop(columns='col').to_csv(ROOT/'E254_ensembles.csv', index=False)
    pick = et.sort_values('pay_h1', ascending=False).iloc[0]
    d2, t2 = newey_west((bp.loc[h2, pick.col]-bp.loc[h2, j_fr]).to_numpy(), lag=20)
    sel = pd.DataFrame([dict(pick=pick.ensemble, pay_h1=pick.pay_h1, pay_h2=pick.pay_h2,
                             h2_rank=f'{int((et.pay_h2 > pick.pay_h2).sum())+1} / {len(et)}', fr_h2=bp.loc[h2, j_fr].mean(), dpay_h2_vs_fr=d2, t=t2)])
    rho = float(et[['pay_h1', 'pay_h2']].rank().corr().iloc[0, 1])
    by_k = et.groupby('k').head(1).sort_values('k')
    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
    for c, r in zip(plt.get_cmap('viridis')(np.linspace(0, .9, len(by_k))), by_k.itertuples()):
        ax.plot(bp.index, bp[r.col].cumsum(), color=c, lw=1.6, label=f'k={r.k}: {r.ensemble}  {r.payout:.4f}')
    ax.plot(bp.index, bp[j_fr].cumsum(), color='black', ls='--', lw=2, label=f'panel feature ridge alone {bp[j_fr].mean():.4f}')
    shade_bears(ax, bears, t0_, t1_)
    ax.set(title='E254 panel FE: cumulative payout of the best rank blend of each size (shaded = BTC-USD bear markets)', xlabel='Date',
           ylabel='Cumulative payout score (0.1 CORR + proxy MMC)')
    ax.grid(alpha=.2); ax.legend(fontsize=7.5, loc='upper left')
    fig.savefig(ROOT/'E254_cumulative_best_by_size.png', dpi=150); plt.close(fig)

    # HTML section inlined by E247's report
    f5 = lambda x: f'{x:.5f}' if isinstance(x, float) and np.isfinite(x) else ('' if isinstance(x, float) else str(x))
    tab = lambda df, c: df[c].to_html(index=False, formatters={k: f5 for k in c}, na_rep='')
    cols = ['model', 'standardization', 'corr', 'mmc', 'payout', 'sharpe.p', 'bear p.sharpe', 'maxdd.p', 'bear dd(pay)', 'calmar',
            'burn(d)', 'dpay', 't', 'alpha', 'window', 'boundary', 'n']
    ecols = ['ensemble', 'k', 'corr', 'mmc', 'payout', 'sharpe.p', 'bear p.sharpe', 'maxdd.p', 'bear dd(pay)', 'calmar', 'burn(d)',
             'dpay_fr', 't_fr', 'best member', 'dpay_best', 't_best', 'n']
    n_better = int((comp.dpay > 0).sum()); n_t2 = int((comp.t >= 2).sum()); n_tm2 = int((comp.t <= -2).sum())
    html = ('<h1 style="page-break-before:always">E254 — everything above, on a pooled panel ridge with asset fixed effects</h1>'
            '<p>Same frozen states, standardizations, rolling-window choice, splits, label wall and training rows as E247; only the '
            'downstream head changes. Instead of one design-C ridge per asset, ONE pooled ridge per TSFM × standardization is fitted on '
            'each row\'s own standardized H (design C would hand every row of a date the same features), with an unpenalised asset fixed '
            'effect through the within transform: H and target are demeaned by the asset\'s training-row means, the pooled slope is shared, '
            'and each asset keeps its own intercept (assets with ≥ 60 training rows). alpha from 49 values in 1e-4..1e8 and the rolling '
            'window on POOLED 2024 validation MSE, then a fresh final fit. The baseline is the same head on the 22 v2.0 features '
            '(per-asset z-scored). '
            f'Every row is on the same {len(g):,} asset-dates / {len(dates)} dates where all 33 panel rows predict. dpay / t: paired NW20 '
            f'vs the panel feature ridge. boundary = alpha at the edge of the grid. Bear columns: {int(table.bear_n.iloc[0])} dates in '
            f'BTC-USD bear markets (≥ {BEAR_DROP:.0%} fall): {describe(bears, t0_, t1_)}.</p>'
            '<h2>Payout by standardization (panel FE)</h2>'+pivot.to_html(float_format=lambda v: f'{v:.5f}')
            + '<h2>All rows, by payout (panel FE)</h2>'+tab(table, cols)
            + '<img src="panel_fe/E254_cumulative_by_norm.png">'
            + '<h2>Panel FE vs per-asset ridge</h2>'
            f'<p>Each configuration under both heads, on the intersection of the two common samples ({len(idates)} dates). dpay / t: paired '
            f'NW20, panel minus per-asset; rho_daily: correlation of their daily payouts. Panel FE pays more in {n_better} of 33 '
            f'(t ≥ 2 in {n_t2}, t ≤ −2 in {n_tm2}).</p>'
            + comp.to_html(index=False, formatters={k: f5 for k in comp.columns}, na_rep='')
            + '<img src="panel_fe/E254_panel_vs_per_asset.png">'
            + '<h2>4-TSFM average by standardization (panel FE)</h2><p>Equal-weight average of the four TSFMs\' daily payouts per '
              'standardization, cumulated, and the correlation of those daily series.</p>'
            + '<img src="panel_fe/E254_cumulative_norm_average.png"><img style="width:70%" src="panel_fe/E254_norm_average_correlation.png">'
            + '<h2>Ensembles of the 9 panel elements (E253 protocol)</h2>'
            f'<p>Elements: per standardization, the per-date mean of the four TSFMs\' panel-FE prediction ranks; plus the panel feature '
            f'ridge. All 511 equal-weight rank blends; singleton feature ridge reproduces its row to {gate:.1e}. '
            f'{int(((et.k >= 2) & (et.dpay_best > 0)).sum())} of 502 multi-element blends pay more than their best member, '
            f'{int(((et.k >= 2) & (et.t_best >= 2)).sum())} at t ≥ 2; {int((et.t_fr >= 2).sum())} of 510 beat the panel feature ridge at t ≥ 2.</p>'
            + '<h3>Top 15</h3>'+tab(et.head(15), ecols)+'<h3>Best of each size</h3>'+tab(by_k, ecols)
            + '<h3>Singletons</h3>'+tab(et[et.k.eq(1)], ecols)
            + '<img src="panel_fe/E254_cumulative_best_by_size.png">'
            + f'<h3>Split half</h3><p>Chosen on the first {half} dates, read on the last {len(h2)}; Spearman of first- vs second-half '
              f'payout across the 511: {rho:.2f}.</p>'
            + sel.to_html(index=False, formatters={k: f5 for k in sel.columns})
            + '<p>Same caveats as E247/E253: historical test window already inspected; picking the best row or blend here is selection '
              'on it.</p>')
    (ROOT/'E254_section.html').write_text(html)
    E.save(ROOT/'COMPLETE.json', dict(experiment='E254', rows=len(table), dates=len(dates), common_rows=len(g), inter_dates=len(idates),
                                      inter_rows=n_inter, ensemble_gate=gate, spearman_h1_h2=rho, time=time.time()))
    pd.set_option('display.width', 250)
    print(table[cols].to_string(index=False)); print(comp.round(5).to_string(index=False))
    print(et[ecols[:13]].head(10).to_string(index=False)); print(by_k[ecols[:13]].to_string(index=False)); print(sel.to_string(index=False), 'rho', rho)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['fit', 'fitloop', 'score'])
    ap.add_argument('--model'); ap.add_argument('--norm', default='features')
    ap.add_argument('--order', default=','.join(N.MODELS))
    a = ap.parse_args()
    if a.command == 'fit':
        fit(a.model.replace('_', ' ') if a.model == 'feature_ridge' else a.model, a.norm)
    elif a.command == 'fitloop':
        fit_loop(a.order.split(','))
    else:
        score()
