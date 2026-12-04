"""E246 reports: performance comparison and training diagnostics (PDF).

    python3 experiments/e246_report.py perf    # E246_performance.pdf + all_model_window_rows.csv
    python3 experiments/e246_report.py diag    # E246_training_diagnostics.pdf
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from experiments import e246_lstm_walkforward as E  # noqa: E402
from src.analysis.btc_regimes import BEAR_DROP, bear_periods, bear_summary, describe, shade_bears  # noqa: E402
from src.prediction.metrics import per_period_bmc, per_period_corr  # noqa: E402

ROOT = E.ROOT
VARIANTS = [f'lstm_{m}_{l}' for m in E.MODES for l in E.LOSSES]
REFS = ['ridge_pooled_fe', 'ridge_asset', 'baseline']
LABEL = {'lstm_asset_mse': 'LSTM per-asset / MSE', 'lstm_asset_corr': 'LSTM per-asset / CORR',
         'lstm_asset_payout': 'LSTM per-asset / PAYOUT', 'lstm_panel_mse': 'LSTM panel / MSE',
         'lstm_panel_corr': 'LSTM panel / CORR', 'lstm_panel_payout': 'LSTM panel / PAYOUT',
         'ridge_pooled_fe': 'Ridge pooled FE (ref)', 'ridge_asset': 'Ridge per-asset (ref)',
         'baseline': 'Per-asset hist. mean (ref)'}
# E251: panel LSTM + EITHER asset fixed effects OR learnable asset embeddings, reported beside E246.
# `e251_lstm_panel_fe.py publish` symlinks its units and portfolios into this ROOT's fits/.
from experiments import e251_lstm_panel_fe as E251  # noqa: E402  (no patching at import)
VARIANTS += [E251.tag_of(l, a) for a in E251.REPORTED for l in E.LOSSES]
LABEL.update({E251.tag_of(l, a): f"LSTM panel+{'FE' if a == 'panelfe' else 'emb'} / {l.upper()}"
              for a in E251.REPORTED for l in E.LOSSES})
# Grouped cumulative-payout page: (group label, colour, tag prefix); loss shown by line style.
GROUPS = [('LSTM panel+FE', 'tab:blue', 'lstm_panelfe_'), ('LSTM panel+emb', 'tab:orange', 'lstm_panelemb_'),
          ('LSTM per-asset', 'tab:green', 'lstm_asset_')]
LOSS_STYLE = {'mse': '-', 'corr': '--', 'payout': '-.'}
_e246_units = E.units
E.units = lambda: _e246_units() + E251.units(E251.REPORTED)
# Overridable by a study that reuses this report (E248 does).
PERF_PDF, DIAG_PDF = 'E246_performance.pdf', 'E246_training_diagnostics.pdf'
PERF_TITLE = 'E246 - Walk-forward LSTM: MSE / CORR / PAYOUT x per-asset / panel'
DIAG_TITLE = 'E246 - training diagnostics'
COVER_NETWORK = [
    'Network: LSTM 60 hidden x 1 layer, sequence 84 (asset\'s last 84 covered rows), PyTorch-default init incl. head,',
    '  sigmoid output, input dropout 0.1, Adam lr 1e-3, no weight decay, fp32. Same network, three objectives.']


# ----------------------------------------------------------------------------- scoring
def nw_t(d, lag=20):
    d = np.asarray(d, float)
    d = d - d.mean()
    n = len(d)
    s = d @ d / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return np.sqrt(s / n)


def series(frame):
    """Per-date CORR, MMC and payout (rebuilt per period) for a prediction frame."""
    corr = per_period_corr(frame, 'prediction', 'target', 'date')
    mmc = per_period_bmc(frame.dropna(subset=['meta_model']), 'prediction', 'meta_model', 'target', 'date')
    idx = corr.index.intersection(mmc.index)
    return pd.DataFrame({'corr': corr.loc[idx], 'mmc': mmc.loc[idx], 'payout': 0.1 * corr.loc[idx] + mmc.loc[idx]})


def summary(s):
    pay = s['payout']
    cum = pay.cumsum()
    dd = float((cum.cummax() - cum).max())
    ccum = s['corr'].cumsum()
    return dict(corr=s['corr'].mean(), mmc=s['mmc'].mean(),
                corr_sharpe=s['corr'].mean() / s['corr'].std(ddof=0),
                corr_maxdd=float((ccum.cummax() - ccum).max()),
                payout=pay.mean(), payout_sharpe=pay.mean() / pay.std(ddof=0), payout_maxdd=dd,
                calmar=pay.mean() / dd if dd > 0 else np.nan, burn=int((pay < 0).sum()), n_dates=len(pay))


def load():
    z = np.load(ROOT / 'prepared.npz')
    keys = pd.read_parquet(ROOT / 'covered_keys.parquet')
    keys['target'] = z['y']
    keys['meta_model'] = z['meta']
    keys['fold'] = -1
    preds = {}
    seeds = {}
    for tag in VARIANTS:
        p = ROOT / 'fits' / tag / 'predictions.parquet'
        if p.exists():
            preds[tag] = pd.read_parquet(p).set_index('row')['prediction']
            seeds[tag] = pd.read_parquet(ROOT / 'fits' / tag / 'seed_predictions.parquet')
    for tag in ('ridge_pooled_fe', 'ridge_asset'):
        preds[tag] = pd.read_parquet(ROOT / 'refs' / f'{tag}.parquet').set_index('row')['prediction']
    univ = pd.read_parquet(ROOT / 'universe.parquet')
    base = keys.reset_index().rename(columns={'index': 'row'}).merge(
        univ[['ucid', 'date', 'baseline']], on=['ucid', 'date'])
    preds['baseline'] = base.set_index('row')['baseline']
    return keys, preds, seeds, univ


def fold_of_dates(dates):
    folds = json.loads((ROOT / 'folds.json').read_text())
    out = np.full(len(dates), -1)
    for f in folds:
        m = (dates >= pd.Timestamp(f['test'][0])) & (dates <= pd.Timestamp(f['test'][1]))
        out[np.asarray(m)] = f['fold']
    return out


def routed(univ, pred_by_key):
    """Covered model ranks placed into the baseline's rank slots; others keep baseline ranks."""
    test_dates = set(pred_by_key['date'].unique())
    u = univ[univ['date'].isin(test_dates)].copy()
    u = u.merge(pred_by_key, on=['ucid', 'date'], how='left')
    u['base_rank'] = u.groupby('date')['baseline'].rank(method='first', pct=True)
    out = u['base_rank'].to_numpy().copy()
    for _, idx in u.groupby('date').indices.items():
        sub = u.iloc[idx]
        m = sub['model'].notna().to_numpy()
        if not m.any():
            continue
        slots = np.sort(sub['base_rank'].to_numpy()[m])
        order = np.argsort(np.argsort(sub['model'].to_numpy()[m], kind='stable'), kind='stable')
        vals = out[idx]
        vals[np.flatnonzero(m)] = slots[order]
        out[idx] = vals
    u['prediction'] = out
    return u.rename(columns={E.TARGET: 'target', 'meta': 'meta_model'})


# ----------------------------------------------------------------------------- perf report
def perf():
    keys, preds, seeds, univ = load()
    missing = [v for v in VARIANTS if v not in preds]
    tags = [t for t in VARIANTS if t in preds] + REFS
    common = None
    for t in tags:
        idx = preds[t].dropna().index
        common = idx if common is None else common.intersection(idx)
    common = np.sort(common)
    base = keys.iloc[common].reset_index().rename(columns={'index': 'row'})
    base['fold'] = fold_of_dates(base['date'])
    assert (base['fold'] >= 0).all()
    bears = bear_periods()
    S, rows = {}, []
    for t in tags:
        fr = base.assign(prediction=preds[t].loc[common].to_numpy())
        S[t] = series(fr)
        rows.append(dict(tag=t, model=LABEL[t], **summary(S[t]), **bear_summary(S[t], bears)))
    table = pd.DataFrame(rows).sort_values('payout', ascending=False).reset_index(drop=True)
    for ref in ('ridge_pooled_fe', 'baseline'):
        d = [S[t]['payout'] - S[ref]['payout'] for t in table['tag']]
        table[f'dpay_vs_{ref}'] = [x.mean() for x in d]
        table[f't_vs_{ref}'] = [x.mean() / nw_t(x) if x.abs().sum() > 0 else np.nan for x in d]
    table.to_csv(ROOT / 'all_model_window_rows.csv', index=False)

    # per fold
    pf = []
    for t in tags:
        s = S[t].copy()
        s['fold'] = fold_of_dates(s.index)
        for f, g in s.groupby('fold'):
            pf.append(dict(tag=t, fold=f, corr=g['corr'].mean(), mmc=g['mmc'].mean(), payout=g['payout'].mean(), n=len(g)))
    pf = pd.DataFrame(pf)
    # per seed
    ps = []
    for t, fr in seeds.items():
        for sd, g in fr.groupby('seed'):
            p = g.set_index('row')['prediction'].reindex(common)
            m = p.notna().to_numpy()
            ss = series(base[m].assign(prediction=p.to_numpy()[m]))
            ps.append(dict(tag=t, seed=sd, **summary(ss)))
    ps = pd.DataFrame(ps)
    # routed full universe
    rt = []
    for t in tags:
        pk = base[['ucid', 'date']].assign(model=preds[t].loc[common].to_numpy())
        ru = routed(univ, pk)
        rt.append(dict(tag=t, model=LABEL[t], **summary(series(ru))))
    rt = pd.DataFrame(rt).sort_values('payout', ascending=False)
    # selected epochs
    ep = []
    for u in E.units():
        p = ROOT / 'fits' / u['name'] / 'DONE.json'
        if p.exists():
            dn = json.loads(p.read_text())
            ep.append(dict(tag=u.get('tag', f"lstm_{u['mode']}_{u['loss']}"), fold=u['fold'], seed=u['seed'],
                           best_epoch=dn['selection']['best_epoch'], epochs_run=dn['selection']['epochs_run'],
                           minutes=dn['seconds'] / 60))
    ep = pd.DataFrame(ep)

    pdf_path = ROOT / PERF_PDF
    with PdfPages(pdf_path) as pdf:
        folds = json.loads((ROOT / 'folds.json').read_text())
        text_page(pdf, PERF_TITLE, [
            'Data: crypto/v2.0-e205-ts-momentum3 (33 own-history TS momentum bins), covered rows only.',
            *COVER_NETWORK,
            'per-asset = independent parameter block per asset (>=80 selection-train rows), trained jointly in 4-date batches;',
            '  panel = one shared block. Seeds 0,1,2; portfolios average the per-date ranks of the 3 seeds.',
            '  panel+FE (E251) = the panel block plus a learnable per-asset logit bias (fixed effect); panel+emb (E251) = the',
            '  panel block fed an 8-dim learnable asset embedding at every step. Assets unseen in training get a zero slot.',
            'Walk-forward refit every 6 months, labels dated <= refit - 35 days, validation = last 126 eligible dates,',
            '  selection-train ends 35 days before validation. Early stop on the validation objective, then refit on',
            '  train+val for the selected epoch count.',
            *[f"  fold {f['fold']}: refit {f['refit']}  train {f['train'][0]}..{f['train'][1]}  val {f['val'][0]}..{f['val'][1]}  test {f['test'][0]}..{f['test'][1]} ({f['n_test_dates']} dates)" for f in folds],
            f'Common sample: {len(common):,} covered test rows on {base["date"].nunique()} dates where every row predicts '
            f'(per-asset models restrict it to assets with a model).',
            'PAYOUT = 0.1*CORR + MMC, rebuilt per date; MMC against the historical meta model. Payout is a score, not a return.',
            'References on the same folds: pooled ridge with unpenalised asset fixed effects (pooled FE), per-asset ridge',
            '  (both on the current row, alpha on validation CORR),',
            '  per-asset historical mean of resolved labels (also the routing fallback).',
            'PAYOUT loss: the MMC term exists only on meta dates (from 2024-05-07), so fold 0-1 training is CORR-dominated.',
            f'Missing variants (not finished): {missing or "none"}.',
            'Development-only: E205 selected these three formulas on dates overlapping the test window.'])
        tw0, tw1 = S[tags[0]].index.min(), S[tags[0]].index.max()
        nb = int(table['bear_n'].iloc[0])
        cols = ['model', 'corr', 'mmc', 'corr_sharpe', 'payout', 'payout_sharpe', 'payout_maxdd',
                'bear_payout_sharpe', 'bear_payout_maxdd', 'calmar', 'burn',
                'n_dates', 'dpay_vs_ridge_pooled_fe', 't_vs_ridge_pooled_fe', 'dpay_vs_baseline', 't_vs_baseline']
        table_page(pdf, 'Common covered sample, sorted by payout (dd and burn positive = worse; t = Newey-West lag 20)',
                   table[cols], ['model', 'CORR', 'MMC', 'c.sharpe', 'payout', 'p.sharpe', 'dd(pay)',
                                 'bear p.sharpe', 'bear dd(pay)', 'calmar',
                                 'burn(d)', 'n', 'dpay vs ridge FE', 't', 'dpay vs base', 't'],
                   note='bear p.sharpe / bear dd(pay): payout sharpe and max drawdown of the cumulative payout on the '
                        f'{nb} test dates inside BTC-USD bear markets\n(peak-to-trough falls of >= {BEAR_DROP:.0%} in the '
                        'BTC close; dates are prediction dates; labels are ex post). Periods in the test window:\n' +
                        describe(bears, tw0, tw1))
        fig, ax = plt.subplots(figsize=(11.7, 7))
        for t in table['tag']:
            ls = '--' if t in REFS else '-'
            ax.plot(S[t].index, S[t]['payout'].cumsum(), ls, lw=1.6 if t not in REFS else 1.2, label=LABEL[t])
        for f in folds[1:]:
            ax.axvline(pd.Timestamp(f['refit']), color='grey', lw=0.6, ls=':')
        shade_bears(ax, bears, tw0, tw1)
        ax.set_xlim(tw0, tw1)
        ax.set_title('Cumulative payout, common covered sample (dotted lines = refits; shaded = BTC-USD bear markets)')
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)
        pdf.savefig(fig)
        plt.close(fig)
        # Same curves, coloured by model group (loss = line style); plain panel LSTM left out by request.
        for losses, note in (({'mse', 'corr', 'payout'}, 'solid MSE, dashed CORR, dash-dot PAYOUT'),
                             ({'corr', 'payout'}, 'dashed CORR, dash-dot PAYOUT; MSE-trained LSTMs omitted')):
            grouped = [(g, c, [t for t in table['tag'] if t.startswith(p) and t.rsplit('_', 1)[1] in losses])
                       for g, c, p in GROUPS]
            if sum(bool(m) for _, _, m in grouped) > 1:
                fig, ax = plt.subplots(figsize=(11.7, 7))
                for g, c, members in grouped:
                    for t in members:
                        loss = t.rsplit('_', 1)[1]
                        ax.plot(S[t].index, S[t]['payout'].cumsum(), color=c, ls=LOSS_STYLE[loss], lw=1.6,
                                label=f'{g} / {loss.upper()}')
                for t, c in zip(REFS, ('k', 'grey', 'tab:brown')):
                    if t in S:
                        ax.plot(S[t].index, S[t]['payout'].cumsum(), color=c, ls=(0, (1, 1.5)), lw=1.1, label=LABEL[t])
                for f in folds[1:]:
                    ax.axvline(pd.Timestamp(f['refit']), color='grey', lw=0.6, ls=':')
                shade_bears(ax, bears, tw0, tw1)
                ax.set_xlim(tw0, tw1)
                ax.set_title('Cumulative payout by model group (colour = group, line style = loss: ' + note +
                             ';\ndotted = references; shaded = BTC-USD bear markets; plain panel LSTM omitted)',
                             fontsize=10)
                ax.legend(fontsize=8, ncol=2)
                ax.grid(alpha=0.3)
                pdf.savefig(fig)
                plt.close(fig)
        # Correlations of the models on the no-MSE grouped page (and the references).
        noms = [t for _, _, p in GROUPS for t in table['tag'] if t.startswith(p) and not t.endswith('_mse')]
        if len(noms) > 1:
            cset = noms + [t for t in REFS if t in S]
            names = [LABEL[t] for t in cset]
            cpay = pd.DataFrame({LABEL[t]: S[t]['payout'] for t in cset}).corr()
            rk = base[['date']].assign(**{f'c{i}': preds[t].loc[common].to_numpy() for i, t in enumerate(cset)})
            rk = rk.groupby('date').rank(pct=True).assign(date=base['date'])
            cpred = pd.DataFrame(np.eye(len(cset)), index=names, columns=names)
            for i, j in itertools.combinations(range(len(cset)), 2):
                v = rk.groupby('date')[[f'c{i}', f'c{j}']].corr().xs(f'c{i}', level=1)[f'c{j}'].mean()
                cpred.iat[i, j] = cpred.iat[j, i] = v
            cpay.to_csv(ROOT / 'no_mse_payout_corr.csv')
            cpred.to_csv(ROOT / 'no_mse_prediction_rank_corr.csv')
            fig, axs = plt.subplots(1, 2, figsize=(16.5, 8.3), constrained_layout=True)
            for ax, M, ttl in ((axs[0], cpay, 'Correlation of daily payout'),
                               (axs[1], cpred, 'Mean within-date rank correlation of predictions')):
                im = ax.imshow(M.to_numpy(float), cmap='RdBu_r', vmin=-1, vmax=1)
                ax.set_xticks(range(len(M)))
                ax.set_xticklabels(M.columns, rotation=45, ha='right', fontsize=8)
                ax.set_yticks(range(len(M)))
                ax.set_yticklabels(M.index if ax is axs[0] else [], fontsize=8)
                for i in range(len(M)):
                    for j in range(len(M)):
                        ax.text(j, i, f'{M.iat[i, j]:.2f}', ha='center', va='center', fontsize=8)
                ax.set_title(ttl, fontsize=10)
            fig.colorbar(im, ax=axs, shrink=0.7)
            fig.suptitle('Models on the grouped plot without MSE-trained LSTMs, plus references (common covered sample, '
                         f'{len(S[cset[0]])} dates)')
            pdf.savefig(fig)
            plt.close(fig)
            print('payout corr\n', cpay.round(2).to_string(), '\nprediction rank corr\n', cpred.round(2).to_string())
        pv = pf.pivot(index='tag', columns='fold', values='payout').reindex(table['tag'])
        pv.index = [LABEL[t] for t in pv.index]
        pc = pf.pivot(index='tag', columns='fold', values='corr').reindex(table['tag'])
        pc.index = pv.index
        both = pd.concat({'payout': pv, 'CORR': pc}, axis=1)
        both.columns = [f'{a} f{b}' for a, b in both.columns]
        table_page(pdf, 'Per-fold mean payout and CORR (each fold = one 6-month test block)', both.reset_index(),
                   ['model'] + list(both.columns))
        if len(ps):
            agg = ps.groupby('tag').agg(corr_mean=('corr', 'mean'), corr_sd=('corr', 'std'),
                                        payout_mean=('payout', 'mean'), payout_sd=('payout', 'std'),
                                        payout_min=('payout', 'min'), payout_max=('payout', 'max')).reset_index()
            agg = agg.merge(table[['tag', 'payout']].rename(columns={'payout': 'ensemble_payout'}), on='tag')
            agg['model'] = agg['tag'].map(LABEL)
            agg = agg.sort_values('ensemble_payout', ascending=False)
            table_page(pdf, 'Seed spread: each seed scored alone on the common sample vs the 3-seed rank average',
                       agg[['model', 'corr_mean', 'corr_sd', 'payout_mean', 'payout_sd', 'payout_min', 'payout_max',
                            'ensemble_payout']],
                       ['model', 'CORR mean', 'CORR sd', 'payout mean', 'payout sd', 'payout min', 'payout max',
                        'payout (ensemble)'])
        table_page(pdf, 'Routed full universe: model ranks placed into the baseline\'s rank slots of its covered '
                        'assets; every other asset keeps its baseline rank',
                   rt[['model', 'corr', 'mmc', 'payout', 'payout_sharpe', 'payout_maxdd', 'calmar', 'burn', 'n_dates']],
                   ['model', 'CORR', 'MMC', 'payout', 'p.sharpe', 'dd(pay)', 'calmar', 'burn(d)', 'n'])
        if len(ep):
            e2 = ep.groupby(['tag', 'fold']).agg(best=('best_epoch', lambda x: ','.join(map(str, x))),
                                                 run=('epochs_run', lambda x: ','.join(map(str, x))),
                                                 minutes=('minutes', 'sum')).reset_index()
            e2['model'] = e2['tag'].map(LABEL)
            table_page(pdf, 'Selected epochs per fold (seeds 0,1,2): best validation epoch / epochs run; '
                            'best 0 = the untrained network was kept',
                       e2[['model', 'fold', 'best', 'run', 'minutes']], ['model', 'fold', 'best epochs', 'epochs run',
                                                                          'GPU minutes'])
        corr = pd.DataFrame({LABEL[t]: S[t]['payout'] for t in table['tag']}).corr()
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        im = ax.imshow(corr.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)))
        ax.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(len(corr)))
        ax.set_yticklabels(corr.index, fontsize=8)
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=7)
        fig.colorbar(im)
        ax.set_title('Correlation of daily payout, common sample')
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(table[cols].to_string(index=False, float_format=lambda x: f'{x:.5f}'))
    print('wrote', pdf_path)


def text_page(pdf, title, lines):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(0.04, 0.95, title, fontsize=15, weight='bold', va='top')
    fig.text(0.04, 0.89, '\n'.join(lines), fontsize=9, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)


def table_page(pdf, title, frame, headers, note=None):
    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    ax.axis('off')
    fmt = lambda v: (f'{v:.5f}' if isinstance(v, (float, np.floating)) and abs(v) < 10 else
                     (f'{v:.1f}' if isinstance(v, (float, np.floating)) else str(v)))
    cells = [[fmt(v) for v in r] for r in frame.itertuples(index=False)]
    tb = ax.table(cellText=cells, colLabels=headers, loc='upper center', cellLoc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.5)
    tb.scale(1, 1.4)
    tb.auto_set_column_width(col=list(range(len(headers))))
    ax.set_title(title, fontsize=11, loc='left')
    if note:
        fig.text(0.06, 0.06, note, fontsize=8, va='bottom')
    pdf.savefig(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------- diag report
def logs(name, phase):
    p = ROOT / 'fits' / name / f'log_{phase}.json'
    return json.loads(p.read_text()) if p.exists() else None


def curve(snaps, *path):
    out = []
    for s in snaps:
        v = s
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
            if v is None:
                break
        out.append(np.nan if v is None else v)
    return np.array(out, float)


def run_panel(pdf, tag, fold, seed, ridge_corr):
    name = f"{tag.replace('lstm_', '')}_f{fold}_s{seed}"
    sel, ref = logs(name, 'select'), logs(name, 'refit')
    if sel is None:
        return
    sn = sel['snapshots']
    ep = curve(sn, 'epoch')
    dn = json.loads((ROOT / 'fits' / name / 'DONE.json').read_text())
    best = dn['selection']['best_epoch']
    loss = tag.split('_')[-1]
    fig, axs = plt.subplots(3, 4, figsize=(16.5, 11.7))
    fig.suptitle(f'{LABEL[tag]} - fold {fold} (refit {dn["fold"]["refit"]}), seed {seed}: selection phase '
                 f'(best epoch {best}, dashed) and refit phase (bottom right)', fontsize=12)
    a = axs[0, 0]
    for k, c in (('train', 'C0'), ('val', 'C1'), ('test', 'C2')):
        a.plot(ep, curve(sn, k, 'objective'), c, label=k)
    a.plot(ep, curve(sn, 'running_loss'), 'C0', lw=0.6, alpha=0.6, label='train (running)')
    a.set_title(f'1a objective ({loss}); lower is better')
    a.legend(fontsize=7)
    a = axs[0, 1]
    for k, c in (('train', 'C0'), ('val', 'C1'), ('test', 'C2')):
        a.plot(ep, 100 * curve(sn, k, 'fit_beyond_mean'), c, label=k)
    a.axhline(0, color='k', lw=0.5)
    a.set_title('1b fit beyond the training mean, % (1 - MSE / mean-only MSE)')
    a.legend(fontsize=7)
    a = axs[0, 2]
    tr = curve(sn, 'metric', 'train_corr')
    m = ~np.isnan(tr)
    a.plot(ep[m], tr[m], 'C0o-', ms=2, label='train CORR')
    a.plot(ep, curve(sn, 'metric', 'val_corr'), 'C1', label='val CORR')
    a.plot(ep, curve(sn, 'metric', 'test_corr'), 'C2', label='test CORR')
    if ridge_corr is not None:
        a.axhline(ridge_corr, color='C2', ls=':', lw=1, label='pooled FE ridge test CORR')
    a.axhline(0, color='k', lw=0.5)
    a.set_title('2 numerai CORR')
    a.legend(fontsize=7)
    a = axs[0, 3]
    for k, c in (('val', 'C1'), ('test', 'C2')):
        v = curve(sn, 'metric', f'{k}_mmc')
        if np.isfinite(v).any():
            a.plot(ep, v, c, label=f'{k} MMC')
            a.plot(ep, curve(sn, 'metric', f'{k}_payout'), c, ls='--', lw=0.8, label=f'{k} payout')
    a.axhline(0, color='k', lw=0.5)
    a.set_title('2 MMC and payout (where the meta model covers the set)')
    a.legend(fontsize=7)
    a = axs[1, 0]
    a.semilogy(ep, curve(sn, 'gradients', 'total'), 'k')
    a.set_title('3a gradient norm on the fixed 4-date probe batch\n(no penalty term: no weight decay, no clipping)')
    a = axs[1, 1]
    groups = list(sn[0]['gradients']['groups'])
    for g in groups:
        a.semilogy(ep, curve(sn, 'gradients', 'groups', g), label=g, lw=1)
    a.set_title('3b gradient norm per gate / block')
    a.legend(fontsize=6, ncol=2)
    a = axs[1, 2]
    for g in groups:
        a.semilogy(ep, curve(sn, 'weights', g), label=g, lw=1)
    a.set_title(f'5 weight norms (lr constant {E.LR:g})')
    a.legend(fontsize=6, ncol=2)
    a = axs[1, 3]
    picks = sorted(set([0, 1, min(5, int(ep[-1])), best, int(ep[-1])]))
    for e in picks:
        bp = sn[int(e)]['predictions']['bin_profile']
        ks = sorted(bp, key=float)
        a.plot([float(k) for k in ks], [bp[k] for k in ks], 'o-', ms=3, label=f'epoch {e}')
    a.axhline(0.5, color='k', lw=0.5)
    a.set_title('4a test: mean within-day percentile by target bin')
    a.set_xlabel('target')
    a.legend(fontsize=7)
    a = axs[2, 0]
    a.semilogy(ep, curve(sn, 'predictions', 'spread'), 'C2', label='within-day sd (median)')
    a.semilogy(ep, curve(sn, 'predictions', 'float_spacing'), 'k:', label='float64 spacing')
    a.set_title('4b test prediction spread')
    a.legend(fontsize=7)
    a = axs[2, 1]
    st = curve(sn, 'predictions', 'stocks')
    a.plot(ep, curve(sn, 'predictions', 'distinct') / st, 'C2', label='distinct share')
    a.plot(ep, curve(sn, 'predictions', 'movement'), 'C3', label='rank movement vs prev epoch')
    a.set_ylim(-0.02, 1.05)
    a.set_title('4c resolution and movement (test)')
    a.legend(fontsize=7)
    for k, a in enumerate(axs.flat[:11]):
        if a.has_data() and k != 7:  # 4a's x axis is the target value, not epochs
            a.axvline(best, color='grey', ls='--', lw=0.8)
            a.set_xlabel('epoch', fontsize=7)
            a.tick_params(labelsize=7)
    a = axs[2, 2]
    if ref and ref['snapshots']:
        rs = ref['snapshots']
        re_ = curve(rs, 'epoch')
        a.plot(re_, curve(rs, 'train', 'objective'), 'C0', label='refit train objective')
        a.plot(re_, curve(rs, 'test', 'objective'), 'C2', label='refit test objective')
        a2 = a.twinx()
        a2.plot(re_, curve(rs, 'metric', 'test_corr'), 'C2', ls='--', label='refit test CORR')
        tr2 = curve(rs, 'metric', 'train_corr')
        mm = ~np.isnan(tr2)
        a2.plot(re_[mm], tr2[mm], 'C0o--', ms=2, label='refit train CORR')
        a2.tick_params(labelsize=7)
        a.legend(fontsize=6, loc='upper left')
        a2.legend(fontsize=6, loc='lower right')
        a.set_title(f'refit on train+val for {best} epochs')
    a = axs[2, 3]
    if ref and ref['snapshots']:
        a.semilogy(curve(ref['snapshots'], 'epoch'), curve(ref['snapshots'], 'gradients', 'total'), 'k')
        a.set_title('refit: gradient norm on probe batch')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig)
    plt.close(fig)


def diag():
    folds = json.loads((ROOT / 'folds.json').read_text())
    z = np.load(ROOT / 'prepared.npz')
    keys = pd.read_parquet(ROOT / 'covered_keys.parquet')
    keys['target'] = z['y']
    rp = pd.read_parquet(ROOT / 'refs' / 'ridge_pooled_fe.parquet')
    ridge = {}
    for f, g in rp.groupby('fold'):
        fr = keys.iloc[g['row'].to_numpy()].assign(prediction=g['prediction'].to_numpy())
        ridge[f] = float(per_period_corr(fr, 'prediction', 'target', 'date').mean())
    pdf_path = ROOT / DIAG_PDF
    summary_rows = []
    with PdfPages(pdf_path) as pdf:
        text_page(pdf, DIAG_TITLE, [
            'One page of walk-forward procedure plots per variant, then full panels for three folds (seed 0):',
            'the first fold, the median fold and the worst fold by final test CORR minus the pooled FE ridge.',
            '',
            'Selection phase: trained on selection-train, early-stopped on the validation objective (patience 15).',
            '  Every epoch: objective and MSE on train / val / test, numerai CORR (train every 5th epoch), MMC and',
            '  payout where the meta model covers the set, gradient norm on a fixed 4-date probe batch (total and',
            '  per parameter group: LSTM gates of W_ih / W_hh, biases, head; Transformer blocks), weight norms, test prediction dynamics.',
            'Refit phase: fresh init, train + val, exactly the selected epoch count; train / test curves.',
            'Test is the scored block: nothing is selected on it, so its curves are clean diagnostics.',
            'Optimiser: Adam lr 1e-3 constant, no weight decay, no clipping, so the penalty term is 0.',
            '',
            'Pooled FE ridge test CORR per fold (P1 baseline): ' + ', '.join(f'f{k} {v:.4f}' for k, v in ridge.items())])
        for tag in VARIANTS:
            short = tag.replace('lstm_', '')
            runs = {}
            for f in range(len(folds)):
                for s in E.SEEDS:
                    lg = logs(f'{short}_f{f}_s{s}', 'select')
                    dp = ROOT / 'fits' / f'{short}_f{f}_s{s}' / 'DONE.json'
                    if lg and dp.exists():
                        runs[(f, s)] = (lg, json.loads(dp.read_text()))
            if not runs:
                continue
            fig, axs = plt.subplots(2, 2, figsize=(16.5, 11.7))
            fig.suptitle(f'{LABEL[tag]} - walk-forward procedure ({len(runs)} of {len(folds) * len(E.SEEDS)} units)')
            # P1 heatmap seed 0
            maxe = max(len(v[0]['snapshots']) for v in runs.values())
            H = np.full((len(folds), maxe), np.nan)
            for f in range(len(folds)):
                if (f, 0) in runs:
                    c = curve(runs[(f, 0)][0]['snapshots'], 'metric', 'test_corr') - ridge.get(f, np.nan)
                    H[f, :len(c)] = c
            a = axs[0, 0]
            lim = np.nanmax(np.abs(H)) if np.isfinite(H).any() else 0.1
            im = a.imshow(H, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim, interpolation='nearest')
            for f in range(len(folds)):
                if (f, 0) in runs:
                    a.plot(runs[(f, 0)][1]['selection']['best_epoch'], f, 'k*', ms=10)
            a.set_yticks(range(len(folds)))
            a.set_yticklabels([f"f{f['fold']} {f['test'][0][:7]}" for f in folds])
            a.set_xlabel('epoch')
            a.set_title('P1 test CORR minus pooled FE ridge test CORR (seed 0, selection model); * = selected epoch')
            fig.colorbar(im, ax=a)
            # P2 best epochs
            a = axs[0, 1]
            for (f, s), (lg, dn) in runs.items():
                a.plot(dn['selection']['best_epoch'], f + 0.15 * (s - 1), 'o', color=f'C{s}',
                       label=f'seed {s}' if f == 0 else None)
                a.plot(dn['selection']['epochs_run'], f + 0.15 * (s - 1), '|', color=f'C{s}', ms=10)
            a.set_yticks(range(len(folds)))
            a.set_xlabel('epoch')
            a.set_title('P2 selected epoch (o) and last epoch run (|) per fold and seed')
            a.legend(fontsize=7)
            # P4 gradient envelope
            a = axs[1, 0]
            G = np.full((len(runs), maxe), np.nan)
            for i, (lg, dn) in enumerate(runs.values()):
                g = curve(lg['snapshots'], 'gradients', 'total')
                G[i, :len(g)] = g
            a.fill_between(np.arange(maxe), np.nanmin(G, 0), np.nanmax(G, 0), alpha=0.3)
            a.semilogy(np.arange(maxe), np.nanmedian(G, 0), 'k')
            a.set_xlabel('epoch')
            a.set_title('P4 gradient norm across folds and seeds: median and min-max')
            # validation objective curves
            a = axs[1, 1]
            for (f, s), (lg, dn) in runs.items():
                v = np.array(dn['selection']['val_curve'])
                a.plot(v - v[0], color=f'C{f}', lw=0.8, alpha=0.8, label=f'fold {f}' if s == 0 else None)
            a.axhline(0, color='k', lw=0.5)
            a.set_xlabel('epoch')
            a.set_title('validation objective minus its epoch-0 value (below 0 = improved on the untrained net)')
            a.legend(fontsize=7)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            pdf.savefig(fig)
            plt.close(fig)
            # per-fold table + choose folds
            rows = []
            for f in range(len(folds)):
                for s in E.SEEDS:
                    if (f, s) not in runs:
                        continue
                    lg, dn = runs[(f, s)]
                    sn = lg['snapshots']
                    b = dn['selection']['best_epoch']
                    rl = logs(f'{short}_f{f}_s{s}', 'refit')
                    final = rl['snapshots'][-1]['metric'].get('test_corr', np.nan) if rl and rl['snapshots'] else np.nan
                    rows.append(dict(model=LABEL[tag], fold=f, seed=s, test_dates=f"{folds[f]['test'][0]}..{folds[f]['test'][1]}",
                                     best_epoch=b, epochs_run=dn['selection']['epochs_run'],
                                     sel_test_corr_at_best=sn[b]['metric'].get('test_corr', np.nan),
                                     final_test_corr=final, ridge_corr=ridge.get(f, np.nan),
                                     gap=final - ridge.get(f, np.nan),
                                     test_mmc=(rl['snapshots'][-1]['metric'].get('test_mmc', np.nan) if rl and rl['snapshots'] else np.nan)))
            rows = pd.DataFrame(rows)
            summary_rows.append(rows)
            table_page(pdf, f'{LABEL[tag]}: per fold and seed (final = refit model on the test block)',
                       rows.drop(columns=['model']),
                       ['fold', 'seed', 'test dates', 'best ep', 'epochs run', 'sel. test CORR @best',
                        'final test CORR', 'ridge CORR', 'gap', 'final test MMC'])
            s0 = rows[rows['seed'] == 0].sort_values('gap')
            if len(s0):
                pick = []
                for f in [int(rows['fold'].min()), int(s0.iloc[len(s0) // 2]['fold']), int(s0.iloc[0]['fold'])]:
                    if f not in pick:
                        pick.append(f)
                for f in pick:
                    run_panel(pdf, tag, f, 0, ridge.get(f))
        if summary_rows:
            allr = pd.concat(summary_rows)
            allr.to_csv(ROOT / 'diagnostics_fold_table.csv', index=False)
    print('wrote', pdf_path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['perf', 'diag'])
    a = ap.parse_args()
    dict(perf=perf, diag=diag)[a.command]()
