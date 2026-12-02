"""E245: E206 per-asset design-C ridge on the four frozen TSFM states, standardized per row.

New H standardizations (src.analysis.tsfm_momentum_study.ROW_NORMS):
  dim         each (asset, t) row minus its own mean over the q hidden dims, divided by its own sd
  dim_center  each row minus its own mean over the q hidden dims (no scaling)

Everything else is E206 unchanged: the same collected H_rows, common training rows, design C
vocabulary / concatenation kernel, 33-alpha per-asset dual ridge selected on 2024 validation MSE,
fresh final fit, and E206's common test universe (40,652 rows, 297 dates). Reads E206 artifacts
read-only; writes only under ROOT and SCR below.

    python3 experiments/e245_dim_norm.py fit --model chronos2 --norm dim
    python3 experiments/e245_dim_norm.py score --wait     # waits for all 8 fits, then reports
"""
import os
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]
os.environ.setdefault('E206_SCOPE_ID', 'e245')          # names tags e245_..., read at call time
import argparse
import json
import subprocess
import time
import traceback
import numpy as np
import pandas as pd

import e206_momentum3_tsfm as E
from src.analysis import tsfm_momentum_study as N

ROOT = REPO/'results/reports/crypto/e245_dim_norm'
SCR = Path('/scratch/danielco/e245_dim_norm')
SRC_ROOT, SRC_SCR = E.ROOT, E.SCR                       # E206, read only
TARGET = E.TARGET
NORMS = N.ROW_NORMS
DESIGN = 'C'


def link_inputs():
    SCR.mkdir(parents=True, exist_ok=True)
    for name in ['embeddings', 'common_rows.npy']:
        link = SCR/name
        if not link.exists():
            link.symlink_to(SRC_SCR/name)
        assert link.resolve() == (SRC_SCR/name).resolve(), link


def normalized(model, norm, phase, window):
    """Row norms need no fit rows, so one array serves both phases."""
    assert norm in NORMS, norm
    directory = SCR/'normalizations'/model/norm
    path = directory/'H.npy'
    if path.exists():
        return np.load(path, mmap_mode='r')
    p = pd.read_parquet(SRC_ROOT/'panel.parquet')
    h = np.load(SRC_SCR/'embeddings'/model/'H_rows.npy', mmap_mode='r')
    valid = np.load(SRC_SCR/'embeddings'/model/'valid_rows.npy') & p.covered.to_numpy()
    z, refs = N.normalize(h, p.ucid.to_numpy(), p.date.to_numpy(), valid, np.zeros(len(p), bool), norm)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory/'H.tmp.npy', 'wb') as f:
        np.save(f, z)
    (directory/'H.tmp.npy').replace(path)
    E.save(directory/'manifest.json', dict(model=model, norm=norm, valid_rows=int(valid.sum()),
           finite_rows=int(np.isfinite(z).all(1).sum()), phases='shared: no fit statistics'))
    return np.load(path, mmap_mode='r')


def tag(model, norm):
    return E.config_id(model, norm, DESIGN)


def fit(model, norm):
    link_inputs()
    E.SCR = SCR                       # solve_assets / build_design read common_rows + write ridge params here
    E.normalized = normalized
    p = pd.read_parquet(SRC_ROOT/'panel.parquet')
    name = tag(model, norm); dest = ROOT/'fits'/name
    if (dest/'COMPLETE.json').exists():
        return
    started = time.time()
    try:
        pred, records, params, info = E.solve_assets(model, norm, 126, DESIGN, 'selection', p)
        if not records:
            raise RuntimeError('No eligible validation assets: '+name)
        score = float(np.mean([r['mse'] for r in records]))
        E.parquet(dest/'validation_w126.parquet', p.loc[np.isfinite(pred), ['row', 'ucid', 'date', TARGET]].assign(prediction=pred[np.isfinite(pred)]))
        E.save(dest/'validation_selection.json', dict(window=126, mean_asset_mse=score, assets=records, design=info))
        pred, records, _, info = E.solve_assets(model, norm, 126, DESIGN, 'final', p, params)
        out = p.loc[p.test, ['row', 'symbol', 'ucid', 'date', TARGET, 'meta_model']].copy()
        out['prediction'] = pred[p.test.to_numpy()]
        E.parquet(dest/'predictions.parquet', out)
        E.save(dest/'ridge_parameters.json', dict(window=126, assets=records, design=info))
        E.save(dest/'COMPLETE.json', dict(task=dict(tag=name, model=model, norm=norm), status='success',
               predictions=int(np.isfinite(out.prediction).sum()), fit_assets=len(records), seconds=time.time()-started, time=time.time()))
        print('FIT COMPLETE', name, flush=True)
    except Exception as error:
        E.save(dest/'FAILED.json', dict(error=str(error), traceback=traceback.format_exc(), time=time.time()))
        raise


def common_rows():
    """E206's common test universe: baseline and all 72 E206 fits finite."""
    base = pd.read_parquet(SRC_ROOT/'momentum_baseline.parquet')
    common = set(base.loc[np.isfinite(base.prediction), 'row'])
    for c in json.loads((SRC_ROOT/'grid.json').read_text()):
        frame = pd.read_parquet(SRC_ROOT/'fits'/c['id']/'predictions.parquet')
        common &= set(frame.loc[np.isfinite(frame.prediction), 'row'])
    expected = json.loads((SRC_ROOT/'common_test_coverage.json').read_text())['rows']
    assert len(common) == expected, (len(common), expected)
    return common


def daily_scores(frame, base, common):
    """E206.score(), universe 'common', CORR/MMC part, line for line."""
    g = base.drop(columns=['prediction']).merge(frame[['row', 'prediction']], on='row', how='left', validate='1:1')
    out = []
    for d, day in g.groupby('date', sort=True):
        day = day.sort_values('ucid'); valid = np.isfinite(day.prediction) & day.row.isin(common)
        candidate = np.where(valid, day.prediction, np.nan)
        finite = valid & np.isfinite(day[TARGET]) & np.isfinite(day.meta_model)
        if finite.sum() < 10:
            continue
        y = day.loc[finite, TARGET].to_numpy()
        corr, mmc = E.matrix_scores(candidate[finite, None], y, day.loc[finite, 'meta_model'].to_numpy())
        out.append(dict(date=d, n=int(valid.sum()), corr=float(corr[0]) if np.isfinite(corr[0]) else 0., mmc=float(mmc[0]),
                        rank_ic=N.rank_ic(candidate[finite], y), mse=float(np.mean((candidate[finite]-y)**2))))
    return pd.DataFrame(out).set_index('date')


def score(wait):
    jobs = [(m, n) for m in N.MODELS for n in NORMS]
    while wait:
        done = [(ROOT/'fits'/tag(m, n)/'COMPLETE.json').exists() for m, n in jobs]
        failed = [tag(m, n) for m, n in jobs if (ROOT/'fits'/tag(m, n)/'FAILED.json').exists()]
        if all(done):
            break
        if failed and all(d or tag(m, n) in failed for d, (m, n) in zip(done, jobs)):
            raise RuntimeError('Fits failed: '+', '.join(failed))
        time.sleep(120)
    from src.analysis.cross_target import newey_west
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base = pd.read_parquet(SRC_ROOT/'momentum_baseline.parquet')
    common = common_rows()
    grid = [c for c in json.loads((SRC_ROOT/'grid.json').read_text()) if c['design'] == DESIGN]
    assert len(grid) == 24
    streams = {}; meta = {}
    parity = 0.
    for c in grid:
        stored = pd.read_parquet(SRC_ROOT/'scores'/f"{c['id']}_common.parquet").set_index('date')
        replay = daily_scores(pd.read_parquet(SRC_ROOT/'fits'/c['id']/'predictions.parquet'), base, common)
        assert replay.index.equals(stored.index)
        np.testing.assert_array_equal(replay.n.to_numpy(), stored.n.to_numpy())
        parity = max(parity, float(np.abs(replay[['corr', 'mmc']].to_numpy()-stored[['corr', 'mmc']].to_numpy()).max()))
        streams[c['id']] = stored; meta[c['id']] = dict(model=c['model'], standardization=c['standardization'], source='E206')
    assert parity < 1e-12, parity
    for m, n in jobs:
        frame = pd.read_parquet(ROOT/'fits'/tag(m, n)/'predictions.parquet')
        missing = len(common-set(frame.loc[np.isfinite(frame.prediction), 'row']))
        if missing:
            raise RuntimeError(f'{tag(m, n)} misses {missing} of the {len(common)} common rows; refusing a smaller sample')
        streams[tag(m, n)] = daily_scores(frame, base, common); meta[tag(m, n)] = dict(model=m, standardization=n, source='E245')
    dates = None
    for s in streams.values():
        dates = s.index if dates is None else dates.intersection(s.index)
    dates = dates.sort_values()
    reference = next(iter(streams.values())).loc[dates, 'n'].to_numpy()
    rows = []; pay = {}
    for name, s in streams.items():
        s = s.loc[dates]; np.testing.assert_array_equal(s.n.to_numpy(), reference)
        p_ = .1*s['corr']+s.mmc; pay[name] = p_
        cum = np.r_[0., p_.cumsum()]
        rows.append(dict(tag=name, **meta[name], score_dates=len(dates), corr=s['corr'].mean(), mmc=s.mmc.mean(), payout=p_.mean(),
                         **{'sharpe.p': p_.mean()/p_.std(ddof=0), 'maxdd.p': (np.maximum.accumulate(cum)-cum).max()},
                         rank_ic=s.rank_ic.mean(), mse=s.mse.mean()))
    table = pd.DataFrame(rows)
    # Paired Newey-West(20) daily-payout delta of each new row against the same model's best
    # E206 standardization (chosen on this same test window: descriptive, not a selection).
    for i, r in table[table.source.eq('E245')].iterrows():
        ref = table[(table.source == 'E206') & (table.model == r.model)].sort_values('payout').iloc[-1]
        mean, t = newey_west((pay[r.tag]-pay[ref.tag]).to_numpy(), lag=20)
        table.loc[i, ['vs_best_e206', 'dpay', 't']] = [ref.standardization, mean, t]
    table = table.sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT/'E245_dim_norm_design_C.csv', index=False)
    daily = pd.DataFrame(pay).loc[:, table.tag]; daily.to_csv(ROOT/'E245_daily_payout.csv', index_label='date')
    label = {r.tag: f'{r.model} | {r.standardization}' for r in table.itertuples()}
    fig, ax = plt.subplots(figsize=(15, 9), layout='constrained')
    palette = plt.get_cmap('turbo')(np.linspace(.03, .97, len(table)))
    for color, r in zip(palette, table.itertuples()):
        new = r.source == 'E245'
        ax.plot(daily.index, daily[r.tag].cumsum(), label=label[r.tag]+(' (NEW)' if new else ''), color=color, lw=2.6 if new else 1.0, ls='-' if new else '--')
    ax.set(title='E245 vs E206 — design C ridge, cumulative payout (solid = new per-row standardizations)', xlabel='Date', ylabel='Cumulative payout score (0.1 CORR + proxy MMC)')
    ax.grid(alpha=.2); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.08), ncol=4, fontsize=8)
    fig.savefig(ROOT/'E245_cumulative_payout.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(14, 12), layout='constrained')
    im = ax.imshow(np.corrcoef(daily.to_numpy().T), vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(len(table)), [label[t] for t in table.tag], rotation=90, fontsize=7)
    ax.set_yticks(range(len(table)), [label[t] for t in table.tag], fontsize=7)
    fig.colorbar(im, ax=ax); ax.set_title('Correlation of daily payouts')
    fig.savefig(ROOT/'E245_payout_correlation.png', dpi=160); plt.close(fig)
    cols = ['model', 'standardization', 'source', 'corr', 'mmc', 'payout', 'sharpe.p', 'maxdd.p', 'rank_ic', 'mse', 'vs_best_e206', 'dpay', 't']
    fmt = lambda x: f'{x:.6f}' if isinstance(x, float) else x
    new = table[table.source.eq('E245')]
    html = ('<html><head><meta charset="utf-8"><style>body{font-family:sans-serif;margin:24px}table{border-collapse:collapse;font-size:12px}'
            'td,th{border:1px solid #ccc;padding:3px 6px}</style></head><body>'
            '<h1>E245 — per-row (hidden-dimension) standardization of TSFM states, design C ridge</h1>'
            '<p><b>dim</b>: each (asset, t) state minus its own mean over the hidden dimensions, divided by its own standard deviation. '
            '<b>dim_center</b>: the same without the division. Each row uses only its own coordinates. Everything else is E206: '
            'same frozen states, design C concatenation over the training-asset vocabulary, per-asset ridge with alpha chosen from 33 values '
            'on 2024 validation MSE, fresh final fit. All rows share E206\'s common sample: '
            f'{len(common):,} rows, {len(dates)} dates (2025-01-01..2026-02-19). Payout = 0.1 CORR + historical-meta proxy MMC; '
            'sharpe.p = mean / population sd of daily payout; maxdd.p = max fall of cumulative payout. '
            f'E206 rows replayed through this scorer to max |diff| {parity:.1e}. '
            'dpay / t: paired Newey-West (lag 20) daily-payout delta against the same model\'s best E206 standardization, '
            'picked on this same test window, so the comparison favours the reference.</p>'
            '<h2>New rows</h2>'+new[cols].to_html(index=False, formatters={c: fmt for c in cols}, na_rep='')+
            '<h2>All 32 design-C ridge rows, by payout</h2>'+table[cols].to_html(index=False, formatters={c: fmt for c in cols}, na_rep='')+
            '<h2>Cumulative payout</h2><img style="width:100%" src="E245_cumulative_payout.png">'
            '<h2>Daily-payout correlation</h2><img style="width:90%" src="E245_payout_correlation.png">'
            '<p>Historical post-hoc comparison on the E206 test window, previously inspected; pretrained checkpoints may overlap it.</p></body></html>')
    page = ROOT/'E245_dim_norm.html'; page.write_text(html)
    subprocess.run(['ssh', '-o', 'BatchMode=yes', 'lovelace', 'python3', str(REPO/'src/analysis/html_pdf.py'), str(page)], check=True, timeout=600)
    E.save(ROOT/'COMPLETE.json', dict(rows=len(table), dates=len(dates), common_rows=len(common), parity=parity, report=str(page.with_suffix('.pdf')), time=time.time()))
    print(table[cols].to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['fit', 'score'])
    ap.add_argument('--model', choices=N.MODELS); ap.add_argument('--norm', choices=NORMS)
    ap.add_argument('--wait', action='store_true')
    a = ap.parse_args()
    fit(a.model, a.norm) if a.command == 'fit' else score(a.wait)
