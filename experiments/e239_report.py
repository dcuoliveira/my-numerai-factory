"""E239 report: 14 per-asset LSTM/Transformer sigmoid portfolios against every E236 row.

Same 40,652 common asset/date keys and 297 score dates as E236.  The 21 E236 columns are
read from E236's saved raw forecasts and re-scored here; the table must reproduce E236's
own csv to 1e-9 before anything new is reported.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'experiments')]
from experiments import e206_momentum3_tsfm as E  # noqa: E402
from experiments import e239_asset_seq_sigmoid as M  # noqa: E402
from src.analysis.e218_ktz_report import metrics  # noqa: E402

OLD = ['ridge', 'mlp_ktz', 'lgbm_ktz']          # E236's first 21 forecast columns, config-major
SIG = 'mlp_sigmoid'                               # E238/E240 columns appended by E236 after the 21
COMPARE = OLD + [SIG]
NEW = ['lstm', 'transformer']
PRETTY = {'ridge': 'Ridge', 'mlp_ktz': 'MLP KTZ (sklearn)', 'lgbm_ktz': 'LightGBM KTZ', 'mlp_sigmoid': 'MLP sigmoid (E238/E240)',
          'lstm': 'LSTM sigmoid (E239)', 'transformer': 'Transformer sigmoid (E239)'}
COLORS = {'mlp_sigmoid': '#8c6d1f', 'ridge': '#1773af', 'mlp_ktz': '#d57800', 'lgbm_ktz': '#23833c', 'lstm': '#b8326b', 'transformer': '#6a3fb5'}
SHORT = {'foundation': 'TSFM', 'standardization': 'std', 'dpay_vs_ridge': 'dpay.ridge', 't_vs_ridge': 't.ridge',
         'dpay_vs_lgbm_ktz': 'dpay.lgb', 't_vs_lgbm_ktz': 't.lgb', 'dpay_vs_mlp_ktz': 'dpay.mlp', 't_vs_mlp_ktz': 't.mlp',
         'dpay_vs_mlp_sigmoid': 'dpay.msig', 't_vs_mlp_sigmoid': 't.msig'}
STYLES = ['-', '--', ':', '-.', (0, (4, 1, 1, 1)), (0, (6, 2)), (0, (1, 1))]


def newey_west_se(d, lag=20):
    """Bartlett-kernel HAC standard error of the mean of d."""
    d = np.asarray(d, float) - np.mean(d)
    n = len(d)
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return float(np.sqrt(v / n))


def paired(a, b, lag=20):
    d = np.asarray(a) - np.asarray(b)
    se = newey_west_se(d, lag)
    return float(d.mean()), float(d.mean() / se) if se > 1e-12 else 0.


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    root = M.ROOT
    root.mkdir(parents=True, exist_ok=True)
    configs = M.plan()
    base = pd.read_parquet(M.SOURCE / 'momentum_baseline.parquet').sort_values(['date', 'ucid']).reset_index(drop=True)
    old = np.load(M.E236_SCR / 'forecasts.npz')
    assert np.array_equal(old['row'], base.row.to_numpy())
    common = old['common']
    assert common.sum() == 40652

    streams, cols = [], []
    for j, (c, f) in enumerate([(c, f) for c in configs for f in OLD]):
        streams.append(dict(tag=f'{c["id"]}_{f}', learner=f, foundation=c['model'], standardization=c['norm'], design='C', study='E206' if f == 'ridge' else 'E218'))
        cols.append(old['raw'][:, j])
    # E236 appends the sigmoid MLPs after the 21 in its own order: E238 best, worst, then E240's plan.
    import experiments.e236_e218_completed_heads_report as R
    sig_ids = [json.loads((R.SIGMOID / 'plan.json').read_text())[role]['config']['id'] for role in ['best', 'worst']]
    ext = REPO / 'results/reports/crypto/e240_remaining_sigmoid_mlp'
    if (ext / 'COMPLETE.json').exists():
        sig_ids += list(json.loads((ext / 'plan.json').read_text()))
    assert old['raw'].shape[1] == 21 + len(sig_ids), (old['raw'].shape, sig_ids)
    by_id = {c['id']: c for c in configs}
    for j, cid in enumerate(sig_ids):
        c = by_id[cid]
        streams.append(dict(tag=f'{cid}_{SIG}', learner=SIG, foundation=c['model'], standardization=c['norm'], design='C', study='E238/E240'))
        cols.append(old['raw'][:, 21 + j])
    missing = []
    for c in configs:
        for f in NEW:
            tag = f'{c["id"]}_{f}'
            path = root / 'fits' / tag / 'predictions.parquet'
            if not (root / 'fits' / tag / 'COMPLETE.json').exists():
                missing.append(tag)
                continue
            pred = pd.read_parquet(path).set_index('row').prediction.reindex(base.row).to_numpy(float)
            assert np.isfinite(pred[common]).all(), tag
            streams.append(dict(tag=tag, learner=f, foundation=c['model'], standardization=c['norm'], design='C', study='E239'))
            cols.append(pred)
    raw = np.column_stack(cols)
    k = raw.shape[1]

    dates, scores, mse, ics, counts = [], [], [], [], []
    for date, idx in base.groupby('date', sort=True).indices.items():
        rows = idx[common[idx]]
        if not len(rows):
            continue
        y = base.loc[rows, E.TARGET].to_numpy()
        meta = base.loc[rows, 'meta_model'].to_numpy()
        cc, mm = E.matrix_scores(raw[rows], y, meta)
        ry = rankdata(y).astype(float); ry -= ry.mean()
        rx = rankdata(raw[rows], axis=0).astype(float); rx -= rx.mean(0)
        den = np.sqrt((ry @ ry) * np.sum(rx * rx, axis=0))
        ics.append(np.divide(ry @ rx, den, out=np.full(k, np.nan), where=den > 0))
        dates.append(date); scores.append(np.column_stack([cc, mm])); counts.append(len(rows))
        mse.append(np.mean((raw[rows] - y[:, None]) ** 2, axis=0))
    assert len(dates) == 297
    scores = np.stack(scores)
    table = pd.DataFrame(streams).assign(score_dates=len(dates), rank_ic=np.mean(ics, axis=0), mse=np.mean(mse, axis=0), **metrics(scores))

    # Reproduce every E236 row (21 original + appended sigmoid MLPs) before reporting anything new.
    ref = pd.read_csv(M.E236 / 'all_model_window_rows.csv').set_index('tag')
    mine = table.set_index('tag').loc[ref.index]
    for col in ['corr', 'mmc', 'payout', 'sharpe.p', 'maxdd.p']:
        np.testing.assert_allclose(mine[col].to_numpy(), ref[col].to_numpy(), rtol=0, atol=1e-9)

    pay = .1 * scores[:, :, 0] + scores[:, :, 1]
    tags = table.tag.tolist()
    deltas = []
    for j, s in enumerate(streams):
        if s['study'] != 'E239':
            continue
        for other in COMPARE:
            if f'{s["tag"].split("_")[0]}_{other}' not in tags:
                continue
            o = tags.index(f'{s["tag"].split("_")[0]}_{other}')
            d, t = paired(pay[:, j], pay[:, o])
            deltas.append(dict(tag=s['tag'], versus=other, dpay=d, t_nw20=t))
    deltas = pd.DataFrame(deltas, columns=['tag', 'versus', 'dpay', 't_nw20'])
    for other in COMPARE:
        sub = deltas[deltas.versus.eq(other)].set_index('tag')
        table[f'dpay_vs_{other}'] = table.tag.map(sub.dpay)
        table[f't_vs_{other}'] = table.tag.map(sub.t_nw20)

    # Training summary of the new portfolios.
    diag = []
    for s in streams:
        if s['study'] != 'E239':
            continue
        recs = [json.loads(p.read_text()) for p in sorted((root / 'fits' / s['tag'] / 'assets').glob('*.json'))]
        sel = pd.DataFrame([r['selected'] for r in recs])
        diag.append(dict(tag=s['tag'], assets=len(recs),
                         median_val_mse=np.median([r['selected_val_mse'] for r in recs]),
                         median_refit_epochs=np.median([r['refit_epochs'] for r in recs]),
                         share_refit_epoch1=np.mean([r['refit_epochs'] == 1 for r in recs]),
                         median_seq_len=sel.seq_len.median(),
                         median_lr=sel.lr.median(), median_weight_decay=sel.weight_decay.median(),
                         median_params=np.median([r['parameters'] for r in recs]),
                         median_final_fit_mse=np.median([r['final_fit_mse'] for r in recs]),
                         median_test_pred_std=np.median([r['test_pred_std'] for r in recs]),
                         gpu_minutes=sum(r['seconds'] for r in recs) / 60))
    diag = pd.DataFrame(diag, columns=['tag','assets','median_val_mse','median_refit_epochs','share_refit_epoch1','median_seq_len','median_lr','median_weight_decay','median_params','median_final_fit_mse','median_test_pred_std','gpu_minutes'])

    table = table.sort_values(['payout', 'tag'], ascending=[False, True]).reset_index(drop=True)
    table.to_csv(root / 'all_rows.csv', index=False)
    diag.to_csv(root / 'training_summary.csv', index=False)
    deltas.to_csv(root / 'paired_deltas.csv', index=False)
    daily = pd.DataFrame(pay, index=pd.DatetimeIndex(dates, name='date'), columns=tags)
    daily.to_csv(root / 'daily_payout.csv')
    np.savez_compressed(root / 'daily_scores.npz', dates=np.asarray(dates), scores=scores, tags=np.asarray(tags), n=np.asarray(counts))

    note = ('Same 40,652 asset/date keys and 297 score dates as E236; design C (full, uncompressed) for every row. '
            'Payout = 0.1 CORR + historical-meta proxy MMC.\n'
            'sharpe.p = mean/std daily payout (unannualized); maxdd.p = additive drawdown of cumulative payout. '
            'dpay / t: paired daily payout delta vs the same-config learner, Newey-West lag 20.\n'
            'Historical standalone comparison; inherited source-vintage and pretraining limits; tuning budgets differ by learner.'
            + (f'\nNOT YET COMPLETE, excluded: {", ".join(missing)}' if missing else ''))
    disp = ['learner', 'foundation', 'standardization', 'corr', 'mmc', 'payout', 'sharpe.p', 'maxdd.p', 'rank_ic']

    pdf_path = root / 'E239_LSTM_Transformer_sigmoid.pdf'
    with PdfPages(pdf_path) as pdf:
        def table_page(frame, title, extra=()):
            if frame.empty:
                return
            cols_ = disp + list(extra)
            fig, ax = plt.subplots(figsize=(16.5, 11.7)); ax.axis('off'); ax.set_title(title, fontsize=15, pad=15)
            text = [[PRETTY[r.learner], r.foundation, r.standardization] +
                    [('' if pd.isna(r[c]) else f'{r[c]:.6f}' if c.startswith(('corr', 'mmc', 'payout', 'dpay', 'rank')) else f'{r[c]:.3f}')
                     for c in cols_[3:]] for _, r in frame.iterrows()]
            t = ax.table(cellText=text, colLabels=[SHORT.get(c, c) for c in cols_], loc='center', cellLoc='right')
            t.auto_set_font_size(False); t.set_fontsize(8 if len(frame) > 25 else 9); t.scale(1, 1.25 if len(frame) > 25 else 1.6)
            for (r_, c_), cell in t.get_celld().items():
                if r_ == 0:
                    cell.set_facecolor('#dce7f0'); cell.set_text_props(weight='bold')
                elif frame.iloc[r_ - 1].learner in NEW:
                    cell.set_facecolor('#f6eef8')
            fig.text(.05, .03, note, fontsize=9)
            pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        table_page(table, f'E239 — per-asset LSTM / Transformer sigmoid heads vs E236 ({len(table)} rows), descending payout')
        newt = table[table.learner.isin(NEW)]
        table_page(newt, 'E239 portfolios only, descending payout — paired deltas vs same-config learners',
                   extra=['dpay_vs_ridge', 't_vs_ridge', 'dpay_vs_lgbm_ktz', 't_vs_lgbm_ktz', 'dpay_vs_mlp_sigmoid', 't_vs_mlp_sigmoid'])
        for f in NEW:
            table_page(table[table.learner.isin([f, 'ridge', SIG])], f'{PRETTY[f]}, MLP sigmoid and Ridge — seven H configurations, descending payout')

        if not diag.empty:
          fig, ax = plt.subplots(figsize=(16.5, 11.7)); ax.axis('off'); ax.set_title('E239 training summary (per portfolio, medians over assets)', fontsize=15)
          dcols = ['tag', 'assets', 'median_val_mse', 'median_refit_epochs', 'share_refit_epoch1', 'median_seq_len', 'median_lr',
                   'median_weight_decay', 'median_params', 'median_final_fit_mse', 'median_test_pred_std', 'gpu_minutes']
          t = ax.table(cellText=[[str(r[c]) if c in ('tag', 'assets') else f'{r[c]:.4g}' for c in dcols] for _, r in diag.iterrows()],
                       colLabels=[c.replace('median_', 'med ') for c in dcols], loc='center', cellLoc='right')
          t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.6)
          fig.text(.05, .05, 'val MSE: selected trial, selection-phase C. refit epochs = selected trial best epoch. '
                   'final-fit MSE is in-sample on the refit rows. test pred std is raw sigmoid output spread.', fontsize=9)
          pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        fig, ax = plt.subplots(figsize=(16, 11))
        for j, s in enumerate(streams):
            ax.plot(dates, pay[:, j].cumsum(), color=COLORS[s['learner']], linestyle=STYLES[[c['id'] for c in configs].index(s['tag'][:3])],
                    lw=1.8 if s['study'] == 'E239' else 1.0, alpha=1 if s['study'] == 'E239' else .55,
                    label=f'{PRETTY[s["learner"]]} | {s["foundation"]}/{s["standardization"]}')
        ax.set(title='Cumulative payout — color by learner, line style by H configuration', ylabel='Cumulative payout score', xlabel='Score date'); ax.grid(alpha=.2)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.08), ncol=3, fontsize=7)
        fig.savefig(root / 'cumulative_payout_by_learner.png', dpi=150, bbox_inches='tight'); pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        sel = [j for j, s in enumerate(streams) if s['study'] == 'E239' or s['learner'] == 'ridge']  # noqa
        fig, ax = plt.subplots(figsize=(16, 11))
        for j in sel:
            s = streams[j]
            ax.plot(dates, pay[:, j].cumsum(), lw=1.3, label=f'{PRETTY[s["learner"]]} | {s["foundation"]}/{s["standardization"]}')
        ax.set(title='Cumulative payout — E239 portfolios and the seven ridges, individual colors', ylabel='Cumulative payout score', xlabel='Score date'); ax.grid(alpha=.2)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.08), ncol=3, fontsize=8)
        fig.savefig(root / 'cumulative_payout_e239_ridge.png', dpi=150, bbox_inches='tight'); pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        labels = [f'{s["learner"]} | {s["foundation"]}/{s["standardization"]}' for s in streams]
        fig, ax = plt.subplots(figsize=(17, 15)); im = ax.imshow(daily.corr().to_numpy(), vmin=-1, vmax=1, cmap='RdBu_r')
        ax.set_xticks(range(k), labels, rotation=90, fontsize=7); ax.set_yticks(range(k), labels, fontsize=7)
        ax.set_title('Correlation of daily payouts'); fig.colorbar(im, ax=ax, shrink=.7)
        fig.savefig(root / 'daily_payout_correlation.png', dpi=130, bbox_inches='tight'); pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(16, 11))
        for f, axrow in zip(NEW, axes):
            recs = [json.loads(p.read_text()) for s in streams if s['learner'] == f
                    for p in (root / 'fits' / s['tag'] / 'assets').glob('*.json')]
            if not recs:
                continue
            axrow[0].hist([r['refit_epochs'] for r in recs], bins=np.arange(0, 152, 2)); axrow[0].set(title=f'{PRETTY[f]}: selected best epoch', xlabel='epochs')
            sl = pd.Series([r['selected']['seq_len'] for r in recs]).value_counts().sort_index()
            axrow[1].bar(sl.index.astype(str), sl.values); axrow[1].set(title=f'{PRETTY[f]}: selected sequence length', xlabel='L (steps)')
        fig.tight_layout(); pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

    E.save(root / 'audit.json', dict(e236_rows_reproduced_atol=1e-9, common_keys=int(common.sum()), dates=len(dates),
                                     portfolios_reported=[s['tag'] for s in streams if s['study'] == 'E239'], missing=missing))
    print(table[['tag', 'learner', 'foundation', 'standardization', 'corr', 'mmc', 'payout', 'sharpe.p', 'maxdd.p', 'n' if 'n' in table else 'score_dates']].to_string(index=False))
    print('PDF', pdf_path)
    return table


if __name__ == '__main__':
    report()
