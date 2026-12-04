"""E252: rank-blend ensembles of the E246 + E248 networks, every 2-4 member combination.

Members: E246's six LSTMs (per-asset / panel x MSE / CORR / PAYOUT) and E248's per-asset
Transformer (PAYOUT), each the 3-seed rank-average portfolio. A blend is the equal-weight mean of
the members' per-date percentile ranks. Everything is scored on E246's common covered sample
(every member and every reference predicts the row) with E246's scorer: per-period payout
0.1*CORR + MMC, NW(20) paired deltas, BTC-USD bear-market columns.

    python3 experiments/e252_ensembles.py           # ensembles.csv + E252_ensembles.pdf

Choosing the top blend of 91 on this window is in-sample: the table ranks, it does not price.
"""
import itertools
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

from experiments import e246_report as R  # noqa: E402
from src.analysis.btc_regimes import BEAR_DROP, bear_periods, bear_summary, describe, shade_bears  # noqa: E402

OUT = REPO / 'results/reports/crypto/e252_e246_e248_ensembles'
E248_PRED = REPO / 'results/reports/crypto/e248_transformer_walkforward/fits/tf_asset_payout/predictions.parquet'
SHORT = {'lstm_asset_mse': 'A-mse', 'lstm_asset_corr': 'A-corr', 'lstm_asset_payout': 'A-pay',
         'lstm_panel_mse': 'P-mse', 'lstm_panel_corr': 'P-corr', 'lstm_panel_payout': 'P-pay',
         'tf_asset_payout': 'TF-A-pay'}
MEMBERS = list(SHORT)
REFS = ['baseline', 'ridge_pooled_fe', 'ridge_asset']
MAX_K = 4


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R.VARIANTS = [m for m in MEMBERS if m.startswith('lstm_')]
    keys, preds, _, _ = R.load()
    preds['tf_asset_payout'] = pd.read_parquet(E248_PRED).set_index('row')['prediction']
    missing = [m for m in MEMBERS + REFS if m not in preds]
    assert not missing, missing
    common = None
    for t in MEMBERS + REFS:
        idx = preds[t].dropna().index
        common = idx if common is None else common.intersection(idx)
    common = np.sort(common)
    base = keys.iloc[common].reset_index(drop=True)
    rank = {t: base.assign(p=preds[t].loc[common].to_numpy()).groupby('date')['p'].rank(pct=True).to_numpy()
            for t in MEMBERS + REFS}
    bears = bear_periods()

    S = {}
    def score(name, pred):
        S[name] = R.series(base.assign(prediction=pred))
        return S[name]

    for t in REFS:
        score(t, rank[t])
    rows = []
    for k in range(1, MAX_K + 1):
        for combo in itertools.combinations(MEMBERS, k):
            name = ' + '.join(SHORT[m] for m in combo)
            s = score(name, np.mean([rank[m] for m in combo], axis=0))
            rows.append(dict(blend=name, k=k, members=combo, **R.summary(s), **bear_summary(s, bears)))
    T = pd.DataFrame(rows)
    single = {SHORT[m]: T.loc[T['blend'] == SHORT[m], 'payout'].item() for m in MEMBERS}
    T['best_member'] = [max((SHORT[m] for m in c), key=single.get) for c in T['members']]
    for col, ref in (('best', None), ('base', 'baseline'), ('ridgefe', 'ridge_pooled_fe')):
        d = [S[b]['payout'] - S[ref if ref else bm]['payout'] for b, bm in zip(T['blend'], T['best_member'])]
        T[f'dpay_vs_{col}'] = [x.mean() for x in d]
        T[f't_vs_{col}'] = [x.mean() / R.nw_t(x) if x.abs().sum() > 0 else np.nan for x in d]
    T = T.sort_values('payout', ascending=False).reset_index(drop=True)
    T.drop(columns='members').to_csv(OUT / 'ensembles.csv', index=False)
    refrows = pd.DataFrame([dict(blend=R.LABEL[t], k=0, **R.summary(S[t]), **bear_summary(S[t], bears)) for t in REFS])

    # within-date rank correlation of the members' predictions
    C = pd.DataFrame(index=[SHORT[m] for m in MEMBERS], columns=[SHORT[m] for m in MEMBERS], dtype=float)
    frame = base[['date']].assign(**{SHORT[m]: rank[m] for m in MEMBERS})
    by = frame.groupby('date')
    for a, b in itertools.combinations_with_replacement(C.index, 2):
        v = by.apply(lambda g: np.corrcoef(g[a], g[b])[0, 1] if len(g) > 2 else np.nan).mean()
        C.loc[a, b] = C.loc[b, a] = v
    C.to_csv(OUT / 'member_prediction_corr.csv')

    cols = ['blend', 'k', 'corr', 'mmc', 'payout', 'payout_sharpe', 'payout_maxdd', 'bear_payout_sharpe',
            'bear_payout_maxdd', 'burn', 'dpay_vs_best', 't_vs_best', 't_vs_base', 't_vs_ridgefe']
    heads = ['blend', 'k', 'CORR', 'MMC', 'payout', 'p.sharpe', 'dd(pay)', 'bear p.sharpe', 'bear dd(pay)',
             'burn(d)', 'dpay vs best mem', 't', 't vs base', 't vs ridge FE']
    pd.set_option('display.width', 250)
    print(pd.concat([refrows, T]).loc[:, cols].head(30).round(4).to_string(index=False))

    tw0, tw1 = S['baseline'].index.min(), S['baseline'].index.max()
    nb = int(T['bear_n'].iloc[0])
    with PdfPages(OUT / 'E252_ensembles.pdf') as pdf:
        R.text_page(pdf, 'E252 - Rank-blend ensembles of the E246 + E248 networks (every 2-4 member combination)', [
            'Members (3-seed rank-average portfolios): ' + ', '.join(f'{SHORT[m]} = {R.LABEL.get(m, "Transformer per-asset / PAYOUT")}' for m in MEMBERS) + '.',
            'A = per-asset (independent block per asset), P = panel (one shared block); TF = E248 Transformer.',
            f'Blend = equal-weight mean of per-date percentile ranks. {len(T) - len(MEMBERS)} blends (k = 2..{MAX_K}) plus {len(MEMBERS)} singles.',
            f'Common covered sample: {len(common):,} rows on {base["date"].nunique()} test dates ({tw0:%Y-%m-%d} .. {tw1:%Y-%m-%d}) where every',
            '  member and reference predicts (per-asset models restrict it to assets with >= 80 selection-train rows).',
            'PAYOUT = 0.1*CORR + MMC rebuilt per date; t = Newey-West lag 20 on the paired payout difference.',
            'dpay vs best mem: the blend against its own best member on this sample (does combining beat holding the best one).',
            f'Bear columns: the {nb} test dates inside BTC-USD falls of >= {BEAR_DROP:.0%} (ex post labels): ' + describe(bears, tw0, tw1) + '.',
            'Caveat: picking the top blend out of 98 rows on the test window is in-sample; with ~21 effective windows',
            '  a Bonferroni-style bar is |t| ~ 3. Development-only, as E246.'])
        top = pd.concat([refrows, T.head(25)])
        R.table_page(pdf, 'References and the top 25 rows by payout (singles included as k = 1)', top[cols], heads)
        best_k = pd.concat([refrows] + [T[T['k'] == k].head(3) for k in range(1, MAX_K + 1)])
        R.table_page(pdf, 'Best three per blend size', best_k[cols], heads)
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        im = ax.imshow(C.to_numpy(float), cmap='viridis', vmin=0, vmax=1)
        ax.set_xticks(range(len(C)), C.columns, rotation=45)
        ax.set_yticks(range(len(C)), C.index)
        for i in range(len(C)):
            for j in range(len(C)):
                ax.text(j, i, f'{C.iat[i, j]:.2f}', ha='center', va='center', color='w' if C.iat[i, j] < 0.6 else 'k')
        fig.colorbar(im, ax=ax)
        ax.set_title('Members: mean within-date rank correlation of predictions (common sample)')
        pdf.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(16.5, 8.3))
        best_single = T[T['k'] == 1]['blend'].iloc[0]
        show = list(T[T['k'] > 1]['blend'].head(3)) + [best_single]
        for i, b in enumerate(show):
            ax.plot(S[b]['payout'].cumsum(), lw=1.6 if i < 3 else 1.2, ls='-' if i < 3 else '--', label=b)
        for t, c in zip(REFS, ('k', 'grey', 'tab:brown')):
            ax.plot(S[t]['payout'].cumsum(), color=c, lw=1, ls=':', label=R.LABEL[t])
        shade_bears(ax, bears, tw0, tw1)
        ax.set_xlim(tw0, tw1)
        ax.legend(fontsize=8)
        ax.set_title('Cumulative payout: top 3 blends, best single network, references (shaded = BTC-USD bear markets)')
        pdf.savefig(fig); plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(16.5, 7))
        for k in range(1, MAX_K + 1):
            sub = T[T['k'] == k]
            axs[0].scatter(sub['payout_sharpe'], sub['payout'], s=18, label=f'k = {k}')
            axs[1].scatter(sub['payout_maxdd'], sub['payout'], s=18, label=f'k = {k}')
        for a, xl in zip(axs, ('p.sharpe', 'dd(pay)')):
            a.axhline(refrows['payout'].iloc[0], color='k', ls=':', lw=1, label='per-asset hist. mean')
            a.set_xlabel(xl); a.set_ylabel('payout'); a.legend(fontsize=8)
        axs[0].set_title('Every row: payout vs p.sharpe'); axs[1].set_title('Every row: payout vs dd(pay)')
        pdf.savefig(fig); plt.close(fig)
    print('wrote', OUT / 'E252_ensembles.pdf')


if __name__ == '__main__':
    main()
