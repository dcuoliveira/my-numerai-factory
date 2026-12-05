"""E249: random-feature controls on momentum3 -- RFF and ROCKET through E206's heads.

Q1: does a pretrained TSFM state H (E206) beat a random, untrained nonlinear projection of the same
information, at comparable width, through the same design-C per-asset dual ridge?
Q2: does a kernel model (RFF) on the 33 momentum3 bins beat the linear momentum ridge, with per-asset
level controlled?

Representations (no weights trained; W drawn once per seed):
  rff_<kernel>_bw<m>_d<D>  z(x) = sqrt(2/D) cos(Wx + b) on x = bins - 0.5 (33 columns).
                           rbf: W ~ N(0, 1/l^2); laplace: W ~ Cauchy(0, 1/l); l = m x median pairwise
                           distance (L2 / L1) of 3,000 E206 common train rows (seed-independent).
  rocket_d<D>              D/2 random causal dilated kernels over each asset's own row sequence, 34
                           channels (33 bins - 0.5, and the resolved target known at the row's date:
                           latest label dated <= date-35 days, - 0.5), NaN -> 0. Features = PPV and max
                           of each kernel over the trailing 256 rows. Pooled-standardised on each
                           phase's fit rows.

Heads, each draw through all three (E206 splits, 35-day wall, E206 common rows as fit rows):
  C   E206 per-asset design-C dual ridge (concatenation over the >=60-row training vocabulary).
  A   the same per-asset dual ridge on the asset's own representation.
  FE  one pooled primal ridge, unpenalised asset fixed effects (within transform), alpha 1e-4..1e8.

    python3 experiments/e249_rff_momentum3.py fit --config rff_rbf_bw1_d1024     # 5 seeds x 3 heads
    python3 experiments/e249_rff_momentum3.py score --wait
"""
import os
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]
import argparse
import json
import subprocess
import time
import traceback
import numpy as np
import pandas as pd

import e206_momentum3_tsfm as E
from src.analysis import tsfm_momentum_study as N

ROOT = REPO/'results/reports/crypto/e249_rff_momentum3'
E206, E206_SCR = E.ROOT, E.SCR                      # read only
TARGET = E.TARGET
SEEDS = range(5)
WIDTHS = [256, 1024, 4096]
CONFIGS = ([f'rff_{k}_bw{m}_d{d}' for k in ['rbf', 'laplace'] for m in [1, 2] for d in WIDTHS]
           + [f'rocket_d{d}' for d in WIDTHS])
HEADS = ['C', 'A', 'FE']
FE_ALPHAS = np.logspace(-4, 8, 49)
CONTEXT = 256
RECOMMENDED = {'chronos2': 'rolling', 't0': 'rolling', 'timestral': 'robust', 'tabpfnts': 'asset'}
E258_ROOT = REPO/'results/reports/crypto/e258_nonlinear_heads'
E258_REPS = ['chronos2', 't0', 'timestral', 'tabpfnts', 'rff_rbf_bw1_d1024', 'rff_laplace_bw1_d1024']
E258_HEADS = [('lgb', 'A'), ('lgb', 'FE'), ('tabnet', 'A'), ('tabnet', 'FE'), ('mlp', 'A'), ('mlp', 'FE'), ('mlp', 'EMB')]
save, parquet = E.save, E.parquet


def parse(config):
    parts = config.split('_')
    if parts[0] == 'rff':
        return dict(kind='rff', kernel=parts[1], mult=float(parts[2][2:]), width=int(parts[3][1:]))
    return dict(kind='rocket', width=int(parts[1][1:]))


class Panel:
    def __init__(self):
        p = pd.read_parquet(E206/'panel.parquet')
        assert (p.row.to_numpy() == np.arange(len(p))).all()
        self.p = p
        self.features = [c for c in p if c.startswith('feature_')]
        assert len(self.features) == 33
        self.y = p[TARGET].to_numpy(float)
        self.covered = p.covered.to_numpy(bool)
        self.common = np.load(E206_SCR/'common_rows.npy')
        assert not (self.common & ~self.covered).any()
        self.cov_idx = np.flatnonzero(self.covered)
        self.pos = np.full(len(p), -1); self.pos[self.cov_idx] = np.arange(len(self.cov_idx))
        self.assets = p.ucid.to_numpy(); self.steps = p.step.to_numpy()
        self.n_steps = int(self.steps.max())+1

    def fit_rows(self, phase):
        col = 'train' if phase == 'selection' else 'final_fit'
        return self.common & self.p[col].to_numpy() & np.isfinite(self.y)

    def query_rows(self, phase):
        return self.p['validation' if phase == 'selection' else 'test'].to_numpy() & self.covered

    def vocabulary(self):
        """E206 build_design: assets with >= 60 common train rows (train, in both phases)."""
        train = self.common & self.p.train.to_numpy() & np.isfinite(self.y)
        counts = pd.Series(self.assets[train]).value_counts()
        return np.sort(counts.index[counts >= 60].to_numpy())


# ----------------------------------------------------------------------------- representations

def bandwidth(P, kernel):
    rows = np.flatnonzero(P.common & P.p.train.to_numpy())
    rows = np.sort(np.random.default_rng(0).choice(rows, 3000, replace=False))
    x = P.p.loc[rows, P.features].to_numpy(float)-.5
    d = (np.abs(x[:, None, :]-x[None, :, :]).sum(-1) if kernel == 'laplace'
         else np.sqrt(((x[:, None, :]-x[None, :, :])**2).sum(-1)))
    iu = np.triu_indices(len(x), 1)
    return float(np.median(d[iu]))


def rff(P, cfg, seed):
    x = P.p.loc[P.cov_idx, P.features].to_numpy(float)-.5
    med = bandwidth(P, cfg['kernel']); scale = cfg['mult']*med
    rng = np.random.default_rng(1000+seed); D = cfg['width']
    w = (rng.standard_normal((33, D)) if cfg['kernel'] == 'rbf' else rng.standard_cauchy((33, D)))/scale
    b = rng.uniform(0, 2*np.pi, D)
    z = np.empty((len(x), D), np.float32)
    for i in range(0, len(x), 20000):
        z[i:i+20000] = np.sqrt(2/D)*np.cos(x[i:i+20000]@w+b)
    return z, dict(median_distance=med, lengthscale=scale, distance='L1' if cfg['kernel'] == 'laplace' else 'L2')


def rocket_kernels(K, channels, seed):
    """Dense (CONTEXT, channels, K) causal weights: tap j of a kernel sits at offset j*dilation."""
    rng = np.random.default_rng(2000+seed)
    w = np.zeros((CONTEXT, channels, K), np.float32); bias = rng.uniform(-1, 1, K).astype(np.float32)
    spec = []
    for k in range(K):
        L = int(rng.choice([7, 9, 11]))
        nch = int(min(channels, max(1, np.floor(2**rng.uniform(0, np.log2(channels+1))))))
        ch = rng.choice(channels, nch, replace=False)
        dil = int(np.floor(2**rng.uniform(0, np.log2((CONTEXT-1)/(L-1)))))
        weights = rng.standard_normal((L, nch)); weights -= weights.mean()
        for j in range(L):
            w[j*dil, ch, k] = weights[j]
        spec.append((L, nch, dil))
    return w, bias, spec


def trailing_max(a, window):
    """max over rows [t-window+1, t] (fewer at the start); window a power of two."""
    m = a.copy(); s = 1
    while s < window:
        shifted = np.full_like(m, -np.inf); shifted[s:] = m[:-s]
        m = np.maximum(m, shifted); s *= 2
    return m


def rocket(P, cfg, seed):
    K = cfg['width']//2
    p = P.p
    # Resolved-target channel: latest label dated <= date-35 days within the asset (causal at the row).
    known = np.full(len(p), np.nan)
    for a, g in p[['date', TARGET]].groupby(P.assets, sort=False):
        g = g.sort_values('date'); lab = g.dropna(subset=[TARGET])
        if not len(lab):
            continue
        cut = g.date.to_numpy()-np.timedelta64(N.WALL, 'D')
        j = np.searchsorted(lab.date.to_numpy(), cut, side='right')-1
        known[g.index.to_numpy()] = np.where(j >= 0, lab[TARGET].to_numpy()[np.maximum(j, 0)], np.nan)
    chans = np.column_stack([p[P.features].to_numpy(float)-.5, known-.5])
    chans = np.nan_to_num(chans, nan=0.).astype(np.float32)
    w, bias, spec = rocket_kernels(K, chans.shape[1], seed)
    wflat = w.reshape(CONTEXT*chans.shape[1], K)
    z = np.zeros((len(P.cov_idx), 2*K), np.float32)
    for a, g in p.groupby(P.assets, sort=False):
        idx = g.sort_values('date').index.to_numpy()
        cov = P.covered[idx]
        if not cov.any():
            continue
        x = np.vstack([np.zeros((CONTEXT-1, chans.shape[1]), np.float32), chans[idx]])
        win = np.lib.stride_tricks.sliding_window_view(x, CONTEXT, axis=0)      # (T, C, CONTEXT)
        u = np.ascontiguousarray(win[:, :, ::-1].transpose(0, 2, 1)).reshape(len(idx), -1)  # offset-major
        conv = u@wflat+bias                                                       # (T, K)
        count = np.minimum(np.arange(1, len(idx)+1), CONTEXT)[:, None]
        pos = np.cumsum(conv > 0, axis=0, dtype=np.float64)
        pos[CONTEXT:] -= pos[:-CONTEXT].copy()
        ppv = pos/count
        mx = trailing_max(conv, CONTEXT)
        z[P.pos[idx[cov]]] = np.hstack([ppv[cov], mx[cov]]).astype(np.float32)
    return z, dict(kernels=K, channels=int(chans.shape[1]), context=CONTEXT,
                   lengths=np.bincount([s[0] for s in spec]).tolist(), max_dilation=int(max(s[2] for s in spec)))


def standardise(z, P, phase):
    fit = P.pos[P.fit_rows(phase)]
    m = z[fit].mean(0, dtype=np.float64); s = z[fit].std(0, dtype=np.float64)
    const = s < N.FLOOR
    out = ((z-m.astype(np.float32))/np.where(const, 1., s).astype(np.float32)).astype(np.float32)
    out[:, const] = 0
    return out, int(const.sum())


# ----------------------------------------------------------------------------- heads

def per_asset(z, P, phase, head, selected=None):
    """E206 solve_assets with valid = covered rows; C uses E206's concat kernel construction."""
    fit, query = P.fit_rows(phase), P.query_rows(phase)
    if head == 'C':
        kernel = np.zeros((P.n_steps, P.n_steps))
        for a in P.vocabulary():
            idx = np.flatnonzero(P.covered & (P.assets == a))
            x = np.asarray(z[P.pos[idx]], np.float64)
            kernel[np.ix_(P.steps[idx], P.steps[idx])] += x@x.T
    result = np.full(len(P.p), np.nan); chosen = {}
    for asset, g in P.p.groupby('ucid', sort=True):
        gi = g.index.to_numpy()
        fi, vi = gi[fit[gi]], gi[query[gi]]
        if len(fi) < 60 or not len(vi) or (phase == 'selection' and np.isfinite(P.y[vi]).sum() < 20):
            continue
        if phase == 'final' and str(asset) not in selected:
            continue
        if head == 'C':
            ft, qt = P.steps[fi], P.steps[vi]
            ktt, kqt = kernel[np.ix_(ft, ft)], kernel[np.ix_(qt, ft)]
        else:
            tr = np.asarray(z[P.pos[fi]], np.float64); te = np.asarray(z[P.pos[vi]], np.float64)
            ktt, kqt = tr@tr.T, te@tr.T
        alphas = N.ALPHAS if phase == 'selection' else [selected[str(asset)]['alpha']]
        pred, _ = N.dual_ridge(ktt, kqt, P.y[fi], alphas)
        if phase == 'selection':
            t = P.y[vi]; good = np.isfinite(t)
            loss = ((pred[good]-t[good, None])**2).mean(0); j = int(np.argmin(loss))
            chosen[str(asset)] = dict(alpha=float(alphas[j]), mse=float(loss[j]), n_train=len(fi),
                                      boundary=bool(j in (0, len(alphas)-1)))
        else:
            j = 0
        result[vi] = pred[:, j]
    return result, chosen


def pooled_fe(z, P, phase, alpha=None):
    """Pooled ridge on within-asset demeaned rows; asset effect = asset's fit-row label mean (unpenalised)."""
    fit, query = P.fit_rows(phase), P.query_rows(phase)
    D = z.shape[1]; G = np.zeros((D, D)); r = np.zeros(D); effects = {}
    for asset, g in P.p.groupby('ucid', sort=True):
        fi = g.index.to_numpy()[fit[g.index.to_numpy()]]
        if len(fi) < 60:
            continue
        x = np.asarray(z[P.pos[fi]], np.float64); m = x.mean(0); yb = P.y[fi].mean()
        x -= m; G += x.T@x; r += x.T@(P.y[fi]-yb); effects[asset] = (m, yb)
    s, v = np.linalg.eigh(G); proj = v.T@r
    alphas = FE_ALPHAS if alpha is None else np.array([alpha])
    coefs = v@(proj[:, None]/(np.maximum(s, 0)[:, None]+alphas[None, :]))
    result = np.full((len(P.p), len(alphas)), np.nan)
    for asset, g in P.p.groupby('ucid', sort=True):
        if asset not in effects:
            continue
        vi = g.index.to_numpy()[query[g.index.to_numpy()]]
        if not len(vi):
            continue
        m, yb = effects[asset]
        result[vi] = (np.asarray(z[P.pos[vi]], np.float64)-m)@coefs+yb
    if alpha is not None:
        return result[:, 0], dict(alpha=float(alpha))
    q = np.flatnonzero(query & np.isfinite(P.y) & np.isfinite(result[:, 0]))
    loss = ((result[q]-P.y[q, None])**2).mean(0); j = int(np.argmin(loss))
    return result[:, j], dict(alpha=float(alphas[j]), mse=float(loss[j]), boundary=bool(j in (0, len(alphas)-1)),
                              n_fit_assets=len(effects))


def fit(config):
    cfg = parse(config); P = Panel()
    for seed in SEEDS:
        todo = [h for h in HEADS if not (ROOT/'fits'/f'{config}_{h}_s{seed}'/'COMPLETE.json').exists()]
        if not todo:
            continue
        started = time.time()
        raw, info = (rff if cfg['kind'] == 'rff' else rocket)(P, cfg, seed)
        print(config, seed, 'representation', raw.shape, f'{time.time()-started:.0f}s', flush=True)
        for head in todo:
            dest = ROOT/'fits'/f'{config}_{head}_s{seed}'
            t0 = time.time()
            try:
                record = dict(config=config, head=head, seed=seed, representation=info, **cfg)
                for phase in ['selection', 'final']:
                    z = raw
                    if cfg['kind'] == 'rocket':
                        z, record[f'constant_columns_{phase}'] = standardise(raw, P, phase)
                    if head == 'FE':
                        if phase == 'selection':
                            _, sel = pooled_fe(z, P, phase); record['selection'] = sel
                        else:
                            pred, _ = pooled_fe(z, P, phase, sel['alpha'])
                    else:
                        if phase == 'selection':
                            _, sel = per_asset(z, P, phase, head)
                            if not sel:
                                raise RuntimeError('no eligible validation assets')
                            record['selection'] = dict(assets=len(sel), mean_asset_mse=float(np.mean([v['mse'] for v in sel.values()])),
                                                       boundary_share=float(np.mean([v['boundary'] for v in sel.values()])),
                                                       alphas=pd.Series([v['alpha'] for v in sel.values()]).value_counts().sort_index().to_dict())
                        else:
                            pred, _ = per_asset(z, P, phase, head, sel)
                    del z
                out = P.p.loc[P.p.test, ['row', 'symbol', 'ucid', 'date', TARGET, 'meta_model']].copy()
                out['prediction'] = pred[P.p.test.to_numpy()]
                parquet(dest/'predictions.parquet', out)
                record.update(predictions=int(np.isfinite(out.prediction).sum()), seconds=time.time()-t0, time=time.time())
                save(dest/'COMPLETE.json', json.loads(json.dumps(record, default=str)))
                print('FIT COMPLETE', dest.name, f"{record['seconds']:.0f}s", flush=True)
            except Exception as error:
                save(dest/'FAILED.json', dict(error=str(error), traceback=traceback.format_exc(), time=time.time()))
                raise
        del raw


# ----------------------------------------------------------------------------- scoring

def summary(s):
    from src.analysis.btc_regimes import bear_summary
    pay = s['payout']; corr = s['corr']
    cc = np.r_[0., corr.cumsum()]; cp = np.r_[0., pay.cumsum()]
    ddp = float((np.maximum.accumulate(cp)-cp).max())
    return dict(corr=corr.mean(), mmc=s.mmc.mean(), **{'c.sharpe': corr.mean()/corr.std(ddof=0),
                'dd(corr)': float((np.maximum.accumulate(cc)-cc).max()), 'payout': pay.mean(),
                'p.sharpe': pay.mean()/pay.std(ddof=0), 'dd(pay)': ddp, 'calmar': pay.mean()/ddp if ddp > 0 else np.nan,
                'burn(d)': int((pay < 0).sum())}, n=len(s))


# ----------------------------------------------------------------------------- E257: non-C ensembles

def ensembles(table, meta, ranks, base, dates, pay, bears, newey_west, plt, shade_bears):
    """E257: equal-weight within-date rank blends of every non-C row; exhaustive 2-3 screen, pre-specified, split half."""
    from itertools import combinations
    from src.analysis.btc_regimes import bear_summary
    cand = [n for n in ranks.columns if table.loc[n, 'head'] != 'C']
    K = len(cand); idx = {n: i for i, n in enumerate(cand)}
    tsfm = [m for m in RECOMMENDED]
    pre = {f'all {len(cand)} non-C rows': cand,
           'TSFM FE (4)': [f'tsfm_{m}_FE' for m in tsfm],
           'TSFM A (4)': [f'tsfm_{m}_A' for m in tsfm],
           'TSFM A + FE (8)': [f'tsfm_{m}_{h}' for m in tsfm for h in ['A', 'FE']],
           'TSFM FE + per-asset mean': [f'tsfm_{m}_FE' for m in tsfm]+['asset_mean'],
           'TSFM FE + per-asset mean + momentum ridge': [f'tsfm_{m}_FE' for m in tsfm]+['asset_mean', 'momentum_ridge'],
           'chronos2 FE + t0 FE': ['tsfm_chronos2_FE', 'tsfm_t0_FE'],
           'RFF A (12)': [n for n in cand if n.startswith('rff') and n.endswith('_A')],
           'ROCKET A (3)': [n for n in cand if n.startswith('rocket') and n.endswith('_A')],
           'TSFM FE + RFF A (16)': [f'tsfm_{m}_FE' for m in tsfm]+[n for n in cand if n.startswith('rff') and n.endswith('_A')],
           'E258 all (42)': [n for n in cand if n.startswith('e258_')],
           'E258 per-asset A (18)': [n for n in cand if n.startswith('e258_') and n.endswith('_A')],
           'E258 FE + EMB (24)': [n for n in cand if n.startswith('e258_') and not n.endswith('_A')],
           'E258 lgb FE (6)': [n for n in cand if n.startswith('e258_') and n.endswith('_lgb_FE')],
           'ridge FE + lgb FE + tabnet FE + mlp FE, TSFMs (16)': [f'tsfm_{m}_FE' for m in tsfm]+[f'e258_{m}_{l}_FE' for m in tsfm for l in ['lgb', 'tabnet', 'mlp']]}
    combos = [(i,) for i in range(K)]+list(combinations(range(K), 2))+list(combinations(range(K), 3))
    labels = [' + '.join(cand[i] for i in c) for c in combos]
    for name, members in pre.items():
        combos.append(tuple(sorted(idx[m] for m in members))); labels.append('[pre] '+name)
    M = np.zeros((K, len(combos)))
    for j, c in enumerate(combos):
        M[list(c), j] = 1./len(c)
    info = base.set_index('row').loc[ranks.index, ['date', TARGET, 'meta_model']]
    X = ranks[cand].to_numpy(float); day = info.date.to_numpy()
    corr, mmc, kept = [], [], []
    for d in np.unique(day):
        r = np.flatnonzero(day == d)
        f = np.isfinite(info[TARGET].to_numpy()[r]) & np.isfinite(info.meta_model.to_numpy()[r])
        if f.sum() < 10:
            continue
        c_, m_ = E.matrix_scores(X[r[f]]@M, info[TARGET].to_numpy()[r[f]], info.meta_model.to_numpy()[r[f]])
        corr.append(np.nan_to_num(c_, nan=0.)); mmc.append(m_); kept.append(d)
    kept = pd.DatetimeIndex(pd.to_datetime(kept)); assert len(kept) == len(dates) and (kept == pd.DatetimeIndex(dates)).all()
    corr, mmc = np.array(corr), np.array(mmc); payout = .1*corr+mmc
    parity = max(float(np.abs(payout[:, idx[n]]-pay[n].to_numpy()).max()) for n in cand)
    assert parity < 1e-9, parity
    def stats(j):
        s = pd.DataFrame(dict(corr=corr[:, j], mmc=mmc[:, j], payout=payout[:, j]), index=kept)
        return dict(**summary(s), **bear_summary(s, bears))
    means = payout.mean(0); single = np.array([len(c) == 1 for c in combos])
    best_single = int(np.argmax(np.where(single, means, -np.inf)))
    am = idx['asset_mean']
    def deltas(j):
        a = newey_west(payout[:, j]-payout[:, am], lag=20); b = newey_west(payout[:, j]-payout[:, best_single], lag=20)
        return {'dpay vs mean': a[0], 't vs mean': a[1], 'dpay vs best single': b[0], 't vs best single': b[1]}
    screen = np.flatnonzero(~single & ~np.array([l.startswith('[pre]') for l in labels]))
    top = screen[np.argsort(-means[screen], kind='stable')[:20]]
    rows = lambda js: pd.DataFrame([dict(blend=labels[j], size=len(combos[j]), **stats(j), **deltas(j)) for j in js])
    top_t = rows(top); pre_t = rows([labels.index('[pre] '+n) for n in pre]).sort_values('payout', ascending=False)
    singles_t = rows([best_single, am])
    # Split half: choose on the first half of dates, score on the second.
    h = len(kept)//2; m1, m2 = payout[:h].mean(0), payout[h:].mean(0)
    pick_b = screen[int(np.argmax(m1[screen]))]; pick_s = int(np.argmax(np.where(single, m1, -np.inf)))
    split = []
    for what, j in [('best 2-3 blend on H1', pick_b), ('best single non-C row on H1', pick_s), ('per-asset mean', am)]:
        split.append(dict(choice=what, blend=labels[j], H1_payout=m1[j], H2_payout=m2[j]))
    dd, tt = newey_west(payout[h:, pick_b]-payout[h:, pick_s], lag=20)
    d2, t2 = newey_west(payout[h:, pick_b]-payout[h:, am], lag=20)
    split_t = pd.DataFrame(split).sort_values('H2_payout', ascending=False)
    for t_, f in [(top_t, 'E257_top_blends.csv'), (pre_t, 'E257_prespecified.csv'), (split_t, 'E257_split_half.csv')]:
        t_.to_csv(ROOT/f, index=False)
    pd.DataFrame({'blend': labels, 'size': [len(c) for c in combos], 'payout': means, 'corr': corr.mean(0), 'mmc': mmc.mean(0)}
                 ).sort_values('payout', ascending=False).to_csv(ROOT/'E257_all_blends.csv', index=False)
    # Figure: top-3 in-sample blends, best pre-specified, split-half pick, best single, per-asset mean.
    best_pre = labels.index(pre_t.blend.iloc[0])
    lines = [(top[0], '-', 2.2), (top[1], '-', 1.6), (top[2], '-', 1.2), (best_pre, '-.', 1.6), (pick_b, '--', 1.6),
             (best_single, ':', 1.6), (am, ':', 1.2)]
    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained'); seen = set()
    for (j, ls, lw), col in zip(lines, plt.get_cmap('tab10').colors):
        if j in seen:
            continue
        seen.add(j); ax.plot(kept, payout[:, j].cumsum(), ls=ls, lw=lw, color=col, label=f'{labels[j]}  ({means[j]:.4f})')
    shade_bears(ax, bears, kept.min(), kept.max()); ax.axvline(kept[h], color='grey', lw=.8)
    ax.set(title='E257 non-C rank blends: cumulative payout (grey line = split-half boundary; shaded = BTC-USD bear markets)',
           xlabel='Date', ylabel='Cumulative payout'); ax.grid(alpha=.2)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.08), ncol=1, fontsize=8)
    fig.savefig(ROOT/'E257_ensembles_cumulative_payout.png', dpi=160); plt.close(fig)
    cols = ['blend', 'size', 'corr', 'mmc', 'payout', 'p.sharpe', 'dd(pay)', 'bear_payout_sharpe', 'bear_payout_maxdd', 'calmar', 'burn(d)',
            'dpay vs mean', 't vs mean', 'dpay vs best single', 't vs best single']
    ren = {'bear_payout_sharpe': 'bear p.sharpe', 'bear_payout_maxdd': 'bear dd(pay)'}
    tab = lambda t_: t_[cols].rename(columns=ren).to_html(index=False, float_format=lambda x: f'{x:.4f}')
    html = ('<h2>E257 - ensembles without head C</h2><p>Candidate pool: the '+str(K)+' rows whose head is not C (TSFM A and FE, RFF and ROCKET '
            'A and FE as 5-seed means, the 42 E258 lgb / tabnet / mlp rows, the momentum ridge, the per-asset mean). Blend = equal-weight average of within-date prediction ranks, '
            f'scored on the same common rows and dates (single rows reproduce the table to {parity:.1e}). '
            f'{len(screen):,} exhaustive 2- and 3-member blends plus {len(pre)} pre-specified. '
            f'Best single non-C row: {labels[best_single]} ({means[best_single]:.4f}). dpay / t: paired NW20 against the per-asset mean and against that best single. '
            'The screen ranks on the window it is scored on, so its top rows are upper bounds; the split-half check is the number to read.</p>'
            '<h3>Split half (choose on the first half of dates, score on the second)</h3>'
            + split_t.to_html(index=False, float_format=lambda x: f'{x:.4f}')
            + f'<p>H2 paired NW20: chosen blend minus chosen single {dd:+.4f} (t {tt:+.2f}); chosen blend minus per-asset mean {d2:+.4f} (t {t2:+.2f}).</p>'
            '<h3>Pre-specified blends, by payout</h3>'+tab(pre_t)
            + '<h3>Top 20 of the exhaustive 2-3 member screen (in-sample), by payout</h3>'+tab(top_t)
            + '<h3>Cumulative payout</h3><img style="width:100%" src="E257_ensembles_cumulative_payout.png">')
    summary_out = dict(K=K, screen=len(screen), parity=parity, best_single=labels[best_single], top=labels[top[0]], top_payout=float(means[top[0]]),
                       split_blend=labels[pick_b], split_single=labels[pick_s], h2_blend=float(m2[pick_b]), h2_single=float(m2[pick_s]),
                       h2_mean=float(m2[am]), h2_t_vs_single=float(tt), h2_t_vs_mean=float(t2))
    return html, summary_out, pre_t, top_t, split_t


def score(wait):
    jobs = [f'{c}_{h}_s{s}' for c in CONFIGS for h in HEADS for s in SEEDS]
    while wait:
        done = [(ROOT/'fits'/j/'COMPLETE.json').exists() for j in jobs]
        failed = [j for j in jobs if (ROOT/'fits'/j/'FAILED.json').exists() and not (ROOT/'fits'/j/'COMPLETE.json').exists()]
        e258 = [(E258_ROOT/'fits'/f'{r}_{m}_{h}'/'COMPLETE.json').exists() for r in E258_REPS for m, h in E258_HEADS]
        if all(done) and all(e258):
            break
        if failed and all(d or j in failed for d, j in zip(done, jobs)):
            raise RuntimeError('Fits failed: '+', '.join(failed))
        time.sleep(300)
    import e245_dim_norm as R                            # E206 scorer replay, line for line
    from src.analysis.cross_target import newey_west
    from src.analysis.btc_regimes import bear_periods, bear_summary, describe, shade_bears
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base = pd.read_parquet(E206/'momentum_baseline.parquet')
    common = R.common_rows()
    streams, meta, preds_by = {}, {}, {}
    # References: E206 recommended design-C TSFM rows (stored scores, replayed to parity), momentum ridge,
    # per-asset historical mean of final-fit common labels.
    grid = {(c['model'], c['standardization'], c['design']): c['id'] for c in json.loads((E206/'grid.json').read_text())}
    parity = 0.
    for model, norm in RECOMMENDED.items():
        cid = grid[(model, norm, 'C')]
        stored = pd.read_parquet(E206/'scores'/f'{cid}_common.parquet').set_index('date')
        tsfm_pred = pd.read_parquet(E206/'fits'/cid/'predictions.parquet')
        replay = R.daily_scores(tsfm_pred, base, common)
        preds_by[f'tsfm_{model}'] = tsfm_pred.set_index('row').prediction
        parity = max(parity, float(np.abs(replay[['corr', 'mmc']].to_numpy()-stored[['corr', 'mmc']].to_numpy()).max()))
        streams[f'tsfm_{model}'] = replay; meta[f'tsfm_{model}'] = dict(group='E206 TSFM', head='C', label=f'{model} | {norm} | C (E206)')
    assert parity < 1e-12, parity
    for model, norm in RECOMMENDED.items():               # E206 design A and E250 FE rows for the head comparison
        heads = {'A': E206/'fits'/grid[(model, norm, 'A')]/'predictions.parquet', 'FE': ROOT/'fits'/f'tsfm_{model}_FE'/'predictions.parquet'}
        for h, path in heads.items():
            f = pd.read_parquet(path)
            missing = len(common-set(f.loc[np.isfinite(f.prediction), 'row']))
            if missing:
                raise RuntimeError(f'tsfm {model} {h} misses {missing} common rows')
            streams[f'tsfm_{model}_{h}'] = R.daily_scores(f, base, common); preds_by[f'tsfm_{model}_{h}'] = f.set_index('row').prediction
            meta[f'tsfm_{model}_{h}'] = dict(group='E206 TSFM', head=h, label=f'{model} | {norm} | {h} ({"E206" if h == "A" else "E250"})')
    for rep in E258_REPS:                                 # E258: lgb / tabnet / mlp tuned from scratch on the same representations
        for m, h in E258_HEADS:
            f = pd.read_parquet(E258_ROOT/'fits'/f'{rep}_{m}_{h}'/'predictions.parquet')
            missing = len(common-set(f.loc[np.isfinite(f.prediction), 'row']))
            if missing:
                raise RuntimeError(f'E258 {rep} {m} {h} misses {missing} common rows')
            name = f'e258_{rep}_{m}_{h}'
            streams[name] = R.daily_scores(f, base, common); preds_by[name] = f.set_index('row').prediction
            meta[name] = dict(group=f'E258 {m}', head=h, label=f'{rep} | {m} | {h} (E258)')
    streams['momentum_ridge'] = R.daily_scores(base[['row', 'prediction']], base, common)
    preds_by['momentum_ridge'] = base.set_index('row').prediction
    meta['momentum_ridge'] = dict(group='reference', head='A', label='momentum ridge, 33 bins (E206)')
    P = Panel(); fitm = P.fit_rows('final')
    means = pd.Series(P.y[fitm]).groupby(P.assets[fitm]).mean()
    pm = base[['row', 'ucid']].assign(prediction=base.ucid.map(means).to_numpy(float))
    streams['asset_mean'] = R.daily_scores(pm, base, common)
    preds_by['asset_mean'] = pm.set_index('row').prediction
    meta['asset_mean'] = dict(group='reference', head='-', label='per-asset historical mean')
    seed_rows = []
    for c in CONFIGS:
        for h in HEADS:
            preds = []
            for s in SEEDS:
                f = pd.read_parquet(ROOT/'fits'/f'{c}_{h}_s{s}'/'predictions.parquet')
                missing = len(common-set(f.loc[np.isfinite(f.prediction), 'row']))
                if missing:
                    raise RuntimeError(f'{c}_{h}_s{s} misses {missing} common rows; refusing a smaller sample')
                ds = R.daily_scores(f, base, common); ds['payout'] = .1*ds['corr']+ds.mmc
                sel = json.loads((ROOT/'fits'/f'{c}_{h}_s{s}'/'COMPLETE.json').read_text())['selection']
                seed_rows.append(dict(config=c, head=h, seed=s, **summary(ds),
                                      boundary=float(sel['boundary_share'] if 'boundary_share' in sel else sel['boundary'])))
                preds.append(f.set_index('row').prediction)
            avg = pd.concat(preds, axis=1).mean(axis=1).rename('prediction').reset_index()
            name = f'{c}_{h}'
            streams[name] = R.daily_scores(avg, base, common)
            preds_by[name] = avg.set_index('row').prediction
            meta[name] = dict(group='ROCKET' if c.startswith('rocket') else 'RFF', head=h, label=f'{c} | {h} (5-seed mean)')
    dates = None
    for s in streams.values():
        dates = s.index if dates is None else dates.intersection(s.index)
    dates = dates.sort_values()
    ref_n = streams['momentum_ridge'].loc[dates, 'n'].to_numpy()
    bears = bear_periods(); pay = {}; rows = []
    for name, s in streams.items():
        s = s.loc[dates].copy(); np.testing.assert_array_equal(s.n.to_numpy(), ref_n)
        s['payout'] = .1*s['corr']+s.mmc; pay[name] = s.payout
        rows.append(dict(tag=name, **meta[name], **summary(s), **bear_summary(s, bears)))
    table = pd.DataFrame(rows).set_index('tag')
    seeds = pd.DataFrame(seed_rows)
    sd = seeds.groupby(['config', 'head']).agg(std=('payout', 'std'), lo=('payout', 'min'), hi=('payout', 'max'), boundary=('boundary', 'mean'))
    for (c, h), r in sd.iterrows():
        table.loc[f'{c}_{h}', ['seed_payout_sd', 'seed_payout_min', 'seed_payout_max', 'alpha_boundary']] = [r['std'], r['lo'], r['hi'], r['boundary']]
    # E206 TSFM rows: share of per-asset alphas at either end of the same 33-value grid.
    for model, norm in RECOMMENDED.items():
        sel = json.loads((E206/'fits'/grid[(model, norm, 'C')]/'validation_selection.json').read_text())['assets']
        a = np.array([r['alpha'] for r in sel])
        table.loc[f'tsfm_{model}', 'alpha_boundary'] = float(np.mean((a <= N.ALPHAS[0]) | (a >= N.ALPHAS[-1])))
        a = np.array([r['alpha'] for r in json.loads((E206/'fits'/grid[(model, norm, 'A')]/'validation_selection.json').read_text())['assets']])
        table.loc[f'tsfm_{model}_A', 'alpha_boundary'] = float(np.mean((a <= N.ALPHAS[0]) | (a >= N.ALPHAS[-1])))
        table.loc[f'tsfm_{model}_FE', 'alpha_boundary'] = float(json.loads((ROOT/'fits'/f'tsfm_{model}_FE'/'COMPLETE.json').read_text())['selection']['boundary'])
    for name in table.index:                              # Q2 + general: every row vs the momentum ridge
        if name != 'momentum_ridge':
            m, t = newey_west((pay[name]-pay['momentum_ridge']).to_numpy(), lag=20)
            table.loc[name, ['dpay_vs_momentum', 't_vs_momentum']] = [m, t]
    q1 = []                                               # Q1: each TSFM row minus each random control, head C
    for model in RECOMMENDED:
        for c in CONFIGS:
            m, t = newey_west((pay[f'tsfm_{model}']-pay[f'{c}_C']).to_numpy(), lag=20)
            q1.append(dict(tsfm=model, control=c, dpay=m, t=t))
    q1 = pd.DataFrame(q1)
    table = table.sort_values('payout', ascending=False, kind='stable')
    ROOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT/'E249_table.csv'); seeds.to_csv(ROOT/'E249_seed_scores.csv', index=False)
    q1.to_csv(ROOT/'E249_q1_tsfm_minus_random.csv', index=False)
    daily = pd.DataFrame(pay).loc[:, table.index]; daily.to_csv(ROOT/'E249_daily_payout.csv', index_label='date')
    # Figures: cumulative payout, references + best row of each group x head.
    pick = list(table[(table.group == 'reference') | ((table.group == 'E206 TSFM') & (table['head'] == 'C'))].index)
    for (g, h), sub in table[table.group.isin(['RFF', 'ROCKET'])].groupby(['group', 'head']):
        pick.append(sub.index[0])
    fig, ax = plt.subplots(figsize=(15, 9), layout='constrained')
    palette = plt.get_cmap('tab20')(np.linspace(0, 1, len(pick)))
    for color, name in zip(palette, pick):
        rnd = meta[name]['group'] in ['RFF', 'ROCKET']
        ax.plot(daily.index, daily[name].cumsum(), color=color, lw=2.4 if rnd else 1.2, ls='-' if rnd else '--',
                label=meta[name]['label'])
    shade_bears(ax, bears, daily.index.min(), daily.index.max())
    ax.set(title='E249 cumulative payout: best random-feature row per group x head (solid) vs references (dashed); shaded = BTC-USD bear markets',
           xlabel='Date', ylabel='Cumulative payout (0.1 CORR + proxy MMC)')
    ax.grid(alpha=.2); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.08), ncol=3, fontsize=8)
    fig.savefig(ROOT/'E249_cumulative_payout.png', dpi=160); plt.close(fig)
    # Payout by width, per head and representation family (5-seed mean).
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained', sharey=True)
    for ax, h in zip(axes, HEADS):
        for c0 in sorted({c.rsplit('_d', 1)[0] for c in CONFIGS}):
            ys = [table.loc[f'{c0}_d{d}_{h}', 'payout'] for d in WIDTHS]
            ax.plot(WIDTHS, ys, marker='o', label=c0)
        for ref, ls in [('momentum_ridge', '--'), ('asset_mean', ':')]:
            ax.axhline(table.loc[ref, 'payout'], color='k', ls=ls, lw=1, label=meta[ref]['label'])
        for model in RECOMMENDED:
            ax.axhline(table.loc[f'tsfm_{model}', 'payout'], color='grey', lw=.8, alpha=.7)
        ax.set_xscale('log', base=2); ax.set_title(f'head {h}'); ax.set_xlabel('representation width D'); ax.grid(alpha=.2)
    axes[0].set_ylabel('payout'); axes[0].legend(fontsize=7)
    fig.suptitle('Payout vs width (grey lines = E206 recommended TSFM rows, design C)')
    fig.savefig(ROOT/'E249_payout_vs_width.png', dpi=160); plt.close(fig)
    # Head comparison: A / C / FE for every model (E206 TSFM, RFF, ROCKET), 5-seed means for the random rows.
    def row_of(model, h):
        return (f'tsfm_{model}' if h == 'C' else f'tsfm_{model}_{h}') if model in RECOMMENDED else f'{model}_{h}'
    families = [('E206 TSFM (recommended H)', list(RECOMMENDED)), ('RFF', [c for c in CONFIGS if c.startswith('rff')]),
                ('ROCKET', [c for c in CONFIGS if c.startswith('rocket')])]
    hcol = {'A': '#1f77b4', 'C': '#d62728', 'FE': '#2ca02c'}
    metrics = [('payout', 'payout'), ('corr', 'CORR'), ('mmc', 'MMC')]
    fig, axes = plt.subplots(len(metrics), 3, figsize=(18, 12), layout='constrained', sharey='row',
                             gridspec_kw=dict(width_ratios=[len(m) for _, m in families]))
    for i, (col, title) in enumerate(metrics):
        for j, (fam, models) in enumerate(families):
            ax = axes[i, j]; xs = np.arange(len(models))
            for k, h in enumerate(HEADS):
                ax.bar(xs+(k-1)*.27, [table.loc[row_of(m, h), col] for m in models], .27, color=hcol[h], label=f'head {h}')
            for ref, ls in [('asset_mean', ':'), ('momentum_ridge', '--')]:
                ax.axhline(table.loc[ref, col], color='k', ls=ls, lw=1, label=meta[ref]['label'])
            ax.axhline(0, color='grey', lw=.5)
            ax.set_xticks(xs, [m.replace('rff_', '').replace('rocket_', 'rocket ') for m in models], rotation=45 if len(models) > 4 else 0,
                          ha='right' if len(models) > 4 else 'center', fontsize=8)
            ax.grid(axis='y', alpha=.2)
            if i == 0:
                ax.set_title(fam)
            if j == 0:
                ax.set_ylabel(title)
    axes[0, 0].legend(fontsize=7, loc='lower left')
    fig.suptitle('Heads compared on every model: A = per-asset own representation, C = per-asset design-C concatenation, '
                 'FE = pooled ridge + asset fixed effects (dotted: per-asset mean, dashed: momentum ridge)')
    fig.savefig(ROOT/'E249_heads_by_model.png', dpi=160); plt.close(fig)
    # Per-asset heads (A, C) vs panel + asset fixed effects (FE): payout of every model, one box each.
    fam_of = lambda n: 'TSFM' if n.startswith('tsfm') else ('ROCKET' if n.startswith('rocket') else 'RFF')
    models_all = [m for _, ms in families for m in ms]
    box_rows = pd.DataFrame([dict(model=m, family=fam_of(row_of(m, h)), head=h, group='per-asset (A, C)' if h != 'FE' else 'panel + FE',
                                  payout=table.loc[row_of(m, h), 'payout']) for m in models_all for h in HEADS])
    groups = ['per-asset (A, C)', 'panel + FE']
    fig, ax = plt.subplots(figsize=(9, 7), layout='constrained')
    ax.boxplot([box_rows.loc[box_rows.group == g, 'payout'] for g in groups], positions=[0, 1], widths=.5, showmeans=True,
               medianprops=dict(color='k'), meanprops=dict(marker='D', markerfacecolor='w', markeredgecolor='k'), whis=(0, 100))
    marker = {'A': 'o', 'C': 's', 'FE': '^'}; fcol = {'TSFM': '#9467bd', 'RFF': '#1f77b4', 'ROCKET': '#ff7f0e'}
    jitter = np.random.default_rng(0)
    for (fam, h), sub in box_rows.groupby(['family', 'head']):
        x = (0 if h != 'FE' else 1)+jitter.uniform(-.12, .12, len(sub))
        ax.scatter(x, sub.payout, marker=marker[h], color=fcol[fam], alpha=.8, s=30, label=f'{fam} {h}', zorder=3)
    for ref, ls in [('asset_mean', ':'), ('momentum_ridge', '--')]:
        ax.axhline(table.loc[ref, 'payout'], color='k', ls=ls, lw=1, label=meta[ref]['label'])
    counts = box_rows.group.value_counts()
    ax.set_xticks([0, 1], [f'{g}\n(n = {counts[g]})' for g in groups]); ax.set_ylabel('payout (mean per date, 297 test dates)')
    ax.set_title('Payout of every model: per-asset heads vs one panel ridge with asset fixed effects\n(whiskers = min/max, diamond = mean)')
    ax.grid(axis='y', alpha=.2); ax.legend(fontsize=7, loc='lower right', ncol=2)
    fig.savefig(ROOT/'E249_box_perasset_vs_fe.png', dpi=160); plt.close(fig)
    box_rows.to_csv(ROOT/'E249_box_perasset_vs_fe.csv', index=False)
    box_stats = box_rows.groupby(['group', 'family']).payout.agg(['count', 'min', 'median', 'mean', 'max']).reset_index()
    box_stats = pd.concat([box_rows.groupby('group').payout.agg(['count', 'min', 'median', 'mean', 'max']).reset_index().assign(family='all'), box_stats])
    # Payout by representation: RFF, ROCKET and each TSFM, every head (A, C, FE) pooled in one box.
    rep_of = lambda m: m if m in RECOMMENDED else ('ROCKET' if m.startswith('rocket') else 'RFF')
    rep_order = ['RFF', 'ROCKET']+list(RECOMMENDED); rep_name = {'chronos2': 'Chronos-2', 't0': 't0', 'timestral': 'Timestral', 'tabpfnts': 'TabPFN-TS'}
    box_rep = box_rows.assign(representation=box_rows.model.map(rep_of))
    fig, ax = plt.subplots(figsize=(12, 7), layout='constrained')
    ax.boxplot([box_rep.loc[box_rep.representation == r, 'payout'] for r in rep_order], positions=range(len(rep_order)), widths=.55,
               showmeans=True, medianprops=dict(color='k'), meanprops=dict(marker='D', markerfacecolor='w', markeredgecolor='k'), whis=(0, 100))
    hcol2 = {'A': '#1f77b4', 'C': '#d62728', 'FE': '#2ca02c'}
    for h in HEADS:
        sub = box_rep[box_rep['head'] == h]
        x = sub.representation.map({r: i for i, r in enumerate(rep_order)}).to_numpy()+jitter.uniform(-.15, .15, len(sub))
        ax.scatter(x, sub.payout, marker=marker[h], color=hcol2[h], alpha=.8, s=32, label=f'head {h}', zorder=3)
    for ref, ls in [('asset_mean', ':'), ('momentum_ridge', '--')]:
        ax.axhline(table.loc[ref, 'payout'], color='k', ls=ls, lw=1, label=meta[ref]['label'])
    rc = box_rep.representation.value_counts()
    ax.set_xticks(range(len(rep_order)), [f'{rep_name.get(r, r)}\n(n = {rc[r]})' for r in rep_order])
    ax.set_ylabel('payout (mean per date, 297 test dates)')
    ax.set_title('Payout by representation, all heads pooled (whiskers = min/max, diamond = mean)')
    ax.grid(axis='y', alpha=.2); ax.legend(fontsize=8, loc='lower right')
    fig.savefig(ROOT/'E249_box_by_representation.png', dpi=160); plt.close(fig)
    rep_stats = box_rep.groupby(['representation', 'head']).payout.agg(['count', 'min', 'median', 'mean', 'max']).reset_index()
    rep_stats = pd.concat([box_rep.groupby('representation').payout.agg(['count', 'min', 'median', 'mean', 'max']).reset_index().assign(head='all'), rep_stats])
    rep_stats['representation'] = pd.Categorical(rep_stats.representation, rep_order)
    rep_stats = rep_stats.sort_values(['representation', 'head'], key=lambda c: c.map({'all': '0'}).fillna(c) if c.name == 'head' else c)
    rep_stats['representation'] = rep_stats.representation.astype(str).map(lambda r: rep_name.get(r, r))
    box_rep.to_csv(ROOT/'E249_box_by_representation.csv', index=False)
    hrows = []
    for fam, models in families:
        for m in models:
            r = dict(family=fam, model=m)
            for h in HEADS:
                r[f'payout {h}'] = table.loc[row_of(m, h), 'payout']
            for h in ['A', 'FE']:
                d, t = newey_west((pay[row_of(m, h)]-pay[row_of(m, 'C')]).to_numpy(), lag=20)
                r[f'{h}-C dpay (t)'] = f'{d:+.4f} ({t:+.2f})'
            d, t = newey_west((pay[row_of(m, 'FE')]-pay['asset_mean']).to_numpy(), lag=20)
            r['FE-mean dpay (t)'] = f'{d:+.4f} ({t:+.2f})'
            hrows.append(r)
    heads_table = pd.DataFrame(hrows); heads_table.to_csv(ROOT/'E249_heads_by_model.csv', index=False)
    # E258 section: nonlinear learners vs the ridge heads on the same representation.
    ridge_of = lambda rep, h: (f'tsfm_{rep}_{"FE" if h == "EMB" else h}' if rep in RECOMMENDED else f'{rep}_{"FE" if h == "EMB" else h}')
    rows258 = []
    for rep in E258_REPS:
        for m, h in E258_HEADS:
            n = f'e258_{rep}_{m}_{h}'; rr = ridge_of(rep, h)
            d1, t1 = newey_west((pay[n]-pay[rr]).to_numpy(), lag=20); d2, t2 = newey_west((pay[n]-pay['asset_mean']).to_numpy(), lag=20)
            sel = json.loads((E258_ROOT/'fits'/f'{rep}_{m}_{h}'/'COMPLETE.json').read_text())
            rows258.append(dict(representation=rep, learner=m, head=h, corr=table.loc[n, 'corr'], mmc=table.loc[n, 'mmc'],
                                payout=table.loc[n, 'payout'], **{'p.sharpe': table.loc[n, 'p.sharpe'], 'dd(pay)': table.loc[n, 'dd(pay)']},
                                ridge=rr, ridge_payout=table.loc[rr, 'payout'], **{'vs ridge dpay (t)': f'{d1:+.4f} ({t1:+.2f})',
                                'vs mean dpay (t)': f'{d2:+.4f} ({t2:+.2f})'}, config=json.dumps(sel.get('config'), default=str)))
    t258 = pd.DataFrame(rows258).sort_values('payout', ascending=False); t258.to_csv(ROOT/'E258_rows.csv', index=False)
    # Figure 1: per representation, payout of every learner x head next to the ridge heads.
    bars = [('ridge', 'A'), ('ridge', 'FE')]+E258_HEADS
    bcol = {'ridge': '#7f7f7f', 'lgb': '#2ca02c', 'tabnet': '#9467bd', 'mlp': '#1f77b4'}; hatch = {'A': '', 'FE': '//', 'EMB': 'xx'}
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout='constrained', sharey=True)
    for ax, rep in zip(axes.ravel(), E258_REPS):
        vals = [table.loc[ridge_of(rep, h) if m == 'ridge' else f'e258_{rep}_{m}_{h}', 'payout'] for m, h in bars]
        ax.bar(range(len(bars)), vals, color=[bcol[m] for m, _ in bars], hatch=None, edgecolor='k', lw=.4)
        for k, (m, h) in enumerate(bars):
            ax.patches[k].set_hatch(hatch[h])
        for ref, ls in [('asset_mean', ':'), ('momentum_ridge', '--')]:
            ax.axhline(table.loc[ref, 'payout'], color='k', ls=ls, lw=1)
        ax.axhline(0, color='grey', lw=.5)
        ax.set_xticks(range(len(bars)), [f'{m}\n{h}' for m, h in bars], fontsize=8); ax.set_title(rep); ax.grid(axis='y', alpha=.2)
    axes[0, 0].set_ylabel('payout'); axes[1, 0].set_ylabel('payout')
    fig.suptitle('E258: payout by learner and head on each representation (grey = ridge heads from E249/E250; hatching: none = per-asset A, // = FE, xx = asset embedding; '
                 'dotted = per-asset mean, dashed = momentum ridge)', fontsize=10)
    fig.savefig(ROOT/'E258_by_representation.png', dpi=160); plt.close(fig)
    # Figure 2: boxplot by learner, per-asset vs FE / embedding.
    pts = [dict(learner='ridge', head=h, payout=table.loc[ridge_of(rep, h), 'payout'], rep=rep) for rep in E258_REPS for h in ['A', 'FE']]
    pts += [dict(learner=m, head=h, payout=table.loc[f'e258_{rep}_{m}_{h}', 'payout'], rep=rep) for rep in E258_REPS for m, h in E258_HEADS]
    pts = pd.DataFrame(pts); pts['kind'] = np.where(pts['head'] == 'A', 'per-asset', np.where(pts['head'] == 'FE', 'panel + FE', 'panel + embedding'))
    cats = [(l, k) for l in ['ridge', 'lgb', 'tabnet', 'mlp'] for k in ['per-asset', 'panel + FE', 'panel + embedding'] if ((pts.learner == l) & (pts.kind == k)).any()]
    fig, ax = plt.subplots(figsize=(14, 7), layout='constrained')
    ax.boxplot([pts.loc[(pts.learner == l) & (pts.kind == k), 'payout'] for l, k in cats], positions=range(len(cats)), widths=.55, showmeans=True,
               medianprops=dict(color='k'), meanprops=dict(marker='D', markerfacecolor='w', markeredgecolor='k'), whis=(0, 100))
    rcol = dict(zip(E258_REPS, plt.get_cmap('tab10').colors))
    for i, (l, k) in enumerate(cats):
        sub = pts[(pts.learner == l) & (pts.kind == k)]
        for _, r in sub.iterrows():
            ax.scatter(i+jitter.uniform(-.15, .15), r.payout, color=rcol[r.rep], s=30, zorder=3, label=r.rep if i == 0 else None)
    for ref, ls in [('asset_mean', ':'), ('momentum_ridge', '--')]:
        ax.axhline(table.loc[ref, 'payout'], color='k', ls=ls, lw=1, label=meta[ref]['label'])
    ax.set_xticks(range(len(cats)), [f'{l}\n{k}' for l, k in cats], fontsize=9); ax.set_ylabel('payout'); ax.grid(axis='y', alpha=.2)
    ax.set_title('E258: payout by learner and fitting scheme, 6 representations each (points coloured by representation)')
    ax.legend(fontsize=7, loc='lower left', ncol=2)
    fig.savefig(ROOT/'E258_box_by_learner.png', dpi=160); plt.close(fig)
    box258 = pts.groupby(['learner', 'kind']).payout.agg(['count', 'min', 'median', 'mean', 'max']).reset_index()
    box258['learner'] = pd.Categorical(box258.learner, ['ridge', 'lgb', 'tabnet', 'mlp']); box258 = box258.sort_values(['learner', 'kind'])
    html258 = ('<h2>E258 - LightGBM, TabNet and MLP tuned from scratch on the same representations</h2><p>Six representations: the four TSFM '
               'states at their recommended H (the inputs of the E206/E250 rows) and RFF rbf / laplace, bandwidth x1, D = 1024 (seed 0; the ridge rows '
               'they are compared with are 5-seed means). Heads: A = one model per asset, one configuration shared by all assets and chosen on the '
               'mean per-asset 2024 validation MSE; FE = one pooled model on within-asset demeaned features and labels, plus the asset label mean; '
               'EMB = one pooled MLP with a learned asset embedding. No pooled model without asset effects. Random search over a fixed grid with '
               'early stopping on 2024 validation, refit on the final-fit rows. "vs ridge": paired NW20 payout delta against the ridge row with the '
               'same representation and head (EMB against ridge FE); "vs mean": against the per-asset historical mean.</p>'
               '<img style="width:100%" src="E258_by_representation.png">'
               '<img style="height:140mm" src="E258_box_by_learner.png">'+box258.to_html(index=False, float_format=lambda x: f'{x:.4f}')
               + '<h3>All E258 rows, by payout</h3>'
               + t258.drop(columns=['config']).to_html(index=False, float_format=lambda x: f'{x:.4f}')
               + '<h3>Chosen configurations</h3>'+t258[['representation', 'learner', 'head', 'config']].to_html(index=False))
    # Correlation heatmaps over every row, ordered references / TSFM / RFF / ROCKET, then head, then payout.
    gorder = {'reference': 0, 'E206 TSFM': 1, 'RFF': 2, 'ROCKET': 3, 'E258 lgb': 4, 'E258 tabnet': 5, 'E258 mlp': 6}
    horder = {'-': 0, 'A': 1, 'C': 2, 'FE': 3, 'EMB': 4}
    order = sorted(table.index, key=lambda n: (gorder[table.loc[n, 'group']], horder[table.loc[n, 'head']], -table.loc[n, 'payout']))
    test = base[base.row.isin(common) & base.date.isin(dates)][['row', 'date']].set_index('row')
    ranks = pd.DataFrame({n: preds_by[n].reindex(test.index) for n in order}).groupby(test.date.to_numpy()).rank(pct=True)
    assert not ranks.isna().any().any()
    mats = {'E249_corr_payout.png': (daily[order].corr(), f'Daily payout correlation ({len(dates)} test dates)'),
            'E249_corr_predictions.png': (ranks.corr(), f'Prediction correlation: within-date ranks pooled over {len(ranks):,} common test rows')}
    for fname, (mat, title) in mats.items():
        mat.to_csv(ROOT/fname.replace('.png', '.csv'))
        side = max(17, .19*len(order)); fig, ax = plt.subplots(figsize=(side, side*.88), layout='constrained')
        im = ax.imshow(mat.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(order)), order, rotation=90, fontsize=6.5); ax.set_yticks(range(len(order)), order, fontsize=6.5)
        cuts = np.flatnonzero(np.diff([gorder[table.loc[n, 'group']]*10+horder[table.loc[n, 'head']] for n in order]))+.5
        for c in cuts:
            ax.axhline(c, color='k', lw=.6); ax.axvline(c, color='k', lw=.6)
        for i in range(len(order) if len(order) <= 70 else 0):
            for j in range(len(order)):
                v = mat.iat[i, j]; ax.text(j, i, f'{v:.2f}'[1:] if 0 <= v < 1 else ('1' if v >= 1 else f'{v:.1f}'), ha='center', va='center',
                                           fontsize=4, color='w' if abs(v) > .6 else 'k')
        fig.colorbar(im, ax=ax, shrink=.6); ax.set_title(title+'; lines separate group x head blocks')
        fig.savefig(ROOT/fname, dpi=170); plt.close(fig)
    ens_html, ens_summary, ens_pre, ens_top, ens_split = ensembles(table, meta, ranks, base, dates, pay, bears, newey_west, plt, shade_bears)
    # HTML -> PDF
    cols = ['label', 'group', 'head', 'corr', 'mmc', 'c.sharpe', 'dd(corr)', 'payout', 'p.sharpe', 'dd(pay)',
            'bear_payout_sharpe', 'bear_payout_maxdd', 'calmar', 'burn(d)', 'n', 'seed_payout_sd', 'alpha_boundary', 'dpay_vs_momentum', 't_vs_momentum']
    names = {'alpha_boundary': 'alpha@edge', 'bear_payout_sharpe': 'bear p.sharpe', 'bear_payout_maxdd': 'bear dd(pay)', 'seed_payout_sd': 'seed sd(pay)',
             'dpay_vs_momentum': 'dpay vs mom', 't_vs_momentum': 't'}
    fmt = lambda x: f'{x:.4f}' if isinstance(x, float) else x
    def html_table(frame):
        return frame[cols].rename(columns=names).to_html(index=False, na_rep='', float_format=lambda x: f'{x:.4f}')
    piv = q1.assign(cell=[f'{d:+.4f} ({t:+.2f})' for d, t in zip(q1.dpay, q1.t)]).pivot(index='control', columns='tsfm', values='cell').loc[CONFIGS]
    nb = int(table.bear_n.iloc[0])
    best = {h: table[(table["head"] == h) & table.group.isin(['RFF', 'ROCKET'])].iloc[0] for h in HEADS}
    html = ('<html><head><meta charset="utf-8"><style>@page{size:A4 landscape;margin:12mm}body{font-family:sans-serif;margin:16px;font-size:12px}'
            'table{border-collapse:collapse;font-size:9.5px}td,th{border:1px solid #ccc;padding:2px 5px}</style></head><body>'
            '<h1>E249 - random-feature controls on momentum3: RFF and ROCKET through E206\'s heads</h1>'
            '<p><b>Questions.</b> Q1: does a pretrained TSFM state (E206) beat a random, untrained nonlinear projection of the same '
            'information at comparable width, through the same design-C per-asset dual ridge? Q2: does a kernel model on the 33 '
            'momentum3 bins beat the linear momentum ridge, with per-asset level controlled?</p>'
            '<p><b>Representations</b> (no weights trained). RFF: sqrt(2/D) cos(Wx+b) on the 33 bins minus 0.5; rbf (Gaussian W) or laplace '
            '(Cauchy W), lengthscale = 1x or 2x the median pairwise distance of training rows; D = 256, 1024, 4096. ROCKET: D/2 random causal '
            'dilated convolutions over each asset\'s own rows, 34 channels (33 bins and the label resolved by each date, 35-day wall), PPV and '
            'max over the trailing 256 rows, so it sees the same information as the TSFMs. 5 seeds per configuration; rows are 5-seed mean predictions. '
            '<b>Heads.</b> C: E206 per-asset dual ridge on the design-C concatenation over the training-asset vocabulary. A: per-asset dual ridge '
            'on the asset\'s own representation. FE: one pooled ridge with unpenalised asset fixed effects. Alpha on 2024 validation MSE, fresh final fit, '
            f'E206 splits, 35-day wall, E206 common training rows.</p><p><b>Sample.</b> E206\'s common test universe: {len(common):,} rows, '
            f'{len(dates)} dates (2025-01-01..2026-02-19); E206 rows replayed through this scorer to max |diff| {parity:.1e}. '
            'payout = 0.1 CORR + historical-meta proxy MMC per date; p.sharpe = mean/sd (ddof 0); dd = max fall of the cumulative series; '
            'calmar = mean payout / dd(pay); burn(d) = dates with negative payout (20-day targets overlap, so it counts time under water). '
            f'bear columns use the {nb} test dates inside BTC-USD falls of >= 20%: {describe(bears, dates.min(), dates.max())}. '
            'dpay / t: paired Newey-West (lag 20) daily-payout delta vs the momentum ridge. seed sd(pay): sd of the 5 single-seed payouts. alpha@edge: share of per-asset alphas at an end of E206\'s 33-value grid '
            '(1e-4..1e4; FE: whether the pooled alpha hit 1e-4 or 1e8, i.e. 1 = fully shrunk to asset means). The grid is kept identical to E206 so head C is matched; '
            'E206\'s own TSFM rows hit it for 70-80% of assets.</p>'
            '<h2>Headline</h2><ul>'
            + ''.join(f'<li>Head {h}: best random row {b.label}, payout {b.payout:.4f} (momentum ridge {table.loc["momentum_ridge", "payout"]:.4f}, '
                      f'dpay {b.dpay_vs_momentum:+.4f}, t {b.t_vs_momentum:+.2f}).</li>' for h, b in best.items())
            + ''.join(f'<li>{m} ({RECOMMENDED[m]}, C): payout {table.loc[f"tsfm_{m}", "payout"]:.4f}; beats '
                      f'{int(((q1.tsfm == m) & (q1.t >= 2)).sum())} and loses to {int(((q1.tsfm == m) & (q1.t <= -2)).sum())} of the 15 random '
                      'head-C controls at |t| >= 2.</li>' for m in RECOMMENDED)
            + '</ul><h2>All rows, by payout</h2>'+html_table(table)
            + '<h2>Q1 - TSFM row minus random control, head C: dpay (NW20 t)</h2>'+piv.to_html()
            + '<h2>Cumulative payout</h2><img style="width:100%" src="E249_cumulative_payout.png">'
            '<h2>Payout vs width</h2><img style="width:100%" src="E249_payout_vs_width.png">'
            '<h2>Heads compared on every model</h2><p>The same representation through the three heads. TSFM rows: E206 recommended H; '
            'A and C from E206, FE fitted by E250 on the same cached H (window E206 chose for C). Random rows are 5-seed mean predictions. '
            'A-C and FE-C: paired NW20 daily-payout delta against the same model\'s head C; FE-mean: against the per-asset historical mean.</p>'
            '<img style="width:100%" src="E249_heads_by_model.png">'
            + heads_table.to_html(index=False, float_format=lambda x: f'{x:.4f}') +
'<h2>Per-asset models vs panel + fixed effects</h2><p>Every model\'s test payout, grouped by how it was fitted. '
            'Per-asset: a separate ridge per coin, alpha tuned per coin on 2024 validation MSE, either on the coin\'s own representation (A) '
            'or on the design-C concatenation over the training coins (C). Panel + FE: one ridge over all coins with an unpenalised '
            'intercept per coin, one alpha tuned on pooled 2024 validation MSE. 19 models: 4 TSFMs (recommended H; A and C from E206, FE from E250), '
            '12 RFF and 3 ROCKET configurations (5-seed means). Points are coloured by family and shaped by head. Reference lines: per-asset historical mean (dotted) '
            'and momentum ridge (dashed).</p><img style="height:150mm" src="E249_box_perasset_vs_fe.png">'
            + box_stats.to_html(index=False, float_format=lambda x: f'{x:.4f}') + '<h2>Payout by representation</h2><p>The same 57 model rows grouped by representation instead of head: RFF (12 configurations '
            'x 3 heads), ROCKET (3 x 3) and each TSFM with its recommended H (3 heads each: A and C from E206, FE from E250). Points are coloured and shaped by head. '
            'With 3 points per TSFM, its box only shows the spread across heads.</p><img style="height:150mm" src="E249_box_by_representation.png">'
            + rep_stats.to_html(index=False, float_format=lambda x: f'{x:.4f}') + html258 + ens_html + '<h2>Correlation - daily payout</h2><p>Pearson correlation of the per-date payout series, every row, on the common test dates. '
            'Rows ordered references, E206 TSFM, RFF, ROCKET, E258 lgb / tabnet / mlp, then head, then payout.</p><img style="height:180mm" src="E249_corr_payout.png">'
            '<h2>Correlation - predictions</h2><p>Each row\'s predictions ranked within date, then correlated over all common test rows '
            '(close to the average within-date Spearman). Full test window. Matrices: E249_corr_payout.csv, E249_corr_predictions.csv.</p>'
            '<img style="height:180mm" src="E249_corr_predictions.png">'
            '<p>Descriptive comparison on a test window already inspected by E206-E248; pretrained checkpoints may overlap it. '
            'Development-only, no live-parity claim. Per-seed scores: E249_seed_scores.csv.</p></body></html>')
    page = ROOT/'E249_rff_momentum3_legacy.html'; page.write_text(html)
    subprocess.run(['ssh', '-o', 'BatchMode=yes', 'lovelace', '/home/danielco/miniconda3/bin/python3',
                    str(REPO/'src/analysis/html_pdf.py'), str(page)], check=True, timeout=900)
    save(ROOT/'COMPLETE.json', dict(rows=len(table), dates=len(dates), common_rows=len(common), parity=parity,
                                    report=str(page.with_suffix('.pdf')), time=time.time()))
    show = ['group', 'head', 'corr', 'mmc', 'payout', 'p.sharpe', 'dd(pay)', 'calmar', 'burn(d)', 'n', 'dpay_vs_momentum', 't_vs_momentum']
    print(table[show].to_string(float_format=lambda x: f'{x:.4f}'))
    print(piv.to_string())
    show = ['blend', 'size', 'corr', 'mmc', 'payout', 'p.sharpe', 'dd(pay)', 'calmar', 'dpay vs mean', 't vs mean', 'dpay vs best single', 't vs best single']
    print(ens_split.to_string(index=False)); print(ens_pre[show].to_string(index=False)); print(ens_top[show].head(10).to_string(index=False)); print(ens_summary)


# ----------------------------------------------------------------------------- E250: FE head on E206 TSFM states

def tsfm_window(model):
    """The window E206 selected for the recommended design-C row (126 when the standardization has none)."""
    cid = {(c['model'], c['standardization'], c['design']): c['id'] for c in json.loads((E206/'grid.json').read_text())}[(model, RECOMMENDED[model], 'C')]
    return cid, int(json.loads((E206/'fits'/cid/'validation_selection.json').read_text())['window'])


def fit_tsfm_fe(model):
    """E250: E249's pooled FE ridge on E206's cached normalized H (recommended standardization, design-C window)."""
    dest = ROOT/'fits'/f'tsfm_{model}_FE'
    if (dest/'COMPLETE.json').exists():
        return
    P = Panel(); cid, window = tsfm_window(model); t0 = time.time(); record = dict(study='E250', model=model, norm=RECOMMENDED[model], window=window, source=cid)
    for phase in ['selection', 'final']:
        path = E206_SCR/'normalizations'/model/RECOMMENDED[model]/f'{phase}_{window}'/'H.npy'
        z = np.asarray(np.load(path, mmap_mode='r')[P.cov_idx], np.float32)
        fitm = P.fit_rows(phase)
        bad = int((~np.isfinite(z[P.pos[np.flatnonzero(fitm)]])).any(axis=1).sum())
        if bad:
            raise RuntimeError(f'{model} {phase}: {bad} fit rows with non-finite H')
        if phase == 'selection':
            _, sel = pooled_fe(z, P, phase); record['selection'] = sel
        else:
            pred, _ = pooled_fe(z, P, phase, sel['alpha'])
        del z
    out = P.p.loc[P.p.test, ['row', 'symbol', 'ucid', 'date', TARGET, 'meta_model']].copy()
    out['prediction'] = pred[P.p.test.to_numpy()]
    parquet(dest/'predictions.parquet', out)
    record.update(predictions=int(np.isfinite(out.prediction).sum()), seconds=time.time()-t0, time=time.time())
    save(dest/'COMPLETE.json', record)
    print('FIT COMPLETE', dest.name, record['selection'], f"{record['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['fit', 'fit-tsfm-fe', 'score'])
    ap.add_argument('--config', choices=CONFIGS)
    ap.add_argument('--model', choices=list(RECOMMENDED))
    ap.add_argument('--wait', action='store_true')
    a = ap.parse_args()
    if a.command == 'fit':
        fit(a.config)
    elif a.command == 'fit-tsfm-fe':
        fit_tsfm_fe(a.model)
    else:
        score(a.wait)
