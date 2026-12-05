"""E258: LightGBM, TabNet and MLP tuned from scratch on E249's momentum3 representations, per asset and FE.

Representations (frozen, nothing pretrained is updated):
  chronos2 / t0 / timestral / tabpfnts  E206's cached normalized H at the recommended standardization and the
                                        window E206 chose for design C (the H behind E249/E250's TSFM rows)
  rff_rbf_bw1_d1024, rff_laplace_bw1_d1024  E249's RFF of the 33 bins, seed 0 (well-scaled bandwidth, width
                                        comparable to the TSFM states)

Heads (no pooled model without asset effects):
  A    one model per asset on that asset's own rows (E206 eligibility: >= 60 fit rows, >= 20 validation targets);
       ONE hyperparameter configuration shared by all assets, chosen on the equal-weight mean of per-asset
       2024 validation MSE (E206's rule); per-asset early-stopping point carried to the refit
  FE   one pooled model on within-asset demeaned features and labels (fit-row asset means); prediction = asset
       label mean + f(x - asset feature mean); the nonlinear counterpart of E249's FE ridge
  EMB  (MLP only) one pooled MLP on standardized features plus a learned asset embedding

Protocol: E206 splits and 35-day wall. Selection: train on E206 common train rows, early-stop and score on 2024
validation; random search over a fixed grid, configuration with the lowest validation MSE wins. Final: refit on
E206 final_fit common rows with the chosen configuration for the selected number of rounds / epochs, predict the
test rows. Scored by E249's scorer on E206's 40,652 common test rows.
"""
import os
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import argparse
import json
import time
import traceback
import numpy as np
import pandas as pd

import e249_rff_momentum3 as M

REPO = M.REPO
ROOT = REPO/'results/reports/crypto/e258_nonlinear_heads'
TARGET = M.TARGET
REPS = ['chronos2', 't0', 'timestral', 'tabpfnts', 'rff_rbf_bw1_d1024', 'rff_laplace_bw1_d1024']
HEADS = {'lgb': ['A', 'FE'], 'tabnet': ['A', 'FE'], 'mlp': ['A', 'FE', 'EMB']}
N_CONFIGS = {('lgb', 'A'): 8, ('lgb', 'FE'): 8, ('tabnet', 'A'): 4, ('tabnet', 'FE'): 6,
             ('mlp', 'A'): 8, ('mlp', 'FE'): 10, ('mlp', 'EMB'): 10}
GRIDS = {
    'lgb': dict(num_leaves=[7, 15, 31], learning_rate=[.02, .05, .1], min_child_samples=[20, 50, 200],
                feature_fraction=[.05, .15, .4], bagging_fraction=[.7, 1.], lambda_l2=[0., 1., 10.]),
    'lgb_A': dict(num_leaves=[3, 7, 15], learning_rate=[.02, .05, .1], min_child_samples=[10, 20, 40],
                  feature_fraction=[.05, .15, .4], bagging_fraction=[.7, 1.], lambda_l2=[0., 1., 10.]),
    'mlp': dict(hidden=[(64,), (128, 64), (256, 128)], dropout=[0., .1, .3], weight_decay=[1e-5, 1e-4, 1e-3, 1e-2],
                lr=[1e-4, 3e-4, 1e-3], batch=[256, 1024], emb=[4, 8, 16, 32]),
    'mlp_A': dict(hidden=[(32,), (64,), (64, 32)], dropout=[0., .1, .3], weight_decay=[1e-4, 1e-3, 1e-2, 1e-1],
                  lr=[3e-4, 1e-3, 3e-3], batch=[32, 64]),
    'tabnet': dict(n_d=[8, 16, 32], n_steps=[3, 4, 5], gamma=[1.3, 1.5], lambda_sparse=[1e-4, 1e-3], lr=[1e-2, 2e-2],
                   batch=[1024, 4096]),
    'tabnet_A': dict(n_d=[8, 16], n_steps=[3, 4], gamma=[1.3, 1.5], lambda_sparse=[1e-4, 1e-3], lr=[1e-2, 2e-2], batch=[64, 128]),
}
MAX = dict(lgb=3000, lgb_A=1000, mlp=100, mlp_A=150, tabnet=100, tabnet_A=100)
PATIENCE = dict(lgb=100, lgb_A=50, mlp=10, mlp_A=15, tabnet=10, tabnet_A=10)


def configs(model, head):
    key = model if head != 'A' else f'{model}_A'
    grid = GRIDS[key]; rng = np.random.default_rng(252+list(N_CONFIGS).index((model, head)))
    out, seen = [], set()
    while len(out) < N_CONFIGS[(model, head)]:
        c = {k: v[rng.integers(len(v))] for k, v in grid.items()}
        if model == 'mlp' and head != 'EMB':
            c.pop('emb', None)
        s = json.dumps(c, sort_keys=True, default=str)
        if s not in seen:
            seen.add(s); out.append(c)
    return key, out


def load(rep, phase, P, cache={}):
    """Representation on covered rows (indexed by P.pos), phase-specific for TSFM H (scalers fit per phase)."""
    if rep in M.RECOMMENDED:
        _, window = M.tsfm_window(rep)
        h = np.load(M.E206_SCR/'normalizations'/rep/M.RECOMMENDED[rep]/f'{phase}_{window}'/'H.npy', mmap_mode='r')
        return np.asarray(h[P.cov_idx], np.float32)
    if rep not in cache:
        cache[rep] = M.rff(P, M.parse(rep), 0)[0]
    return cache[rep]


# ----------------------------------------------------------------------------- learners: fit with early stopping on (Xv, yv); refit for n steps

def lgb_fit(key, cfg, X, y, Xv=None, yv=None, n=None, threads=4):
    import lightgbm as lgb
    params = dict(objective='regression', verbosity=-1, num_threads=threads, seed=0, bagging_freq=1, **cfg)
    d = lgb.Dataset(X, y, free_raw_data=False)
    if n is None:
        b = lgb.train(params, d, MAX[key], valid_sets=[lgb.Dataset(Xv, yv, reference=d)],
                      callbacks=[lgb.early_stopping(PATIENCE[key], verbose=False)])
        best = max(int(b.best_iteration), 1)
        return float(np.mean((b.predict(Xv, num_iteration=best)-yv)**2)), best, None
    b = lgb.train(params, d, n)
    return None, n, b.predict


def mlp_fit(key, cfg, X, y, Xv=None, yv=None, n=None, ids=None, idv=None, n_ids=0, device='cpu'):
    import torch
    from torch import nn
    torch.manual_seed(0); g = torch.Generator().manual_seed(0)
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd < 1e-8, 1., sd)
    ym = float(y.mean())
    t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)
    Xt, yt = t((X-mu)/sd), t(y-ym)
    layers, d = [], X.shape[1]+(cfg.get('emb', 0) if n_ids else 0)
    for w in cfg['hidden']:
        layers += [nn.Linear(d, w), nn.ReLU(), nn.Dropout(cfg['dropout'])]; d = w
    body = nn.Sequential(*layers, nn.Linear(d, 1))
    emb = nn.Embedding(n_ids+1, cfg['emb'], padding_idx=0) if n_ids else None
    mods = nn.ModuleList([body]+([emb] if emb is not None else [])).to(device)
    opt = torch.optim.AdamW(mods.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    it = torch.as_tensor(ids, device=device) if n_ids else None

    def forward(xb, ib):
        if emb is not None:
            xb = torch.cat([xb, emb(ib)], 1)
        return body(xb).squeeze(1)

    def predict(Xq, iq=None):
        mods.eval()
        with torch.no_grad():
            xq = t((Xq-mu)/sd); out = []
            iqt = torch.as_tensor(iq, device=device) if n_ids else None
            for s in range(0, len(xq), 65536):
                out.append(forward(xq[s:s+65536], iqt[s:s+65536] if n_ids else None).cpu().numpy())
        mods.train()
        return np.concatenate(out)+ym
    bs = min(cfg['batch'], len(Xt)); epochs = MAX[key] if n is None else n
    best, best_ep, bad = np.inf, 0, 0
    for ep in range(1, epochs+1):
        perm = torch.randperm(len(Xt), generator=g).to(device)
        for s in range(0, len(Xt), bs):
            b = perm[s:s+bs]
            loss = ((forward(Xt[b], it[b] if n_ids else None)-yt[b])**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if n is None:
            mse = float(np.mean((predict(Xv, idv)-yv)**2))
            if mse < best-1e-9:
                best, best_ep, bad = mse, ep, 0
            else:
                bad += 1
                if bad >= PATIENCE[key]:
                    break
    if n is None:
        return best, best_ep, None
    return None, n, predict


def tabnet_fit(key, cfg, X, y, Xv=None, yv=None, n=None, device='cpu'):
    import torch
    from pytorch_tabnet.tab_model import TabNetRegressor
    torch.manual_seed(0)
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd < 1e-8, 1., sd); ym = float(y.mean())
    m = TabNetRegressor(n_d=cfg['n_d'], n_a=cfg['n_d'], n_steps=cfg['n_steps'], gamma=cfg['gamma'],
                        lambda_sparse=cfg['lambda_sparse'], optimizer_params=dict(lr=cfg['lr']), seed=0,
                        verbose=0, device_name=device)
    bs = int(min(cfg['batch'], len(X))); vbs = int(min(128, bs))
    Xs = ((X-mu)/sd).astype(np.float32); ys = (y-ym).reshape(-1, 1).astype(np.float32)
    if len(Xs) % bs == 1:  # a 1-row last batch breaks BatchNorm in training; drop the oldest row
        Xs, ys = Xs[1:], ys[1:]
    if n is None:
        m.fit(Xs, ys, eval_set=[(((Xv-mu)/sd).astype(np.float32), (yv-ym).reshape(-1, 1).astype(np.float32))],
              eval_metric=['mse'], max_epochs=MAX[key], patience=PATIENCE[key], batch_size=bs, virtual_batch_size=vbs,
              drop_last=False)
        pred = m.predict(((Xv-mu)/sd).astype(np.float32)).ravel()+ym
        return float(np.mean((pred-yv)**2)), int(m.best_epoch)+1, None
    m.fit(Xs, ys, max_epochs=n, patience=0, batch_size=bs, virtual_batch_size=vbs, drop_last=False)
    return None, n, lambda Xq: m.predict(((Xq-mu)/sd).astype(np.float32)).ravel()+ym


def learner(model, key, cfg, args):
    if model == 'lgb':
        return lambda X, y, Xv=None, yv=None, n=None, **k: lgb_fit(key, cfg, X, y, Xv, yv, n, threads=args.threads)
    if model == 'tabnet':
        return lambda X, y, Xv=None, yv=None, n=None, **k: tabnet_fit(key, cfg, X, y, Xv, yv, n, device=args.device)
    return lambda X, y, Xv=None, yv=None, n=None, **k: mlp_fit(key, cfg, X, y, Xv, yv, n, device=args.device, **k)


# ----------------------------------------------------------------------------- heads

def run_A(rep, model, P, args):
    key, cfgs = configs(model, 'A')
    z = load(rep, 'selection', P); fit, val = P.fit_rows('selection'), P.query_rows('selection') & np.isfinite(P.y)
    assets = []
    for a, g in P.p.groupby('ucid', sort=True):
        idx = g.index.to_numpy(); fi, vi = idx[fit[idx]], idx[val[idx]]
        fi = fi[np.isfinite(z[P.pos[fi]]).all(1)]; vi = vi[np.isfinite(z[P.pos[vi]]).all(1)]
        if len(fi) >= 60 and len(vi) >= 20:
            assets.append((a, fi, vi))
    if args.smoke:
        assets, cfgs = assets[:args.smoke], cfgs[:1]
    trials = []
    for c, cfg in enumerate(cfgs):
        t0 = time.time(); f = learner(model, key, cfg, args); res = {}
        for a, fi, vi in assets:
            mse, best, _ = f(z[P.pos[fi]], P.y[fi], z[P.pos[vi]], P.y[vi])
            res[int(a)] = dict(mse=mse, n=best)
        score = float(np.mean([r['mse'] for r in res.values()]))
        trials.append(dict(config=cfg, mean_asset_mse=score, assets=res, seconds=time.time()-t0))
        print(rep, model, 'A', c, cfg, f'{score:.6f}', f'{time.time()-t0:.0f}s', flush=True)
    win = min(range(len(trials)), key=lambda i: trials[i]['mean_asset_mse'])
    cfg, chosen = cfgs[win], trials[win]['assets']
    del z; z = load(rep, 'final', P); fit, query = P.fit_rows('final'), P.query_rows('final')
    f = learner(model, key, cfg, args); pred = np.full(len(P.p), np.nan)
    for a, g in P.p.groupby('ucid', sort=True):
        if int(a) not in chosen:
            continue
        idx = g.index.to_numpy(); fi, qi = idx[fit[idx]], idx[query[idx]]
        fi = fi[np.isfinite(z[P.pos[fi]]).all(1)]; qi = qi[np.isfinite(z[P.pos[qi]]).all(1)]
        if len(fi) < 60 or not len(qi):
            continue
        _, _, predict = f(z[P.pos[fi]], P.y[fi], n=chosen[int(a)]['n'])
        pred[qi] = predict(z[P.pos[qi]])
    return pred, dict(winner=win, config=cfg, trials=[{k: v for k, v in t.items() if k != 'assets'} for t in trials],
                      assets=len(chosen), n_steps=pd.Series([r['n'] for r in chosen.values()]).describe().to_dict())


def pooled_design(z, P, phase, head):
    """Rows usable for a pooled fit: fit rows of assets with >= 60 of them. FE: within-asset demeaned X and y."""
    fit = P.fit_rows(phase); fi = np.flatnonzero(fit); fit[fi[~np.isfinite(z[P.pos[fi]]).all(1)]] = False
    counts = pd.Series(P.assets[fit]).value_counts(); keep = set(counts.index[counts >= 60])
    fit &= np.isin(P.assets, list(keep))
    codes = {a: i+1 for i, a in enumerate(sorted(keep))}
    ids = lambda rows: np.array([codes.get(a, 0) for a in P.assets[rows]], np.int64)
    xm = np.zeros((len(codes)+1, z.shape[1]), np.float32); ymean = np.zeros(len(codes)+1)
    if head == 'FE':
        fr = np.flatnonzero(fit); c = ids(fr)
        np.add.at(xm, c, z[P.pos[fr]]); n = np.bincount(c, minlength=len(xm)).astype(np.float64)
        xm[1:] /= n[1:, None]; ymean[1:] = np.bincount(c, weights=P.y[fr], minlength=len(xm))[1:]/n[1:]

    def X(rows):
        x = z[P.pos[rows]]
        return x-xm[ids(rows)] if head == 'FE' else x

    def offset(rows):
        return ymean[ids(rows)] if head == 'FE' else np.zeros(len(rows))
    return np.flatnonzero(fit), keep, X, offset, ids, len(codes)


def run_pooled(rep, model, head, P, args):
    key, cfgs = configs(model, head)
    z = load(rep, 'selection', P)
    fr, keep, X, off, ids, n_ids = pooled_design(z, P, 'selection', head)
    vr = np.flatnonzero(P.query_rows('selection') & np.isfinite(P.y) & np.isin(P.assets, list(keep)) & (P.pos >= 0))
    vr = vr[np.isfinite(z[P.pos[vr]]).all(1)]
    Xf, yf, Xv, yv = X(fr), P.y[fr]-off(fr), X(vr), P.y[vr]-off(vr)
    kw = dict(ids=ids(fr), idv=ids(vr), n_ids=n_ids) if head == 'EMB' else {}
    if args.smoke:
        cfgs = cfgs[:1]
    trials = []
    for c, cfg in enumerate(cfgs):
        t0 = time.time()
        mse, best, _ = learner(model, key, cfg, args)(Xf, yf, Xv, yv, **kw)
        trials.append(dict(config=cfg, val_mse=mse, n=best, seconds=time.time()-t0))
        print(rep, model, head, c, cfg, f'{mse:.6f}', best, f'{time.time()-t0:.0f}s', flush=True)
    win = min(range(len(trials)), key=lambda i: trials[i]['val_mse'])
    del z, Xf, Xv
    z = load(rep, 'final', P)
    fr, keep, X, off, ids, n_ids = pooled_design(z, P, 'final', head)
    qr = np.flatnonzero(P.query_rows('final') & np.isin(P.assets, list(keep)) & (P.pos >= 0))
    qr = qr[np.isfinite(z[P.pos[qr]]).all(1)]
    kw = dict(ids=ids(fr), n_ids=n_ids) if head == 'EMB' else {}
    _, _, predict = learner(model, key, cfgs[win], args)(X(fr), P.y[fr]-off(fr), n=trials[win]['n'], **kw)
    pred = np.full(len(P.p), np.nan)
    pred[qr] = (predict(X(qr), ids(qr)) if head == 'EMB' else predict(X(qr)))+off(qr)
    return pred, dict(winner=win, config=cfgs[win], n=trials[win]['n'], trials=trials, fit_assets=len(keep))


def fit(rep, model, head, args):
    dest = (ROOT/'smoke' if args.smoke else ROOT/'fits')/f'{rep}_{model}_{head}'
    if (dest/'COMPLETE.json').exists():
        print('skip', dest.name); return
    P = M.Panel(); t0 = time.time()
    try:
        pred, info = run_A(rep, model, P, args) if head == 'A' else run_pooled(rep, model, head, P, args)
        out = P.p.loc[P.p.test, ['row', 'symbol', 'ucid', 'date', TARGET, 'meta_model']].copy()
        out['prediction'] = pred[P.p.test.to_numpy()]
        M.parquet(dest/'predictions.parquet', out)
        M.save(dest/'COMPLETE.json', json.loads(json.dumps(dict(study='E258', rep=rep, model=model, head=head, **info,
               predictions=int(np.isfinite(out.prediction).sum()), seconds=time.time()-t0, time=time.time()), default=str)))
        print('FIT COMPLETE', dest.name, f'{time.time()-t0:.0f}s', flush=True)
    except Exception as error:
        M.save(dest/'FAILED.json', dict(error=str(error), traceback=traceback.format_exc(), time=time.time()))
        raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rep', choices=REPS, required=True)
    ap.add_argument('--model', choices=list(HEADS), required=True)
    ap.add_argument('--head', choices=['A', 'FE', 'EMB'], nargs='+')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--smoke', type=int, default=0, help='first config only; head A on this many assets')
    ap.add_argument('--threads', type=int, default=int(os.environ.get('OMP_NUM_THREADS', 4)))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    for h in (a.head or HEADS[a.model]):
        assert h in HEADS[a.model], (a.model, h)
        fit(a.rep, a.model, h, a)
