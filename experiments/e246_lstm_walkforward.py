"""E246: walk-forward LSTM on crypto/v2.0-e205-ts-momentum3.

Our E239/E241 LSTM changed as the user asked: PyTorch-default head init, 60 hidden, 1 layer,
sequence 84, Adam lr 1e-3 with no weight decay, expanding-window refit every 6 months. The
same network is trained on three objectives (MSE, CORR, PAYOUT) in two modes:

  panel  one parameter block shared by every asset
  asset  an independent parameter block per asset, trained jointly in whole-date batches so
         that a per-date CORR / PAYOUT can be formed across assets; each block sees only its
         own asset's rows

Splits are causal for target_binned_return_20 (close(D+2) -> close(D+30), E142): a row dated
D is labelled for a refit at R only if D <= R - 35 calendar days, and selection-train rows end
35 days before the validation block starts.

Subcommands
  prepare  build arrays, folds and the historical-mean baseline (CPU, once)
  smoke    check the custom LSTM against nn.LSTM, the walls and one short training (GPU)
  worker   claim (mode, loss, fold, seed) units from a lock-file queue and fit them (GPU)
  ridge    pooled and per-asset ridge references on the same folds (CPU)
  ridge_fe pooled ridge with unpenalised asset fixed effects, same folds (CPU)
  status   progress
  assemble seed-average finished units into fits/<variant>/predictions.parquet
"""
import argparse
import json
import math
import os
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.prediction.training_diagnostics import day_contribution, day_pearson  # noqa: E402

DATA = REPO / 'data/crypto/v2.0-e205-ts-momentum3'
ROOT = REPO / 'results/reports/crypto/e246_lstm_walkforward'
TARGET = 'target_binned_return_20'

SEQ = 84
HIDDEN = 60
LR = 1e-3
DROPOUT = 0.1
DATES_PER_BATCH = 4
MAX_EPOCHS = 150
PATIENCE = 15
LABEL_WALL = pd.Timedelta(days=35)
VAL_DATES = 126
MIN_ASSET_ROWS = 80
REFITS = [pd.Timestamp(x) for x in ('2024-07-01', '2025-01-01', '2025-07-01', '2026-01-01')]
END = pd.Timestamp('2026-02-19')
MODES = ['asset', 'panel']
LOSSES = ['mse', 'corr', 'payout']
SEEDS = [0, 1, 2]
GATES = ['i', 'f', 'g', 'o']


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def units():
    out = []
    for fold in reversed(range(len(REFITS))):          # largest windows first
        for mode in MODES:
            for loss in LOSSES:
                for seed in SEEDS:
                    out.append(dict(mode=mode, loss=loss, fold=fold, seed=seed,
                                    name=f'{mode}_{loss}_f{fold}_s{seed}'))
    return out


# ----------------------------------------------------------------------------- data
def prepare():
    from src.prediction.training_diagnostics import meta_gaussian
    d = pd.read_parquet(DATA / 'train.parquet').reset_index()
    feats = [c for c in d.columns if c.startswith('feature_')]
    assert len(feats) == 33
    meta = pd.read_parquet(DATA / 'historical_meta_models.parquet').reset_index()
    d = d.merge(meta, on=['symbol', 'date'], how='left', validate='one_to_one')
    assert d[TARGET].notna().all()
    present = d[feats].notna()
    assert (present.all(axis=1) | ~present.any(axis=1)).all(), 'coverage is not all-or-nothing'
    d['covered'] = present.all(axis=1)

    # Per-asset historical mean of RESOLVED labels: the routing fallback (B_all).
    d = d.sort_values(['ucid', 'date']).reset_index(drop=True)
    base = np.full(len(d), 0.5)
    for _, idx in d.groupby('ucid').indices.items():
        dates = d['date'].to_numpy()[idx]
        y = d[TARGET].to_numpy()[idx]
        csum = np.concatenate([[0.0], np.cumsum(y)])
        known = np.searchsorted(dates, dates - LABEL_WALL.to_timedelta64(), side='right')
        ok = known > 0
        base[idx[ok]] = csum[known[ok]] / known[ok]
    d['baseline'] = base
    univ = d[['symbol', 'ucid', 'date', TARGET, 'prediction', 'covered', 'baseline']].rename(
        columns={'prediction': 'meta'})
    univ.to_parquet(ROOT / 'universe.parquet')

    c = d[d['covered']].sort_values(['ucid', 'date']).reset_index(drop=True)
    X = (c[feats].to_numpy(np.float32) - 0.5)
    k = c.groupby('ucid').cumcount().to_numpy()
    r = np.arange(len(c))
    S = np.full((len(c), SEQ), -1, dtype=np.int64)
    for j in range(SEQ):                                 # column SEQ-1 is the row itself
        ok = k >= j
        S[ok, SEQ - 1 - j] = r[ok] - j
    asset = pd.factorize(c['ucid'])[0]
    assert (asset[np.clip(S, 0, None)] == asset[:, None])[S >= 0].all()
    assert (c['date'].to_numpy()[np.clip(S, 0, None)] <= c['date'].to_numpy()[:, None])[S >= 0].all()
    mg = np.full(len(c), np.nan)
    has = c['prediction'].notna().to_numpy()
    mg[has] = meta_gaussian(c['prediction'].to_numpy()[has], c['date'].to_numpy()[has])
    np.savez(ROOT / 'prepared.npz', X=X, S=S, asset=asset, y=c[TARGET].to_numpy(np.float64),
             date=c['date'].to_numpy().astype('datetime64[ns]').astype(np.int64),
             meta=c['prediction'].to_numpy(np.float64), meta_g=mg)
    c[['symbol', 'ucid', 'date']].to_parquet(ROOT / 'covered_keys.parquet')

    dates = np.sort(univ['date'].unique())
    folds = []
    for i, R in enumerate(REFITS):
        nxt = REFITS[i + 1] if i + 1 < len(REFITS) else END + pd.Timedelta(days=1)
        elig = dates[dates <= (R - LABEL_WALL).to_datetime64()]
        val = elig[-VAL_DATES:]
        train = elig[elig <= (pd.Timestamp(val[0]) - LABEL_WALL).to_datetime64()]
        test = dates[(dates >= R.to_datetime64()) & (dates < nxt.to_datetime64())]
        assert pd.Timestamp(train[-1]) + LABEL_WALL <= pd.Timestamp(val[0])
        assert pd.Timestamp(val[-1]) + LABEL_WALL <= R <= pd.Timestamp(test[0])
        folds.append(dict(fold=i, refit=str(R.date()),
                          train=[str(pd.Timestamp(train[0]).date()), str(pd.Timestamp(train[-1]).date())],
                          val=[str(pd.Timestamp(val[0]).date()), str(pd.Timestamp(val[-1]).date())],
                          test=[str(pd.Timestamp(test[0]).date()), str(pd.Timestamp(test[-1]).date())],
                          n_train_dates=int(len(train)), n_val_dates=int(len(val)),
                          n_test_dates=int(len(test))))
    save(ROOT / 'folds.json', folds)
    save(ROOT / 'PREPARED.json', dict(rows=int(len(d)), covered=int(len(c)), assets=int(asset.max() + 1),
                                      features=feats, seq=SEQ, label_wall_days=35, time=time.time()))
    print(json.dumps(folds, indent=1))


class Data:
    def __init__(self, device):
        import torch
        z = np.load(ROOT / 'prepared.npz')
        self.y = z['y']
        self.date = z['date']
        self.asset = z['asset']
        self.meta = z['meta']
        self.meta_g = z['meta_g']
        self.device = device
        self.X = torch.as_tensor(z['X'], device=device)
        self.S = torch.as_tensor(z['S'], device=device)
        self.y_t = torch.as_tensor(self.y, dtype=torch.float32, device=device)
        self.mg_t = torch.as_tensor(np.nan_to_num(self.meta_g), dtype=torch.float32, device=device)
        self.hasmeta_t = torch.as_tensor(~np.isnan(self.meta_g), device=device)
        self.folds = json.loads((ROOT / 'folds.json').read_text())

    def rows_between(self, lo, hi):
        lo = np.datetime64(pd.Timestamp(lo)).astype('datetime64[ns]').astype(np.int64)
        hi = np.datetime64(pd.Timestamp(hi)).astype('datetime64[ns]').astype(np.int64)
        return np.flatnonzero((self.date >= lo) & (self.date <= hi))

    def split(self, fold):
        f = self.folds[fold]
        tr = self.rows_between(*f['train'])
        va = self.rows_between(*f['val'])
        te = self.rows_between(*f['test'])
        ft = self.rows_between(f['train'][0], f['val'][1])
        R = pd.Timestamp(f['refit']).to_datetime64().astype('datetime64[ns]').astype(np.int64)
        wall = LABEL_WALL.to_timedelta64().astype('timedelta64[ns]').astype(np.int64)
        assert self.date[ft].max() + wall <= R and self.date[te].min() >= R
        assert self.date[tr].max() + wall <= self.date[va].min()
        return dict(tr=tr, va=va, te=te, ft=ft)

    def gather(self, rows):
        import torch
        idx = self.S[torch.as_tensor(rows, device=self.device)]
        return self.X[idx.clamp(min=0)], idx >= 0


# ----------------------------------------------------------------------------- model
def build_net(groups, n_in=33, hidden=HIDDEN, dropout=DROPOUT):
    import torch
    from torch import nn

    class SeqLSTM(nn.Module):
        """nn.LSTM's equations and default init, with G independent parameter blocks."""

        def __init__(self):
            super().__init__()
            k = 1.0 / math.sqrt(hidden)
            u = lambda *shape: nn.Parameter(torch.empty(*shape).uniform_(-k, k))
            self.G, self.H = groups, hidden
            # Same draw order as nn.LSTM (w_ih, w_hh, b_ih, b_hh), then nn.Linear(H, 1).
            self.w_ih = u(groups, 4 * hidden, n_in)
            self.w_hh = u(groups, 4 * hidden, hidden)
            self.b_ih = u(groups, 4 * hidden)
            self.b_hh = u(groups, 4 * hidden)
            self.w_out = u(groups, hidden)        # kaiming_uniform(a=sqrt 5) bound = 1/sqrt(H)
            self.b_out = u(groups)                # Linear bias bound = 1/sqrt(fan_in)
            self.drop = nn.Dropout(dropout)

        def forward(self, x, valid, g=None):
            x = self.drop(x)
            n, L, _ = x.shape
            if self.G == 1:
                xp = torch.einsum('nld,kd->nlk', x, self.w_ih[0]) + (self.b_ih[0] + self.b_hh[0])
                whh = self.w_hh[0]
            else:
                xp = torch.einsum('nld,nkd->nlk', x, self.w_ih[g]) + (self.b_ih + self.b_hh)[g][:, None]
                whh = self.w_hh[g]
            h = x.new_zeros(n, self.H)
            c = x.new_zeros(n, self.H)
            for t in range(L):
                rec = h @ whh.T if self.G == 1 else torch.einsum('nh,nkh->nk', h, whh)
                i, f, gg, o = (xp[:, t] + rec).chunk(4, dim=1)
                c2 = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
                h2 = torch.sigmoid(o) * torch.tanh(c2)
                m = valid[:, t:t + 1]
                c = torch.where(m, c2, c)
                h = torch.where(m, h2, h)
            if self.G == 1:
                out = h @ self.w_out[0] + self.b_out[0]
            else:
                out = (h * self.w_out[g]).sum(1) + self.b_out[g]
            return torch.sigmoid(out)

        def groups_for_panel(self):
            """Gradient / weight groups: each gate of W_ih and W_hh, the biases, the head."""
            H = self.H
            out = []
            for name, p in (('W_ih', self.w_ih), ('W_hh', self.w_hh)):
                for j, gate in enumerate(GATES):
                    out.append((f'{name}[{gate}]', p, (slice(None), slice(j * H, (j + 1) * H))))
            out.append(('bias', None, None))
            out.append(('head', None, None))
            return out

    return SeqLSTM()


def day_codes_t(dates_t):
    import torch
    _, inv = torch.unique(dates_t, return_inverse=True)
    return inv


def objective(kind, p, y, days, mg=None, hasmeta=None):
    """Per-batch training objective. `days` are 0..D-1 codes of whole dates."""
    import torch
    if kind == 'mse':
        return ((p - y) ** 2).mean()
    corr = day_pearson(p, y, days)
    if kind == 'corr':
        return -corr.mean()
    payout = 0.1 * corr
    if hasmeta is not None and bool(hasmeta.any()):
        sel = hasmeta
        d2 = day_codes_t(days[sel])
        mmc = day_contribution(p[sel], y[sel], d2, mg[sel])
        # which original days have meta (meta is all-or-nothing per date here)
        md = torch.unique(days[sel])
        payout = payout.index_add(0, md, mmc)
    return -payout.mean()


# ----------------------------------------------------------------------------- training
class Fit:
    def __init__(self, data, mode, loss, fold, seed):
        self.D, self.mode, self.loss, self.fold, self.seed = data, mode, loss, fold, seed
        sp = data.split(fold)
        a = data.asset
        if mode == 'asset':
            counts = np.bincount(a[sp['tr']], minlength=a.max() + 1)
            ok = np.flatnonzero(counts >= MIN_ASSET_ROWS)
            self.slot = np.full(a.max() + 1, -1)
            self.slot[ok] = np.arange(len(ok))
            keep = lambda rows: rows[self.slot[a[rows]] >= 0]
            self.groups = len(ok)
        else:
            self.slot = np.zeros(a.max() + 1, dtype=int)
            keep = lambda rows: rows
            self.groups = 1
        self.sp = {k: keep(v) for k, v in sp.items()}
        self.date_t = None

    def net(self, compiled=True):
        """Fresh seeded init. torch.compile fuses the 84-step loop's pointwise ops (~4x
        faster, launch-bound otherwise); the maths and parameters are unchanged."""
        import torch
        torch.manual_seed(self.seed)
        net = build_net(self.groups).to(self.D.device)
        return torch.compile(net, dynamic=True) if compiled else net

    def g(self, rows):
        import torch
        return torch.as_tensor(self.slot[self.D.asset[rows]], device=self.D.device) if self.groups > 1 else None

    def batches(self, rows, rng):
        dates = self.D.date[rows]
        uniq, inv = np.unique(dates, return_inverse=True)
        order = np.argsort(inv, kind='stable')
        bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
        perm = rng.permutation(len(uniq))
        for s in range(0, len(perm), DATES_PER_BATCH):
            pick = perm[s:s + DATES_PER_BATCH]
            yield rows[np.concatenate([order[bounds[j]:bounds[j + 1]] for j in pick])]

    def terms(self, net, rows, grad=False):
        import torch
        x, valid = self.D.gather(rows)
        p = net(x, valid, self.g(rows))
        r = torch.as_tensor(rows, device=self.D.device)
        days = day_codes_t(torch.as_tensor(self.D.date[rows], device=self.D.device))
        return p, self.D.y_t[r], days, self.D.mg_t[r], self.D.hasmeta_t[r]

    def predict(self, net, rows, chunk=8192):
        import torch
        out = []
        was = net.training
        net.eval()
        with torch.no_grad():
            for s in range(0, len(rows), chunk):
                b = rows[s:s + chunk]
                x, valid = self.D.gather(b)
                out.append(net(x, valid, self.g(b)).double().cpu().numpy())
        net.train(was)
        return np.concatenate(out) if out else np.empty(0)

    def set_objective(self, net, rows, pred=None):
        import torch
        dev = self.D.device
        p = torch.as_tensor(self.predict(net, rows) if pred is None else pred, dtype=torch.float32, device=dev)
        r = torch.as_tensor(rows, device=dev)
        days = day_codes_t(torch.as_tensor(self.D.date[rows], device=dev))
        return float(objective(self.loss, p, self.D.y_t[r], days, self.D.mg_t[r], self.D.hasmeta_t[r]))

    def train(self, rows, epochs, val_rows=None, snap=None, heartbeat=None):
        """Train from a fresh seeded init. With val_rows: early stopping on the validation
        objective (epoch 0 included); returns the best epoch. Without: exactly `epochs`."""
        import torch
        net = self.net()
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        rng = np.random.default_rng(self.seed + 1000 * self.fold)
        best, best_epoch, curve = math.inf, 0, []
        if val_rows is not None:
            best = self.set_objective(net, val_rows)
            curve.append(best)
        if snap:
            snap(0, net, None)
        for epoch in range(1, epochs + 1):
            net.train()
            tot, n = 0.0, 0
            for b in self.batches(rows, rng):
                p, y, days, mg, hm = self.terms(net, b)
                loss = objective(self.loss, p, y, days, mg, hm)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'nonfinite loss epoch {epoch}')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss) * len(b)
                n += len(b)
            if heartbeat:
                heartbeat()
            if snap:
                snap(epoch, net, tot / max(n, 1), final=val_rows is None and epoch == epochs)
            if val_rows is not None:
                v = self.set_objective(net, val_rows)
                curve.append(v)
                if v < best - 1e-9:
                    best, best_epoch = v, epoch
                elif epoch - best_epoch >= PATIENCE:
                    break
        return net, dict(best_epoch=best_epoch, best_val=best, val_curve=curve, epochs_run=epoch if epochs else 0)


# ----------------------------------------------------------------------------- diagnostics
class Snap:
    """The training-diagnostics panel for a sequence net, in the Snapshotter's spirit.

    Per snapshot, on fixed sets: the objective and MSE, the fit beyond the mean, numerai CORR
    (and MMC where the meta model covers the set), gradient norms on a fixed probe batch in
    total and per gate, weight norms, learning rate, and held-out prediction dynamics.
    Nothing here steps the optimiser or writes .grad.
    """

    def __init__(self, fit, sets, held, path, meta=None):
        self.fit, self.sets, self.held, self.path = fit, sets, held, Path(path)
        D = fit.D
        tr = sets['train']
        dates = np.unique(D.date[tr])
        rng = np.random.default_rng(12345 + fit.fold)
        pick = set(rng.choice(dates, size=min(DATES_PER_BATCH, len(dates)), replace=False).tolist())
        self.probe = tr[np.isin(D.date[tr], list(pick))]
        self.ymean = float(D.y[tr].mean())
        self.frames = {k: pd.DataFrame({'date': D.date[v], 'target': D.y[v], 'meta_model': D.meta[v]})
                       for k, v in sets.items()}
        self.prev_rank = None
        self.log = dict(meta=meta or {}, mean_only_mse={k: float(np.mean((D.y[v] - self.ymean) ** 2))
                                                        for k, v in sets.items()},
                        snapshots=[])

    def grads(self, net):
        import torch
        rows = self.probe
        p, y, days, mg, hm = self.fit.terms(net, rows)
        loss = objective(self.fit.loss, p, y, days, mg, hm)
        params = [net.w_ih, net.w_hh, net.b_ih, net.b_hh, net.w_out, net.b_out]
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        gs = [torch.zeros_like(q) if gr is None else gr for gr, q in zip(gs, params)]
        H = net.H
        n2 = lambda t: float((t.double() ** 2).sum())
        groups = {}
        for name, gr in (('W_ih', gs[0]), ('W_hh', gs[1])):
            for j, gate in enumerate(GATES):
                groups[f'{name}[{gate}]'] = math.sqrt(n2(gr[:, j * H:(j + 1) * H]))
        groups['bias'] = math.sqrt(n2(gs[2]) + n2(gs[3]))
        groups['head'] = math.sqrt(n2(gs[4]) + n2(gs[5]))
        total = math.sqrt(sum(n2(gr) for gr in gs))
        w = {}
        for name, q in (('W_ih', net.w_ih), ('W_hh', net.w_hh)):
            for j, gate in enumerate(GATES):
                w[f'{name}[{gate}]'] = math.sqrt(n2(q.detach()[:, j * H:(j + 1) * H]))
        w['bias'] = math.sqrt(n2(net.b_ih.detach()) + n2(net.b_hh.detach()))
        w['head'] = math.sqrt(n2(net.w_out.detach()) + n2(net.b_out.detach()))
        return dict(total=total, data=total, penalty=0.0, probe_rows=int(len(rows)), groups=groups), w

    def dynamics(self, pred):
        frame = self.frames[self.held].assign(prediction=pred)
        by = frame.groupby('date')['prediction']
        rank = by.rank(pct=True)
        mean = float(np.mean(pred))
        st = dict(spread=float(by.std(ddof=0).median()), distinct=float(by.nunique().median()),
                  stocks=float(by.size().median()), mean=mean,
                  float_spacing=float(np.spacing(abs(mean)) if mean else np.finfo('float64').tiny),
                  bin_profile={str(k): float(v) for k, v in frame.assign(rank=rank).groupby('target')['rank'].mean().items()},
                  movement=None)
        if self.prev_rank is not None:
            pair = pd.DataFrame({'date': frame['date'], 'a': rank.to_numpy(), 'b': self.prev_rank})
            cc = pair.groupby('date')[['a', 'b']].corr().xs('a', level=1)['b']
            st['movement'] = float(1.0 - cc.mean()) if cc.notna().any() else None
        self.prev_rank = rank.to_numpy()
        return st

    def metric(self, name, pred):
        from src.prediction.metrics import per_period_bmc, per_period_corr
        frame = self.frames[name].assign(prediction=pred)
        corr = per_period_corr(frame, 'prediction', 'target', 'date').fillna(0.0)
        out = {f'{name}_corr': float(corr.mean())}
        if frame['meta_model'].notna().mean() > 0.5:
            mmc = per_period_bmc(frame.dropna(subset=['meta_model']), 'prediction', 'meta_model',
                                 'target', 'date').fillna(0.0)
            out[f'{name}_mmc'] = float(mmc.mean())
            out[f'{name}_payout'] = 0.1 * float(corr.reindex(mmc.index).mean()) + float(mmc.mean())
        return out

    def __call__(self, epoch, net, running, final=False):
        rec = dict(epoch=int(epoch), lr=LR, running_loss=running)
        preds = {k: self.fit.predict(net, v) for k, v in self.sets.items()}
        for k, v in self.sets.items():
            rec[k] = dict(objective=self.fit.set_objective(net, v, preds[k]),
                          mse=float(np.mean((preds[k] - self.fit.D.y[v]) ** 2)))
            rec[k]['fit_beyond_mean'] = 1.0 - rec[k]['mse'] / self.log['mean_only_mse'][k]
        rec['gradients'], rec['weights'] = self.grads(net)
        rec['predictions'] = self.dynamics(preds[self.held])
        rec['metric'] = {}
        for k in self.sets:
            # Scoring the ~150k-row training set costs ~8 s: every 5th snapshot (and the
            # first three) there; validation and test every snapshot.
            if k == 'train' and not (epoch <= 2 or epoch % 5 == 0 or final):
                continue
            rec['metric'].update(self.metric(k, preds[k]))
        self.log['snapshots'].append(rec)
        save(self.path, self.log)


# ----------------------------------------------------------------------------- worker
def run_unit(data, u, heartbeat=None):
    import torch
    out = ROOT / 'fits' / u['name']
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fit = Fit(data, u['mode'], u['loss'], u['fold'], u['seed'])
    sp = fit.sp
    meta = dict(unit=u, groups=fit.groups, rows={k: int(len(v)) for k, v in sp.items()},
                fold=data.folds[u['fold']], host=socket.gethostname())
    snap = Snap(fit, dict(train=sp['tr'], val=sp['va'], test=sp['te']), 'test', out / 'log_select.json', meta)
    _, sel = fit.train(sp['tr'], MAX_EPOCHS, val_rows=sp['va'], snap=snap, heartbeat=heartbeat)
    snap2 = Snap(fit, dict(train=sp['ft'], test=sp['te']), 'test', out / 'log_refit.json', meta)
    net, _ = fit.train(sp['ft'], sel['best_epoch'], snap=snap2, heartbeat=heartbeat)
    pred = fit.predict(net, sp['te'])
    assert np.isfinite(pred).all()
    pd.DataFrame({'row': sp['te'], 'prediction': pred}).to_parquet(out / 'predictions.parquet')
    base = getattr(net, '_orig_mod', net)
    torch.save({k: v.cpu() for k, v in base.state_dict().items()}, out / 'final_weights.pt')
    save(out / 'DONE.json', dict(**meta, selection=sel, seconds=time.time() - t0, time=time.time()))
    return sel


def worker():
    import torch
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    data = Data(torch.device('cuda'))
    claims = ROOT / 'claims'
    claims.mkdir(exist_ok=True)
    host = socket.gethostname()
    while True:
        todo = [u for u in units() if not (ROOT / 'fits' / u['name'] / 'DONE.json').exists()]
        if not todo:
            print('ALL DONE', flush=True)
            return
        took = None
        for u in todo:
            lock = claims / (u['name'] + '.lock')
            if lock.exists() and time.time() - lock.stat().st_mtime > 1800:
                lock.unlink(missing_ok=True)        # stale: its worker stopped heartbeating
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f'{host} {os.getpid()}'.encode())
                os.close(fd)
                took = (u, lock)
                break
            except FileExistsError:
                continue
        if took is None:
            print('nothing unclaimed; waiting', flush=True)
            time.sleep(60)
            continue
        u, lock = took
        print('START', u['name'], host, flush=True)
        try:
            sel = run_unit(data, u, heartbeat=lambda: os.utime(lock))
            print('DONE', u['name'], 'best_epoch', sel['best_epoch'], flush=True)
        except Exception as error:
            save(ROOT / 'failures' / (u['name'] + '.json'),
                 dict(error=repr(error), traceback=traceback.format_exc(), host=host, time=time.time()))
            print('FAIL', u['name'], repr(error), flush=True)
            raise
        finally:
            lock.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- ridge
def ridge():
    """Pooled and per-asset ridge on the current row's 33 features, same folds and walls."""
    from src.prediction.metrics import per_period_corr
    z = np.load(ROOT / 'prepared.npz')
    X = z['X'].astype(np.float64)
    y, a, date = z['y'], z['asset'], z['date']
    folds = json.loads((ROOT / 'folds.json').read_text())
    alphas = np.logspace(-2, 5, 15)
    rows_between = lambda lo, hi: np.flatnonzero((date >= pd.Timestamp(lo).value) & (date <= pd.Timestamp(hi).value))
    vcorr = lambda rows, p: float(per_period_corr(pd.DataFrame({'d': date[rows], 't': y[rows], 'p': p}),
                                                  'p', 't', 'd').fillna(0).mean())

    def fit_pooled(rows, alpha):
        Xr, yr = X[rows], y[rows]
        mx, my = Xr.mean(0), yr.mean()
        Xc = Xr - mx
        w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (yr - my))
        return lambda r: (X[r] - mx) @ w + my

    def fit_asset(rows, alpha, assets):
        coefs = {}
        for k in assets:
            rr = rows[a[rows] == k]
            Xr, yr = X[rr], y[rr]
            mx, my = Xr.mean(0), yr.mean()
            Xc = Xr - mx
            coefs[k] = (mx, my, np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (yr - my)))

        def pred(r):
            out = np.full(len(r), np.nan)
            for k, (mx, my, w) in coefs.items():
                m = a[r] == k
                out[m] = (X[r][m] - mx) @ w + my
            return out
        return pred

    out = {'ridge_pooled': [], 'ridge_asset': []}
    info = []
    for f in folds:
        tr, va = rows_between(*f['train']), rows_between(*f['val'])
        ft, te = rows_between(f['train'][0], f['val'][1]), rows_between(*f['test'])
        cnt = np.bincount(a[tr], minlength=a.max() + 1)
        assets = np.flatnonzero(cnt >= MIN_ASSET_ROWS)
        scores = [vcorr(va, fit_pooled(tr, al)(va)) for al in alphas]
        ap = alphas[int(np.argmax(scores))]
        out['ridge_pooled'].append(pd.DataFrame({'row': te, 'prediction': fit_pooled(ft, ap)(te), 'fold': f['fold']}))
        vam = va[np.isin(a[va], assets)]
        scores_a = [vcorr(vam, fit_asset(tr, al, assets)(vam)) for al in alphas]
        aa = alphas[int(np.argmax(scores_a))]
        tem = te[np.isin(a[te], assets)]
        out['ridge_asset'].append(pd.DataFrame({'row': tem, 'prediction': fit_asset(ft, aa, assets)(tem), 'fold': f['fold']}))
        info.append(dict(fold=f['fold'], pooled_alpha=float(ap), asset_alpha=float(aa),
                         pooled_val_corr=max(scores), asset_val_corr=max(scores_a), assets=int(len(assets))))
        print(info[-1], flush=True)
    for k, v in out.items():
        (ROOT / 'refs').mkdir(exist_ok=True)
        pd.concat(v).to_parquet(ROOT / 'refs' / f'{k}.parquet')
    save(ROOT / 'refs' / 'ridge_info.json', info)


def ridge_fe():
    """Pooled ridge with unpenalised asset fixed effects on the current row's 33 features.

    Same folds, walls, alpha grid and validation-CORR selection as ridge(). The asset intercepts
    are exact (Frisch-Waugh-Lovell, as src/prediction/fe_ridge.py): demean X and y within asset
    over the fit rows, solve one shared ridge, predict mean_k(y) + (x - mean_k(x)) b. An asset
    with no fit rows gets the pooled intercept."""
    from src.prediction.metrics import per_period_corr
    z = np.load(ROOT / 'prepared.npz')
    X = z['X'].astype(np.float64)
    y, a, date = z['y'].astype(np.float64), z['asset'], z['date']
    G = int(a.max()) + 1
    folds = json.loads((ROOT / 'folds.json').read_text())
    alphas = np.logspace(-2, 5, 15)
    rows_between = lambda lo, hi: np.flatnonzero((date >= pd.Timestamp(lo).value) & (date <= pd.Timestamp(hi).value))
    vcorr = lambda rows, p: float(per_period_corr(pd.DataFrame({'d': date[rows], 't': y[rows], 'p': p}),
                                                  'p', 't', 'd').fillna(0).mean())

    def fit_fe(rows, alpha):
        ar = a[rows]
        n = np.bincount(ar, minlength=G).astype(np.float64)
        seen = n > 0
        nn = np.where(seen, n, 1.0)
        mx = np.stack([np.bincount(ar, X[rows, j], G) for j in range(X.shape[1])], 1) / nn[:, None]
        my = np.bincount(ar, y[rows], G) / nn
        Xc, yc = X[rows] - mx[ar], y[rows] - my[ar]
        w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
        mx[~seen], my[~seen] = X[rows].mean(0), y[rows].mean()
        return lambda r: (X[r] - mx[a[r]]) @ w + my[a[r]]

    out, info = [], []
    for f in folds:
        tr, va = rows_between(*f['train']), rows_between(*f['val'])
        ft, te = rows_between(f['train'][0], f['val'][1]), rows_between(*f['test'])
        scores = [vcorr(va, fit_fe(tr, al)(va)) for al in alphas]
        al = alphas[int(np.argmax(scores))]
        out.append(pd.DataFrame({'row': te, 'prediction': fit_fe(ft, al)(te), 'fold': f['fold']}))
        info.append(dict(fold=f['fold'], fe_alpha=float(al), fe_val_corr=max(scores),
                         unseen_test_rows=int((~np.isin(a[te], a[ft])).sum())))
        print(info[-1], flush=True)
    (ROOT / 'refs').mkdir(exist_ok=True)
    pd.concat(out).to_parquet(ROOT / 'refs' / 'ridge_pooled_fe.parquet')
    save(ROOT / 'refs' / 'ridge_fe_info.json', info)


# ----------------------------------------------------------------------------- assemble / status
def variant_rows():
    ks = pd.read_parquet(ROOT / 'covered_keys.parquet')
    for mode in MODES:
        for loss in LOSSES:
            tag = f'lstm_{mode}_{loss}'
            parts = []
            for u in units():
                if u['mode'] != mode or u['loss'] != loss:
                    continue
                path = ROOT / 'fits' / u['name'] / 'predictions.parquet'
                if not path.exists():
                    parts = None
                    break
                parts.append(pd.read_parquet(path).assign(seed=u['seed'], fold=u['fold']))
            yield tag, (None if parts is None else pd.concat(parts)), ks


def assemble():
    n = 0
    for tag, frame, ks in variant_rows():
        if frame is None:
            continue
        frame = frame.merge(ks.reset_index().rename(columns={'index': 'row'})[['row', 'date']], on='row')
        frame['rank'] = frame.groupby(['date', 'seed'])['prediction'].rank(pct=True)
        ens = frame.groupby('row', as_index=False).agg(prediction=('rank', 'mean'), fold=('fold', 'first'),
                                                         seeds=('seed', 'nunique'))
        assert (ens['seeds'] == len(SEEDS)).all()
        d = ROOT / 'fits' / tag
        d.mkdir(parents=True, exist_ok=True)
        ens.to_parquet(d / 'predictions.parquet')
        frame.to_parquet(d / 'seed_predictions.parquet')
        save(d / 'COMPLETE.json', dict(task=dict(tag=tag, model=tag), rows=int(len(ens)), time=time.time()))
        n += 1
    print('assembled', n)
    return n


def status():
    done = [u['name'] for u in units() if (ROOT / 'fits' / u['name'] / 'DONE.json').exists()]
    claimed = sorted(p.stem for p in (ROOT / 'claims').glob('*.lock')) if (ROOT / 'claims').exists() else []
    fails = sorted(p.stem for p in (ROOT / 'failures').glob('*.json')) if (ROOT / 'failures').exists() else []
    print(f'{len(done)}/{len(units())} units done; running: {claimed}; failures: {fails}')


# ----------------------------------------------------------------------------- smoke
def smoke():
    import torch
    from torch import nn
    torch.manual_seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 1. custom cell == nn.LSTM + Linear + sigmoid, panel and per-asset blocks
    net = build_net(1).to(dev).eval()
    ref = nn.LSTM(33, HIDDEN, 1, batch_first=True).to(dev)
    lin = nn.Linear(HIDDEN, 1).to(dev)
    with torch.no_grad():
        ref.weight_ih_l0.copy_(net.w_ih[0]); ref.weight_hh_l0.copy_(net.w_hh[0])
        ref.bias_ih_l0.copy_(net.b_ih[0]); ref.bias_hh_l0.copy_(net.b_hh[0])
        lin.weight.copy_(net.w_out[:1]); lin.bias.copy_(net.b_out[:1])
        x = torch.randn(64, SEQ, 33, device=dev)
        valid = torch.ones(64, SEQ, dtype=torch.bool, device=dev)
        a = net(x, valid)
        b = torch.sigmoid(lin(ref(x)[0][:, -1])).squeeze(-1)
        print('panel vs nn.LSTM max diff', float((a - b).abs().max()))
        assert float((a - b).abs().max()) < 1e-5
        # left padding: masked steps == shorter sequence
        valid2 = valid.clone(); valid2[:, :30] = False
        c = net(x, valid2)
        d = torch.sigmoid(lin(ref(x[:, 30:])[0][:, -1])).squeeze(-1)
        print('masked padding max diff', float((c - d).abs().max()))
        assert float((c - d).abs().max()) < 1e-5
        net3 = build_net(3).to(dev).eval()
        g = torch.tensor([0, 1, 2, 1] * 16, device=dev)
        e = net3(x, valid, g)
        for k in range(3):
            single = build_net(1).to(dev).eval()
            for nm in ('w_ih', 'w_hh', 'b_ih', 'b_hh', 'w_out', 'b_out'):
                getattr(single, nm).copy_(getattr(net3, nm)[k:k + 1])
            m = g == k
            assert float((single(x[m], valid[m]) - e[m]).abs().max()) < 1e-5
        print('per-asset blocks == independent nets: ok')
    # 2. walls and a short training run on real data
    data = Data(dev)
    for f in range(len(REFITS)):
        sp = data.split(f)
        print('fold', f, {k: len(v) for k, v in sp.items()}, data.folds[f])
    for mode in MODES:
        for loss in LOSSES:
            fit = Fit(data, mode, loss, 0, 0)
            t = time.time()
            snap = Snap(fit, dict(train=fit.sp['tr'], val=fit.sp['va'], test=fit.sp['te']), 'test',
                        ROOT / 'smoke' / f'{mode}_{loss}.json')
            net, sel = fit.train(fit.sp['tr'], 2, val_rows=fit.sp['va'], snap=snap)
            last = snap.log['snapshots'][-1]
            print(mode, loss, 'groups', fit.groups, f'{time.time() - t:.1f}s for 2 epochs + 3 snapshots',
                  'val curve', [round(v, 5) for v in sel['val_curve']],
                  'test corr', round(last['metric']['test_corr'], 4), 'grad', round(last['gradients']['total'], 5),
                  flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['prepare', 'smoke', 'worker', 'ridge', 'ridge_fe', 'status', 'assemble'])
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    dict(prepare=prepare, smoke=smoke, worker=worker, ridge=ridge, ridge_fe=ridge_fe, status=status, assemble=assemble)[args.command]()
