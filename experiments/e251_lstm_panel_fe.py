"""E251: panel LSTM with EITHER asset fixed effects OR learnable asset embeddings, MSE / CORR / PAYOUT.

E246's panel LSTM (one shared block for every asset) given ONE asset-specific part per arm:

  * a learnable asset EMBEDDING e_k (dim EMB_DIM, nn.Embedding default init N(0, 1)),
    concatenated to every step's 33 features, so the LSTM input is 33 + EMB_DIM wide;
  * an asset FIXED EFFECT: a learnable per-asset bias b_k (init 0) added to the head's
    logit before the sigmoid. It is a level for the MSE loss and an asset tilt in the
    per-date ranking for the CORR / PAYOUT losses.

Arms: `panelfe` (FE only, LSTM input 33), `panelemb` (embedding only, input 33 + EMB_DIM).
`panelfeemb` (both in one net) was run first by mistake and is kept on disk, not reported.

Asset slots are assigned per training phase from the rows that phase trains on. An asset with
no rows in that phase (it appears in validation or test only) maps to slot 0, which is fixed at
zero embedding and zero effect (padding_idx), so it is never fed an untrained random vector.
Everything else is E246's own code, imported: data, walls, folds, 4-date batches, objectives,
Adam lr 1e-3 with no weight decay, early stopping (max 150, patience 15), refit on train+val,
the diagnostics snapshots, the lock-file worker and the 3-seed rank average.

    python3 experiments/e251_lstm_panel_fe.py link       # share E246's prepared arrays and refs
    python3 experiments/e251_lstm_panel_fe.py smoke
    python3 experiments/e251_lstm_panel_fe.py worker
    python3 experiments/e251_lstm_panel_fe.py status | assemble | publish

`publish` symlinks the unit and assembled directories into E246's fits/ so that
experiments/e246_report.py reports them beside the E246 variants.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments import e246_lstm_walkforward as E  # noqa: E402

E246_ROOT = E.ROOT
ROOT = REPO / 'results/reports/crypto/e251_lstm_panel_fe'
EMB_DIM = 8
ARMS = {'panelfe': (True, False), 'panelemb': (False, True), 'panelfeemb': (True, True)}  # (fe, emb)
REPORTED = ['panelfe', 'panelemb']
SHARED = ['prepared.npz', 'covered_keys.parquet', 'folds.json', 'universe.parquet', 'PREPARED.json', 'refs']


def tag_of(loss, arm):
    return f'lstm_{arm}_{loss}'


def units(arms=tuple(ARMS)):
    out = []
    for fold in reversed(range(len(E.REFITS))):
        for arm in arms:
            for loss in E.LOSSES:
                for seed in E.SEEDS:
                    out.append(dict(mode=arm, loss=loss, fold=fold, seed=seed, tag=tag_of(loss, arm),
                                    name=f'{arm}_{loss}_f{fold}_s{seed}'))
    return out


def build_net(n_assets, n_in=33, emb=EMB_DIM, use_fe=True, use_emb=True):
    """E246's shared LSTM block on [x, e_k] (if use_emb), plus a per-asset logit bias (if use_fe).
    Slot 0 is the unknown asset: zero embedding, zero effect, no gradient."""
    import torch
    from torch import nn
    emb = emb if use_emb else 0
    lstm = E.build_net(1, n_in=n_in + emb)          # same draw order as E246 for the LSTM part

    class PanelFE(type(lstm)):
        def __init__(self):
            nn.Module.__init__(self)
            for k, v in vars(lstm).items():
                setattr(self, k, v)
            self.use_fe, self.use_emb = use_fe, use_emb
            self.emb = nn.Embedding(n_assets + 1, emb, padding_idx=0) if use_emb else None
            self.fe = nn.Embedding(n_assets + 1, 1, padding_idx=0) if use_fe else None
            if use_fe:
                nn.init.zeros_(self.fe.weight)

        def forward(self, x, valid, g=None):
            xe = self.drop(x)
            if self.use_emb:
                xe = torch.cat([xe, self.emb(g)[:, None, :].expand(-1, x.shape[1], -1)], dim=2)
            n, L, _ = xe.shape
            xp = torch.einsum('nld,kd->nlk', xe, self.w_ih[0]) + (self.b_ih[0] + self.b_hh[0])
            whh = self.w_hh[0]
            h = x.new_zeros(n, self.H)
            c = x.new_zeros(n, self.H)
            for t in range(L):
                i, f, gg, o = (xp[:, t] + h @ whh.T).chunk(4, dim=1)
                c2 = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
                h2 = torch.sigmoid(o) * torch.tanh(c2)
                m = valid[:, t:t + 1]
                c = torch.where(m, c2, c)
                h = torch.where(m, h2, h)
            out = h @ self.w_out[0] + self.b_out[0]
            return torch.sigmoid(out + self.fe(g)[:, 0] if self.use_fe else out)

    return PanelFE()


def install():
    """Point E246's module at E251: root, units, network, per-phase asset slots, gradients."""
    E.ROOT = ROOT
    E.units = units
    E.variant_rows = variant_rows
    orig_init, orig_train = E.Fit.__init__, E.Fit.train

    def init(self, data, mode, loss, fold, seed):
        orig_init(self, data, 'panel', loss, fold, seed)
        self.mode = mode
        self.n_assets = int(data.asset.max()) + 1
        self.known = np.zeros(self.n_assets, bool)

    def net(self, compiled=True):
        import torch
        torch.manual_seed(self.seed)
        fe, emb = ARMS[self.mode]
        m = build_net(self.n_assets, use_fe=fe, use_emb=emb).to(self.D.device)
        return torch.compile(m, dynamic=True) if compiled else m

    def g(self, rows):
        import torch
        a = self.D.asset[rows]
        return torch.as_tensor(np.where(self.known[a], a + 1, 0), device=self.D.device)

    def train(self, rows, epochs, val_rows=None, snap=None, heartbeat=None):
        self.known = np.zeros(self.n_assets, bool)
        self.known[np.unique(self.D.asset[rows])] = True
        return orig_train(self, rows, epochs, val_rows=val_rows, snap=snap, heartbeat=heartbeat)

    E.Fit.__init__, E.Fit.net, E.Fit.g, E.Fit.train = init, net, g, train
    E.Snap.grads = grads


def grads(self, net):
    import torch
    base = getattr(net, '_orig_mod', net)
    rows = self.probe
    p, y, days, mg, hm = self.fit.terms(net, rows)
    loss = E.objective(self.fit.loss, p, y, days, mg, hm)
    extra = [base.emb.weight if base.use_emb else None, base.fe.weight if base.use_fe else None]
    params = [base.w_ih, base.w_hh, base.b_ih, base.b_hh, base.w_out, base.b_out] + [q for q in extra if q is not None]
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    gs = [torch.zeros_like(q) if gr is None else gr for gr, q in zip(gs, params)]
    H = base.H
    n2 = lambda t: float((t.double() ** 2).sum())
    groups, w = {}, {}
    for name, gr, q in (('W_ih', gs[0], base.w_ih), ('W_hh', gs[1], base.w_hh)):
        for j, gate in enumerate(E.GATES):
            groups[f'{name}[{gate}]'] = math.sqrt(n2(gr[:, j * H:(j + 1) * H]))
            w[f'{name}[{gate}]'] = math.sqrt(n2(q.detach()[:, j * H:(j + 1) * H]))
    groups['bias'] = math.sqrt(n2(gs[2]) + n2(gs[3]))
    groups['head'] = math.sqrt(n2(gs[4]) + n2(gs[5]))
    w['bias'] = math.sqrt(n2(base.b_ih.detach()) + n2(base.b_hh.detach()))
    w['head'] = math.sqrt(n2(base.w_out.detach()) + n2(base.b_out.detach()))
    k = 6
    for nm, q in (('asset_emb', extra[0]), ('asset_fe', extra[1])):
        if q is not None:
            groups[nm], w[nm] = math.sqrt(n2(gs[k])), math.sqrt(n2(q.detach()))
            k += 1
    total = math.sqrt(sum(n2(gr) for gr in gs))
    return dict(total=total, data=total, penalty=0.0, probe_rows=int(len(rows)), groups=groups), w


def variant_rows():
    ks = pd.read_parquet(ROOT / 'covered_keys.parquet')
    for arm, loss in [(a, l) for a in ARMS for l in E.LOSSES]:
        parts = []
        for u in units((arm,)):
            if u['loss'] != loss:
                continue
            path = ROOT / 'fits' / u['name'] / 'predictions.parquet'
            if not path.exists():
                parts = None
                break
            parts.append(pd.read_parquet(path).assign(seed=u['seed'], fold=u['fold']))
        yield tag_of(loss, arm), (None if parts is None else pd.concat(parts)), ks


def link():
    (ROOT / 'fits').mkdir(parents=True, exist_ok=True)
    for name in SHARED:
        dst = ROOT / name
        if not dst.exists():
            dst.symlink_to(E246_ROOT / name)
    print('linked', sorted(p.name for p in ROOT.iterdir()))


def publish():
    """Expose E251's units and assembled variants to E246's report (symlinks into E246 fits/)."""
    n = 0
    names = [u['name'] for u in units(REPORTED)] + [tag_of(l, a) for a in REPORTED for l in E.LOSSES]
    for name in names:
        src, dst = ROOT / 'fits' / name, E246_ROOT / 'fits' / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
            n += 1
    print('published', n)


def smoke():
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.rand(16, E.SEQ, 33, device=dev)
    valid = torch.ones(16, E.SEQ, dtype=torch.bool, device=dev)
    valid[:8, :30] = False
    g = torch.tensor([0, 1, 2, 3, 4, 5, 1, 2] * 2, device=dev)
    zeros = x.new_zeros(16, E.SEQ, EMB_DIM)
    with torch.no_grad():
        # FE only, effects at their init 0: exactly E246's panel LSTM, same seed, same weights
        torch.manual_seed(0); fe = build_net(5, use_fe=True, use_emb=False).to(dev).eval()
        torch.manual_seed(0); ref = E.build_net(1).to(dev).eval()
        d = float((fe(x, valid, g) - ref(x, valid)).abs().max())
        print('FE-only at init == E246 panel LSTM (same seed):', d); assert d == 0
        fe.fe.weight[3] = 0.7
        dd = torch.logit(fe(x, valid, g)) - torch.logit(ref(x, valid))
        print('FE moves only slot 3 logits:', float(dd[g == 3].mean()), float(dd[g != 3].abs().max()))
        assert abs(float(dd[g == 3].mean()) - 0.7) < 1e-4 and float(dd[g != 3].abs().max()) < 1e-5
        # embedding only, embedding zeroed: E246's LSTM on [x, 0]; no fe parameter at all
        torch.manual_seed(0); em = build_net(5, use_fe=False, use_emb=True).to(dev).eval()
        assert em.fe is None and em.w_ih.shape[-1] == 33 + EMB_DIM
        em.emb.weight.zero_()
        ref2 = E.build_net(1, n_in=33 + EMB_DIM).to(dev).eval()
        for nm in ('w_ih', 'w_hh', 'b_ih', 'b_hh', 'w_out', 'b_out'):
            getattr(ref2, nm).copy_(getattr(em, nm))
        d = float((em(x, valid, g) - ref2(torch.cat([x, zeros], 2), valid)).abs().max())
        print('emb-only with zero embedding == E246 LSTM on [x, 0]:', d); assert d < 1e-6
    install()
    data = E.Data(dev)
    for arm in REPORTED:
        fit = E.Fit(data, arm, 'payout', 3, 0)
        t = time.time()
        snap = E.Snap(fit, dict(train=fit.sp['tr'], val=fit.sp['va'], test=fit.sp['te']), 'test',
                      ROOT / 'smoke' / f'{arm}_payout.json')
        net, sel = fit.train(fit.sp['tr'], 1, val_rows=fit.sp['va'], snap=snap)
        last = snap.log['snapshots'][-1]
        print(arm, f'{time.time() - t:.1f}s for 1 epoch + 2 snapshots', 'known assets', int(fit.known.sum()),
              'val curve', [round(v, 5) for v in sel['val_curve']], 'test corr', round(last['metric']['test_corr'], 4),
              'grad groups', {k: round(v, 6) for k, v in last['gradients']['groups'].items() if k.startswith(('asset', 'head'))},
              flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['link', 'smoke', 'worker', 'status', 'assemble', 'publish'])
    cmd = ap.parse_args().command
    if cmd in ('worker', 'status', 'assemble'):
        install()
    dict(link=link, smoke=smoke, worker=lambda: E.worker(), status=lambda: E.status(),
         assemble=lambda: E.assemble(), publish=publish)[cmd]()
