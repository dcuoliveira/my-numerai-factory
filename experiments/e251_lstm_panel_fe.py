"""E251: panel LSTM with asset fixed effects and learnable asset embeddings, MSE / CORR / PAYOUT.

E246's panel LSTM (one shared block for every asset) given two asset-specific parts:

  * a learnable asset EMBEDDING e_k (dim EMB_DIM, nn.Embedding default init N(0, 1)),
    concatenated to every step's 33 features, so the LSTM input is 33 + EMB_DIM wide;
  * an asset FIXED EFFECT: a learnable per-asset bias b_k (init 0) added to the head's
    logit before the sigmoid. It is a level for the MSE loss and an asset tilt in the
    per-date ranking for the CORR / PAYOUT losses.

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
MODE = 'panelfe'
SHARED = ['prepared.npz', 'covered_keys.parquet', 'folds.json', 'universe.parquet', 'PREPARED.json', 'refs']


def tag_of(loss):
    return f'lstm_{MODE}_{loss}'


def units():
    out = []
    for fold in reversed(range(len(E.REFITS))):
        for loss in E.LOSSES:
            for seed in E.SEEDS:
                out.append(dict(mode=MODE, loss=loss, fold=fold, seed=seed, tag=tag_of(loss),
                                name=f'{MODE}_{loss}_f{fold}_s{seed}'))
    return out


def build_net(n_assets, n_in=33, emb=EMB_DIM):
    """E246's shared LSTM block on [x, e_k], plus a per-asset logit bias. Slot 0 is the
    unknown asset: zero embedding, zero effect, no gradient."""
    import torch
    from torch import nn
    lstm = E.build_net(1, n_in=n_in + emb)          # same draw order as E246 for the LSTM part

    class PanelFE(type(lstm)):
        def __init__(self):
            nn.Module.__init__(self)
            for k, v in vars(lstm).items():
                setattr(self, k, v)
            self.emb = nn.Embedding(n_assets + 1, emb, padding_idx=0)
            self.fe = nn.Embedding(n_assets + 1, 1, padding_idx=0)
            nn.init.zeros_(self.fe.weight)

        def forward(self, x, valid, g=None):
            e = self.emb(g)[:, None, :].expand(-1, x.shape[1], -1)
            xe = torch.cat([self.drop(x), e], dim=2)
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
            return torch.sigmoid(h @ self.w_out[0] + self.b_out[0] + self.fe(g)[:, 0])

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
        m = build_net(self.n_assets).to(self.D.device)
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
    params = [base.w_ih, base.w_hh, base.b_ih, base.b_hh, base.w_out, base.b_out, base.emb.weight, base.fe.weight]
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
    groups['asset_emb'] = math.sqrt(n2(gs[6]))
    groups['asset_fe'] = math.sqrt(n2(gs[7]))
    w['bias'] = math.sqrt(n2(base.b_ih.detach()) + n2(base.b_hh.detach()))
    w['head'] = math.sqrt(n2(base.w_out.detach()) + n2(base.b_out.detach()))
    w['asset_emb'] = math.sqrt(n2(base.emb.weight.detach()))
    w['asset_fe'] = math.sqrt(n2(base.fe.weight.detach()))
    total = math.sqrt(sum(n2(gr) for gr in gs))
    return dict(total=total, data=total, penalty=0.0, probe_rows=int(len(rows)), groups=groups), w


def variant_rows():
    ks = pd.read_parquet(ROOT / 'covered_keys.parquet')
    for loss in E.LOSSES:
        parts = []
        for u in units():
            if u['loss'] != loss:
                continue
            path = ROOT / 'fits' / u['name'] / 'predictions.parquet'
            if not path.exists():
                parts = None
                break
            parts.append(pd.read_parquet(path).assign(seed=u['seed'], fold=u['fold']))
        yield tag_of(loss), (None if parts is None else pd.concat(parts)), ks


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
    names = [u['name'] for u in units()] + [tag_of(l) for l in E.LOSSES]
    for name in names:
        src, dst = ROOT / 'fits' / name, E246_ROOT / 'fits' / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
            n += 1
    print('published', n)


def smoke():
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0)
    net = build_net(5).to(dev).eval()
    x = torch.rand(16, E.SEQ, 33, device=dev)
    valid = torch.ones(16, E.SEQ, dtype=torch.bool, device=dev)
    valid[:8, :30] = False
    g = torch.tensor([0, 1, 2, 3, 4, 5, 1, 2] * 2, device=dev)
    with torch.no_grad():
        # with zero embeddings and zero effects the net is E246's panel LSTM on [x, 0]
        net.emb.weight.zero_()
        ref = E.build_net(1, n_in=33 + EMB_DIM).to(dev).eval()
        for nm in ('w_ih', 'w_hh', 'b_ih', 'b_hh', 'w_out', 'b_out'):
            getattr(ref, nm).copy_(getattr(net, nm))
        d = float((net(x, valid, g) - ref(torch.cat([x, x.new_zeros(16, E.SEQ, EMB_DIM)], 2), valid)).abs().max())
        print('zero emb/fe == E246 panel LSTM on [x, 0]:', d)
        assert d < 1e-6
        net.fe.weight[3] = 0.7
        lo = torch.logit(net(x, valid, g))
        lo_ref = torch.logit(ref(torch.cat([x, x.new_zeros(16, E.SEQ, EMB_DIM)], 2), valid))
        dd = (lo - lo_ref)
        print('fe shifts only asset slot 3 logits by 0.7:', float(dd[g == 3].mean()), float(dd[g != 3].abs().max()))
    install()
    data = E.Data(dev)
    fit = E.Fit(data, MODE, 'payout', 3, 0)
    t = time.time()
    snap = E.Snap(fit, dict(train=fit.sp['tr'], val=fit.sp['va'], test=fit.sp['te']), 'test',
                  ROOT / 'smoke' / 'panelfe_payout.json')
    net, sel = fit.train(fit.sp['tr'], 2, val_rows=fit.sp['va'], snap=snap)
    base = getattr(net, '_orig_mod', net)
    unk = int((~fit.known[data.asset[fit.sp['te']]]).sum())
    last = snap.log['snapshots'][-1]
    print('fold 3', f'{time.time() - t:.1f}s for 2 epochs + 3 snapshots', 'known assets', int(fit.known.sum()),
          'unknown test rows', unk, 'slot0 emb norm', float(base.emb.weight[0].norm()),
          'val curve', [round(v, 5) for v in sel['val_curve']], 'test corr', round(last['metric']['test_corr'], 4),
          'grad groups', {k: round(v, 6) for k, v in last['gradients']['groups'].items()},
          'gpu peak GB', round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == 'cuda' else None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['link', 'smoke', 'worker', 'status', 'assemble', 'publish'])
    cmd = ap.parse_args().command
    if cmd in ('worker', 'status', 'assemble'):
        install()
    dict(link=link, smoke=smoke, worker=lambda: E.worker(), status=lambda: E.status(),
         assemble=lambda: E.assemble(), publish=publish)[cmd]()
