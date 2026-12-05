"""E259: panel Transformer with EITHER asset fixed effects OR learnable asset embeddings, CORR / PAYOUT.

E248's Transformer block (d_model 60, 4 heads, feed-forward 120, one post-norm encoder layer,
sinusoidal positions, input dropout 0.1, last position -> Linear(60, 1) -> sigmoid) run as ONE
shared panel block for every asset, with ONE asset-specific part per arm, exactly as E251 did for
the LSTM:

  * `panelfe`: a learnable per-asset logit bias b_k (init 0) added before the sigmoid;
    the in-projection stays Linear(33, 60).
  * `panelemb`: an 8-dim learnable asset embedding (nn.Embedding default init N(0, 1))
    concatenated to every step's 33 features, so the in-projection is Linear(41, 60). No bias.

Losses: CORR (minus per-date Pearson) and PAYOUT (minus per-date 0.1*Pearson + MMC on meta dates).
Asset slots come from the rows of the phase being trained; assets absent from it use slot 0
(zero, no gradient). Everything else is E246's own code, imported: data
(crypto/v2.0-e205-ts-momentum3), walls, folds, 4-date batches, objectives, Adam lr 1e-3 with no
weight decay, early stopping (here max 1000 epochs, patience 1000, at the user's request; E246
uses 150 / 15), refit on train+val, diagnostics snapshots,
the lock-file worker and the 3-seed rank average.

    python3 experiments/e259_transformer_panel_fe.py link
    python3 experiments/e259_transformer_panel_fe.py smoke
    python3 experiments/e259_transformer_panel_fe.py worker
    python3 experiments/e259_transformer_panel_fe.py status | assemble | publish

`publish` symlinks units and portfolios into E246's fits/ so experiments/e246_report.py shows them.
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
_E246 = dict(build_net=E.build_net, units=E.units, grads=E.Snap.grads, variant_rows=E.variant_rows)
from experiments import e248_transformer_walkforward as T  # noqa: E402  (patches E on import)
# undo E248's import-time patches; install() sets what E259 needs
E.ROOT, E.build_net, E.units, E.Snap.grads, E.variant_rows = (E246_ROOT, _E246['build_net'], _E246['units'],
                                                              _E246['grads'], _E246['variant_rows'])

ROOT = REPO / 'results/reports/crypto/e259_transformer_panel_fe'
MAX_EPOCHS, PATIENCE = 1000, 1000     # user: 1000 epochs, patience 1000 (E246 uses 150 / 15)
EMB_DIM = 8
ARMS = {'panelfe': (True, False), 'panelemb': (False, True)}   # (fe, emb)
LOSSES = ['corr', 'payout']
SHARED = ['prepared.npz', 'covered_keys.parquet', 'folds.json', 'universe.parquet', 'PREPARED.json', 'refs']


def tag_of(loss, arm):
    return f'tf_{arm}_{loss}'


def units(arms=tuple(ARMS)):
    out = []
    for fold in reversed(range(len(E.REFITS))):
        for arm in arms:
            for loss in LOSSES:
                for seed in E.SEEDS:
                    tag = tag_of(loss, arm)
                    out.append(dict(mode=arm, loss=loss, fold=fold, seed=seed, tag=tag, name=f'{tag}_f{fold}_s{seed}'))
    return out


def build_net(n_assets, n_in=33, emb=EMB_DIM, use_fe=True, use_emb=True):
    """E248's Transformer as one shared block on [x, e_k] (if use_emb), plus a per-asset logit
    bias (if use_fe). Slot 0 is the unknown asset: zero embedding, zero effect, no gradient."""
    import torch
    from torch import nn
    import torch.nn.functional as F
    emb = emb if use_emb else 0
    tf = T.build_net(1, n_in=n_in + emb)             # same draw order as E248 for the Transformer part

    class PanelTF(type(tf)):
        def __init__(self):
            nn.Module.__init__(self)
            for k, v in vars(tf).items():
                setattr(self, k, v)
            self.use_fe, self.use_emb = use_fe, use_emb
            self.emb = nn.Embedding(n_assets + 1, emb, padding_idx=0) if use_emb else None
            self.fe = nn.Embedding(n_assets + 1, 1, padding_idx=0) if use_fe else None
            if use_fe:
                nn.init.zeros_(self.fe.weight)

        def forward(self, x, valid, g=None):
            n, L, _ = x.shape
            xe = self.drop_in(x)
            if self.use_emb:
                xe = torch.cat([xe, self.emb(g)[:, None, :].expand(-1, L, -1)], dim=2)
            h = xe @ self.w_in[0].T + self.b_in[0] + self.pe[-L:]
            q, k, v = (h @ self.w_qkv[0].T + self.b_qkv[0]).chunk(3, dim=-1)
            dh = self.H // self.nh
            sp = lambda t: t.reshape(n, L, self.nh, dh).transpose(1, 2)
            q, k, v = sp(q), sp(k), sp(v)
            s = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
            s = s.masked_fill(~valid[:, None, None, :], float('-inf'))
            a = self.drop(torch.softmax(s, dim=-1))
            att = (a @ v).transpose(1, 2).reshape(n, L, self.H)
            ln = lambda z, w, b: F.layer_norm(z, (self.H,)) * w[0] + b[0]
            h = ln(h + self.drop(att @ self.w_o[0].T + self.b_o[0]), self.ln1_w, self.ln1_b)
            ff = self.drop(F.relu(h @ self.w_1[0].T + self.b_1[0])) @ self.w_2[0].T + self.b_2[0]
            h = ln(h + self.drop(ff), self.ln2_w, self.ln2_b)
            out = (h[:, -1] @ self.w_out[0].T).squeeze(-1) + self.b_out[0, 0]
            return torch.sigmoid(out + self.fe(g)[:, 0] if self.use_fe else out)

    return PanelTF()


def install():
    """Point E246's module at E259: root, units, network, per-phase asset slots, gradients."""
    E.ROOT = ROOT
    E.MAX_EPOCHS, E.PATIENCE = MAX_EPOCHS, PATIENCE
    E.units = units
    E.variant_rows = variant_rows
    E.Fit.predict.__defaults__ = (2048,)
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
    """E248's per-block gradient/weight norms plus asset_emb / asset_fe groups."""
    import torch
    base = getattr(net, '_orig_mod', net)
    rows = self.probe
    p, y, days, mg, hm = self.fit.terms(net, rows)
    loss = E.objective(self.fit.loss, p, y, days, mg, hm)
    names = [nm for nm, _ in base.named_parameters()]
    params = [q for _, q in base.named_parameters()]
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    G = {nm: (torch.zeros_like(q) if gr is None else gr) for nm, q, gr in zip(names, params, gs)}
    W = {nm: q.detach() for nm, q in zip(names, params)}
    n2 = lambda t: float((t.double() ** 2).sum())
    H = base.H

    def part(src, item):
        if isinstance(item, tuple):
            nm, j = item
            return n2(src[nm][:, j * H:(j + 1) * H])
        return n2(src[item])

    groups = {g: math.sqrt(sum(part(G, it) for it in items)) for g, items in T.GROUPS}
    weights = {g: math.sqrt(sum(part(W, it) for it in items)) for g, items in T.GROUPS}
    for nm, key in (('asset_emb', 'emb.weight'), ('asset_fe', 'fe.weight')):
        if key in G:
            groups[nm], weights[nm] = math.sqrt(n2(G[key])), math.sqrt(n2(W[key]))
    total = math.sqrt(sum(n2(v) for v in G.values()))
    return dict(total=total, data=total, penalty=0.0, probe_rows=int(len(rows)), groups=groups), weights


def variant_rows():
    ks = pd.read_parquet(ROOT / 'covered_keys.parquet')
    for arm, loss in [(a, l) for a in ARMS for l in LOSSES]:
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
    n = 0
    names = [u['name'] for u in units()] + [tag_of(l, a) for a in ARMS for l in LOSSES]
    for name in names:
        src, dst = ROOT / 'fits' / name, E246_ROOT / 'fits' / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
            n += 1
    print('published', n)


def smoke():
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.rand(16, E.SEQ, 33, device=dev) - 0.5
    valid = torch.ones(16, E.SEQ, dtype=torch.bool, device=dev)
    valid[:8, :30] = False
    g = torch.tensor([0, 1, 2, 3, 4, 5, 1, 2] * 2, device=dev)
    zeros = x.new_zeros(16, E.SEQ, EMB_DIM)
    with torch.no_grad():
        torch.manual_seed(0); fe = build_net(5, use_fe=True, use_emb=False).to(dev).eval()
        torch.manual_seed(0); ref = T.build_net(1).to(dev).eval()
        d = float((fe(x, valid, g) - ref(x, valid)).abs().max())
        print('FE-only at init == E248 Transformer as one shared block (same seed):', d); assert d < 1e-6
        fe.fe.weight[3] = 0.7
        dd = torch.logit(fe(x, valid, g)) - torch.logit(ref(x, valid))
        print('FE moves only slot 3 logits:', float(dd[g == 3].mean()), float(dd[g != 3].abs().max()))
        assert abs(float(dd[g == 3].mean()) - 0.7) < 1e-4 and float(dd[g != 3].abs().max()) < 1e-5
        torch.manual_seed(0); em = build_net(5, use_fe=False, use_emb=True).to(dev).eval()
        assert em.fe is None and em.w_in.shape[-1] == 33 + EMB_DIM
        em.emb.weight.zero_()
        ref2 = T.build_net(1, n_in=33 + EMB_DIM).to(dev).eval()
        for nm, q in ref2.named_parameters():
            q.copy_(getattr(em, nm))
        d = float((em(x, valid, g) - ref2(torch.cat([x, zeros], 2), valid)).abs().max())
        print('emb-only with zero embedding == E248 Transformer on [x, 0]:', d); assert d < 1e-6
    install()
    data = E.Data(dev)
    for arm in ARMS:
        fit = E.Fit(data, arm, 'payout', 3, 0)
        t = time.time()
        snap = E.Snap(fit, dict(train=fit.sp['tr'], val=fit.sp['va'], test=fit.sp['te']), 'test',
                      ROOT / 'smoke' / f'{arm}_payout.json')
        net, sel = fit.train(fit.sp['tr'], 1, val_rows=fit.sp['va'], snap=snap)
        last = snap.log['snapshots'][-1]
        print(arm, f'{time.time() - t:.1f}s for 1 epoch + 2 snapshots', 'known assets', int(fit.known.sum()),
              'val curve', [round(v, 5) for v in sel['val_curve']], 'test corr', round(last['metric']['test_corr'], 4),
              'grad groups', {k: round(v, 6) for k, v in last['gradients']['groups'].items() if k.startswith(('asset', 'head'))},
              'gpu peak GB', round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == 'cuda' else None,
              flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['link', 'smoke', 'worker', 'status', 'assemble', 'publish'])
    cmd = ap.parse_args().command
    if cmd in ('worker', 'status', 'assemble'):
        install()
    dict(link=link, smoke=smoke, worker=lambda: E.worker(), status=lambda: E.status(),
         assemble=lambda: E.assemble(), publish=publish)[cmd]()
