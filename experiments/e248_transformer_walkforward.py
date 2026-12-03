"""E248: per-asset Transformer on crypto/v2.0-e205-ts-momentum3, PAYOUT loss.

The E246 walk-forward protocol with the network swapped. Only E246's best LSTM cell is
re-run: per-asset (an independent parameter block per asset, trained jointly in 4-date
batches) on minus the per-date 0.1*Pearson + MMC. Everything except the network is E246's own
code, imported: data, walls, folds, batches, objective, Adam lr 1e-3 with no weight decay,
early stopping (max 150, patience 15), refit on train+val, the diagnostics snapshots, the
lock-file worker and the 3-seed rank average.

Network, matched to the LSTM's parameterization (60 wide, 1 layer, sequence 84, input
dropout 0.1, last step -> Linear(60, 1) -> sigmoid, PyTorch-default init everywhere):

  x (84 x 33) -> dropout 0.1 -> Linear(33, 60) + sinusoidal position
  -> one nn.TransformerEncoderLayer(d_model 60, nhead 4, dim_feedforward 120, dropout 0.1,
     relu, post-norm), key-padding mask on the left-padded steps
  -> the last position (date D) -> Linear(60, 1) -> sigmoid

dim_feedforward is 120 (2x d_model), not PyTorch's 2048, so a block has ~32k parameters
against the LSTM's ~22.6k; the default 2048 would be ~270k per asset. The layer reproduces
nn.TransformerEncoderLayer's equations and initialisation (in_proj xavier_uniform with zero
bias, out_proj zero bias, linear1/linear2/heads nn.Linear default, LayerNorm 1/0), checked
against it in `smoke`.

    python3 experiments/e248_transformer_walkforward.py link      # share E246's prepared arrays and refs
    python3 experiments/e248_transformer_walkforward.py smoke
    python3 experiments/e248_transformer_walkforward.py worker
    python3 experiments/e248_transformer_walkforward.py status | assemble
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
ROOT = REPO / 'results/reports/crypto/e248_transformer_walkforward'
E.ROOT = ROOT                                   # every E246 function reads the module global
D_MODEL, NHEAD, D_FF, DROPOUT = 60, 4, 120, 0.1
TAG = 'tf_asset_payout'
SHARED = ['prepared.npz', 'covered_keys.parquet', 'folds.json', 'universe.parquet', 'PREPARED.json', 'refs']


def units():
    out = []
    for fold in reversed(range(len(E.REFITS))):
        for seed in E.SEEDS:
            out.append(dict(mode='asset', loss='payout', fold=fold, seed=seed, tag=TAG,
                            name=f'{TAG}_f{fold}_s{seed}'))
    return out


def build_net(groups, n_in=33, d=D_MODEL, nhead=NHEAD, dff=D_FF, dropout=DROPOUT):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class SeqTransformer(nn.Module):
        """One post-norm TransformerEncoderLayer with G independent parameter blocks."""

        def __init__(self):
            super().__init__()
            G = groups
            self.G, self.H, self.nh = G, d, nhead

            def lin(out_f, in_f, bias=True):
                k = 1.0 / math.sqrt(in_f)                    # nn.Linear default (kaiming a=sqrt5)
                w = nn.Parameter(torch.empty(G, out_f, in_f).uniform_(-k, k))
                b = nn.Parameter(torch.empty(G, out_f).uniform_(-k, k)) if bias else None
                return w, b

            self.w_in, self.b_in = lin(d, n_in)
            xb = math.sqrt(6.0 / (d + 3 * d))                  # xavier_uniform on the (3d, d) in_proj
            self.w_qkv = nn.Parameter(torch.empty(G, 3 * d, d).uniform_(-xb, xb))
            self.b_qkv = nn.Parameter(torch.zeros(G, 3 * d))
            self.w_o, _ = lin(d, d, bias=False)
            self.b_o = nn.Parameter(torch.zeros(G, d))         # MHA zeroes out_proj.bias
            self.w_1, self.b_1 = lin(dff, d)
            self.w_2, self.b_2 = lin(d, dff)
            self.ln1_w = nn.Parameter(torch.ones(G, d)); self.ln1_b = nn.Parameter(torch.zeros(G, d))
            self.ln2_w = nn.Parameter(torch.ones(G, d)); self.ln2_b = nn.Parameter(torch.zeros(G, d))
            self.w_out, self.b_out = lin(1, d)
            self.drop_in = nn.Dropout(dropout)
            self.drop = nn.Dropout(dropout)
            pos = torch.arange(E.SEQ, dtype=torch.float32)[:, None]
            div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
            pe = torch.zeros(E.SEQ, d)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer('pe', pe)

        def _p(self, name, g):
            p = getattr(self, name)
            return p[0] if self.G == 1 else p[g]

        def _lin(self, x, w, b):
            # x [n, L, i]; w [o, i] shared or [n, o, i] per row
            if w.dim() == 2:
                y = x @ w.T
                return y + b if b is not None else y
            y = torch.einsum('nli,noi->nlo', x, w)
            return y + b[:, None] if b is not None else y

        def _ln(self, x, w, b):
            y = F.layer_norm(x, (self.H,))
            return y * (w if w.dim() == 1 else w[:, None]) + (b if b.dim() == 1 else b[:, None])

        def forward(self, x, valid, g=None):
            P = lambda nm: self._p(nm, g)
            n, L, _ = x.shape
            h = self._lin(self.drop_in(x), P('w_in'), P('b_in')) + self.pe[-L:]
            qkv = self._lin(h, P('w_qkv'), P('b_qkv'))
            q, k, v = qkv.chunk(3, dim=-1)
            dh = self.H // self.nh
            sp = lambda t: t.reshape(n, L, self.nh, dh).transpose(1, 2)
            q, k, v = sp(q), sp(k), sp(v)
            s = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
            s = s.masked_fill(~valid[:, None, None, :], float('-inf'))
            a = self.drop(torch.softmax(s, dim=-1))
            att = (a @ v).transpose(1, 2).reshape(n, L, self.H)
            h = self._ln(h + self.drop(self._lin(att, P('w_o'), P('b_o'))), P('ln1_w'), P('ln1_b'))
            ff = self._lin(self.drop(F.relu(self._lin(h, P('w_1'), P('b_1')))), P('w_2'), P('b_2'))
            h = self._ln(h + self.drop(ff), P('ln2_w'), P('ln2_b'))
            last = h[:, -1]                                     # date D: always a valid step
            w, b = P('w_out'), P('b_out')
            out = (last @ w.T).squeeze(-1) + b[0] if w.dim() == 2 else (last * w[:, 0]).sum(1) + b[:, 0]
            return torch.sigmoid(out)

    return SeqTransformer()


GROUPS = [('in_proj', ['w_in', 'b_in']), ('W_q', [('w_qkv', 0)]), ('W_k', [('w_qkv', 1)]),
          ('W_v', [('w_qkv', 2)]), ('qkv_bias', ['b_qkv']), ('attn_out', ['w_o', 'b_o']),
          ('ffn_1', ['w_1', 'b_1']), ('ffn_2', ['w_2', 'b_2']),
          ('layernorm', ['ln1_w', 'ln1_b', 'ln2_w', 'ln2_b']), ('head', ['w_out', 'b_out'])]


def grads(self, net):
    """Snap.grads for the Transformer: gradient and weight norms per block."""
    import torch
    rows = self.probe
    p, y, days, mg, hm = self.fit.terms(net, rows)
    loss = E.objective(self.fit.loss, p, y, days, mg, hm)
    base = getattr(net, '_orig_mod', net)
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

    groups = {g: math.sqrt(sum(part(G, it) for it in items)) for g, items in GROUPS}
    weights = {g: math.sqrt(sum(part(W, it) for it in items)) for g, items in GROUPS}
    total = math.sqrt(sum(n2(v) for v in G.values()))
    return dict(total=total, data=total, penalty=0.0, probe_rows=int(len(rows)), groups=groups), weights


# Wire the Transformer into E246's pipeline.
E.build_net = build_net
E.units = units
E.Snap.grads = grads
E.Fit.predict.__defaults__ = (2048,)               # per-row weight gathers + 84x84 attention: smaller chunks


def variant_rows():
    ks = pd.read_parquet(ROOT / 'covered_keys.parquet')
    parts = []
    for u in units():
        path = ROOT / 'fits' / u['name'] / 'predictions.parquet'
        if not path.exists():
            yield TAG, None, ks
            return
        parts.append(pd.read_parquet(path).assign(seed=u['seed'], fold=u['fold']))
    yield TAG, pd.concat(parts), ks


E.variant_rows = variant_rows


def link():
    """Share E246's prepared arrays, folds, universe and ridge references (read-only), and its
    per-asset PAYOUT LSTM units for the side-by-side report."""
    (ROOT / 'fits').mkdir(parents=True, exist_ok=True)
    for name in SHARED:
        dst = ROOT / name
        if not dst.exists():
            dst.symlink_to(E246_ROOT / name)
    for d in list((E246_ROOT / 'fits').glob('asset_payout_f*_s*')) + [E246_ROOT / 'fits' / 'lstm_asset_payout']:
        dst = ROOT / 'fits' / d.name
        if not dst.exists():
            dst.symlink_to(d)
    print('linked', sorted(p.name for p in ROOT.iterdir()))


def smoke():
    import torch
    from torch import nn
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0)
    net = build_net(1).to(dev).eval()
    ref = nn.TransformerEncoderLayer(D_MODEL, NHEAD, D_FF, DROPOUT, batch_first=True).to(dev).eval()
    inp, head = nn.Linear(33, D_MODEL).to(dev), nn.Linear(D_MODEL, 1).to(dev)
    with torch.no_grad():
        inp.weight.copy_(net.w_in[0]); inp.bias.copy_(net.b_in[0])
        ref.self_attn.in_proj_weight.copy_(net.w_qkv[0]); ref.self_attn.in_proj_bias.copy_(net.b_qkv[0])
        ref.self_attn.out_proj.weight.copy_(net.w_o[0]); ref.self_attn.out_proj.bias.copy_(net.b_o[0])
        ref.linear1.weight.copy_(net.w_1[0]); ref.linear1.bias.copy_(net.b_1[0])
        ref.linear2.weight.copy_(net.w_2[0]); ref.linear2.bias.copy_(net.b_2[0])
        ref.norm1.weight.copy_(net.ln1_w[0]); ref.norm1.bias.copy_(net.ln1_b[0])
        ref.norm2.weight.copy_(net.ln2_w[0]); ref.norm2.bias.copy_(net.ln2_b[0])
        head.weight.copy_(net.w_out[0]); head.bias.copy_(net.b_out[0])
        x = torch.randn(64, E.SEQ, 33, device=dev)
        valid = torch.ones(64, E.SEQ, dtype=torch.bool, device=dev)
        valid[:32, :40] = False                       # left padding on half the rows
        a = net(x, valid)
        b = torch.sigmoid(head(ref(inp(x) + net.pe, src_key_padding_mask=~valid)[:, -1])).squeeze(-1)
        print('vs nn.TransformerEncoderLayer max diff', float((a - b).abs().max()))
        assert float((a - b).abs().max()) < 1e-5
        c = net(x[:32, 40:], valid[:32, 40:])
        print('masked padding == shorter sequence', float((a[:32] - c).abs().max()))
        assert float((a[:32] - c).abs().max()) < 1e-5
        net3 = build_net(3).to(dev).eval()
        g = torch.tensor([0, 1, 2, 1] * 16, device=dev)
        e = net3(x, valid, g)
        for k in range(3):
            single = build_net(1).to(dev).eval()
            for nm, q in single.named_parameters():
                q.copy_(getattr(net3, nm)[k:k + 1])
            m = g == k
            assert float((single(x[m], valid[m]) - e[m]).abs().max()) < 1e-5
        print('per-asset blocks == independent nets: ok')
        print('parameters per block', sum(q[0].numel() for q in net.parameters()))
    data = E.Data(dev)
    fit = E.Fit(data, 'asset', 'payout', 3, 0)
    t = time.time()
    snap = E.Snap(fit, dict(train=fit.sp['tr'], val=fit.sp['va'], test=fit.sp['te']), 'test',
                  ROOT / 'smoke' / 'asset_payout.json')
    net, sel = fit.train(fit.sp['tr'], 2, val_rows=fit.sp['va'], snap=snap)
    last = snap.log['snapshots'][-1]
    print('fold 3 groups', fit.groups, f'{time.time() - t:.1f}s for 2 epochs + 3 snapshots',
          'val curve', [round(v, 5) for v in sel['val_curve']], 'test corr', round(last['metric']['test_corr'], 4),
          'grad groups', {k: round(v, 5) for k, v in last['gradients']['groups'].items()},
          'gpu peak GB', round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == 'cuda' else None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['link', 'smoke', 'worker', 'status', 'assemble'])
    cmd = ap.parse_args().command
    dict(link=link, smoke=smoke, worker=E.worker, status=E.status, assemble=E.assemble)[cmd]()
