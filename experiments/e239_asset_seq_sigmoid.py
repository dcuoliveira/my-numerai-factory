"""E239: per-asset LSTM / Transformer with a sigmoid regression head on full design-C states.

Inputs are the seven explicit, uncompressed E218 design-C matrices: one row per calendar
step = the 296-asset vocabulary x standardized TSFM width (up to 303,104 columns).  A row
at step s is predicted from the C rows of the L steps ending at s.  Because a C row depends
only on the date, each network's first layer (a learned linear projection of the full C row)
is evaluated once per unique date in a batch and the sequence is gathered from those
projections, which keeps a per-asset fit on 300k-wide inputs cheap.

Protocol mirrors E218: original E206 target20 splits, the same per-asset train / validation /
final-fit / test rows, selection-phase C for tuning and final-phase C for the refit.
20 random trials per asset and family, validation MSE with early stopping, refit on the
final-fit rows for the selected trial's best epoch count, predict the E218 test rows.

Subcommands
  worker   claim (config, asset, family) units from a lock-file queue on one GPU and fit them
  assemble write fits/<tag>/predictions.parquet for every complete portfolio
  status   per-portfolio progress
  report   score the 14 portfolios with the 21 E236 rows on E236's 40,652 common keys
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'experiments')]
from experiments import e206_momentum3_tsfm as E  # noqa: E402

# Scratch base is overridable for hosts outside the Vision NFS pool (westeros).
SCRATCH = Path(os.environ.get('E239_SCRATCH', '/scratch/danielco'))
ROOT = REPO / 'results/reports/crypto/e239_asset_seq_sigmoid'
SCR = SCRATCH / 'e239_asset_seq_sigmoid'
E218 = REPO / 'results/reports/crypto/e218_asset_ktz_states'
E218_SCR = SCRATCH / 'e218_asset_ktz_states'
SOURCE = REPO / 'results/reports/crypto/e206_momentum3_tsfm'
SOURCE_SCR = SCRATCH / 'e206_momentum3_tsfm'
E236 = REPO / 'results/reports/crypto/e236_e218_completed_heads'
E236_SCR = SCRATCH / 'e236_e218_completed_heads'
# Mixed precision (fp16 inputs + autocast) on Turing cards; fp32 on CPU and on Pascal,
# whose fp16 throughput is 1/64 of fp32.  Set per process by the worker.
PRECISION = {'fp16': True}
FAMILIES = ['lstm', 'transformer']
TRIALS = 20
SEQ_LENS = [5, 10, 20, 40]
PAD = max(SEQ_LENS)
MAX_EPOCHS = 150
PATIENCE = 15
STALE_SECONDS = 1800
save, parquet = E.save, E.parquet


def plan():
    return json.loads((E218 / 'plan.json').read_text())


def seed_of(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)


def sample_trials(config_id, family, asset, n):
    rng = np.random.default_rng(seed_of('E239', config_id, family, asset))
    trials = []
    for t in range(n):
        hp = dict(seq_len=int(rng.choice(SEQ_LENS)), dropout=float(rng.choice([0., .1, .3])),
                  lr=float(10 ** rng.uniform(-4, -2.5)), weight_decay=float(10 ** rng.uniform(-5, 0)),
                  batch=int(rng.choice([32, 64, 128])))
        if family == 'lstm':
            hp.update(proj=int(rng.choice([8, 16, 32, 64])), hidden=int(rng.choice([16, 32, 64])),
                      layers=int(rng.choice([1, 2])))
        else:
            hp.update(d_model=int(rng.choice([16, 32, 64])), heads=int(rng.choice([2, 4])),
                      layers=int(rng.choice([1, 2, 3])), ff=int(rng.choice([2, 4])))
        hp['seed'] = seed_of('E239', config_id, family, asset, t)
        trials.append(hp)
    return trials


# ----------------------------------------------------------------------------- model
def build_net(family, width, hp, mean):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            d = hp['proj'] if family == 'lstm' else hp['d_model']
            self.proj = nn.Linear(width, d)
            self.drop = nn.Dropout(hp['dropout'])
            if family == 'lstm':
                self.core = nn.LSTM(d, hp['hidden'], hp['layers'], batch_first=True,
                                    dropout=hp['dropout'] if hp['layers'] > 1 else 0.)
                out = hp['hidden']
            else:
                self.pos = nn.Parameter(torch.randn(hp['seq_len'], d) * .02)
                layer = nn.TransformerEncoderLayer(d, hp['heads'], d * hp['ff'], hp['dropout'],
                                                   batch_first=True, norm_first=True)
                self.core = nn.TransformerEncoder(layer, hp['layers'], enable_nested_tensor=False)
                self.norm = nn.LayerNorm(d)
                out = d
            # Sigmoid regression head: small output weights, bias at the training-mean logit.
            self.head = nn.Linear(out, 1)
            with torch.no_grad():
                self.head.weight.mul_(1e-3)
                m = float(np.clip(mean, 1e-6, 1 - 1e-6))
                self.head.bias.fill_(np.log(m / (1 - m)))

        def forward(self, z):
            z = self.drop(z)
            if family == 'lstm':
                h, _ = self.core(z)
                h = h[:, -1]
            else:
                h = self.norm(self.core(z + self.pos)[:, -1])
            with torch.autocast(h.device.type, enabled=False):
                return torch.sigmoid(self.head(h.float())).squeeze(-1)

    return Net()


class Device:
    """Design-C matrices for one configuration, resident on the GPU in fp16 with PAD zero rows."""

    def __init__(self, config_id, device):
        import torch
        self.config_id, self.device = config_id, device
        dtype = torch.float16 if PRECISION['fp16'] else torch.float32
        self.c = {}
        for phase in ['selection', 'final']:
            src = np.load(E218_SCR / 'inputs' / config_id / f'{phase}.npy', mmap_mode='r')
            t = torch.zeros((PAD + src.shape[0], src.shape[1]), dtype=dtype, device=device)
            for a in range(0, src.shape[0], 64):
                block = np.array(src[a:a + 64], dtype=np.float32)
                if not np.isfinite(block).all() or np.abs(block).max() > 6e4:
                    raise RuntimeError(f'{config_id}/{phase}: C rows {a}.. not representable in fp16')
                t[PAD + a:PAD + a + len(block)] = torch.from_numpy(block).to(device=device, dtype=dtype)
            self.c[phase] = t
        self.width = self.c['final'].shape[1]


def windows(steps, seq_len):
    return steps[:, None] + np.arange(-seq_len + 1, 1)[None, :] + PAD


def predict(net, c, win, chunk=256):
    import torch
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast(c.device.type, dtype=torch.float16, enabled=PRECISION['fp16']):
        for a in range(0, len(win), chunk):
            idx = torch.as_tensor(win[a:a + chunk], device=c.device)
            uniq, inv = torch.unique(idx, return_inverse=True)
            out.append(net(net.proj(c[uniq])[inv]).float())
    return torch.cat(out).cpu().numpy().astype(np.float64)


def train(family, c, hp, steps, y, epochs, val=None, heartbeat=None):
    """Fit one network. With `val`=(steps, y): early stopping on validation MSE, returns curve.
    Without: exactly `epochs` epochs (the refit)."""
    import torch
    torch.manual_seed(hp['seed'])
    gen = np.random.default_rng(hp['seed'])
    net = build_net(family, c.shape[1], hp, float(np.mean(y))).to(c.device)
    opt = torch.optim.AdamW(net.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    scaler = torch.amp.GradScaler(c.device.type, enabled=PRECISION['fp16'])
    win = windows(steps, hp['seq_len'])
    yt = torch.as_tensor(y, dtype=torch.float32, device=c.device)
    vwin = windows(val[0], hp['seq_len']) if val is not None else None
    curve, train_curve, best, best_epoch, best_pred = [], [], np.inf, 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        order = gen.permutation(len(win))
        total = 0.
        for a in range(0, len(order), hp['batch']):
            b = order[a:a + hp['batch']]
            idx = torch.as_tensor(win[b], device=c.device)
            uniq, inv = torch.unique(idx, return_inverse=True)
            with torch.autocast(c.device.type, dtype=torch.float16, enabled=PRECISION['fp16']):
                pred = net(net.proj(c[uniq])[inv])
            loss = torch.mean((pred.float() - yt[b]) ** 2)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss) * len(b)
        train_curve.append(total / len(win))
        if not np.isfinite(train_curve[-1]):
            break
        if val is not None:
            vp = predict(net, c, vwin)
            mse = float(np.mean((vp - val[1]) ** 2))
            curve.append(mse)
            if mse < best - 1e-9:
                best, best_epoch, best_pred = mse, epoch, vp
            elif epoch - best_epoch >= PATIENCE:
                break
        if heartbeat:
            heartbeat()
    return net, dict(train_mse=train_curve, val_mse=curve, best_val_mse=best, best_epoch=best_epoch,
                     best_val_pred=best_pred)


# ----------------------------------------------------------------------------- data
_PANEL = []


def panel():
    if not _PANEL:
        _PANEL.append(pd.read_parquet(E218 / 'panel.parquet'))
    return _PANEL[0]


def asset_units(config):
    """Per-asset row sets exactly as E218.fit builds them."""
    p = panel()
    common = np.load(SOURCE_SCR / 'common_rows.npy')
    vs = np.load(E218_SCR / 'inputs' / config['id'] / 'selection_valid.npy')
    vf = np.load(E218_SCR / 'inputs' / config['id'] / 'final_valid.npy')
    ridge = pd.read_parquet(SOURCE / 'fits' / config['source'] / 'predictions.parquet')
    assert np.array_equal(p.row.to_numpy(), np.arange(len(p))) and (p.index == np.arange(len(p))).all()
    allowed = np.zeros(len(p), bool)
    allowed[ridge.loc[ridge.prediction.notna(), 'row'].to_numpy()] = True
    m_tr = common & p.train.to_numpy() & vs
    m_va = common & p.validation.to_numpy() & vs
    m_ft = common & p.final_fit.to_numpy() & vf
    m_te = allowed & vf
    units = {}
    for asset, idx in sorted(p.groupby('ucid', sort=True).indices.items()):
        idx = np.sort(idx)
        tr, va, ft, te = idx[m_tr[idx]], idx[m_va[idx]], idx[m_ft[idx]], idx[m_te[idx]]
        if len(tr) < 60 or len(va) < 20 or not len(te):
            continue
        units[str(asset)] = dict(tr=tr, va=va, ft=ft, te=te)
    return p, units


def fit_unit(family, dev, p, config_id, asset, rows, trials, max_epochs, heartbeat):
    step = p.step.to_numpy()
    y = p[E.TARGET].to_numpy()
    started = time.time()
    records = []
    for hp in trials:
        _, info = train(family, dev.c['selection'], hp, step[rows['tr']], y[rows['tr']], max_epochs,
                        val=(step[rows['va']], y[rows['va']]), heartbeat=heartbeat)
        records.append(dict(hp=hp, best_val_mse=info['best_val_mse'], best_epoch=info['best_epoch'],
                            val_mse=info['val_mse'], train_mse=info['train_mse'],
                            val_pred_std=float(np.std(info['best_val_pred'])) if info['best_val_pred'] is not None else None))
    ok = [r for r in records if np.isfinite(r['best_val_mse']) and r['best_epoch'] > 0]
    if not ok:
        raise RuntimeError('no trial produced a finite validation MSE')
    chosen = min(ok, key=lambda r: (r['best_val_mse'], records.index(r)))
    net, refit = train(family, dev.c['final'], chosen['hp'], step[rows['ft']], y[rows['ft']],
                       chosen['best_epoch'], heartbeat=heartbeat)
    pred = predict(net, dev.c['final'], windows(step[rows['te']], chosen['hp']['seq_len']))
    fit_pred = predict(net, dev.c['final'], windows(step[rows['ft']], chosen['hp']['seq_len']))
    if not np.isfinite(pred).all():
        raise RuntimeError('non-finite test predictions')
    record = dict(asset=asset, config=config_id, family=family, selected=chosen['hp'],
                  selected_index=records.index(chosen), selected_val_mse=chosen['best_val_mse'],
                  refit_epochs=chosen['best_epoch'], refit_train_mse=refit['train_mse'],
                  final_fit_mse=float(np.mean((fit_pred - y[rows['ft']]) ** 2)),
                  final_fit_pred_std=float(np.std(fit_pred)), test_pred_std=float(np.std(pred)),
                  parameters=int(sum(t.numel() for t in net.parameters())), width=dev.width,
                  rows=dict(train=len(rows['tr']), validation=len(rows['va']), final_fit=len(rows['ft']), test=len(rows['te'])),
                  trials=records, seconds=time.time() - started, host=socket.gethostname(),
                  precision='fp16-autocast' if PRECISION['fp16'] else 'fp32', device=str(dev.device),
                  note='weights not retained (per-user quota); refit reproducible from selected hp/seed up to GPU nondeterminism')
    data = pd.DataFrame(dict(row=p.row.iloc[rows['te']].to_numpy(), prediction=pred))
    return data, record


# ----------------------------------------------------------------------------- queue
def claim(lock):
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.exists() and time.time() - lock.stat().st_mtime > STALE_SECONDS:
        try:
            lock.unlink()
            print('RECLAIMED stale', lock, flush=True)
        except FileNotFoundError:
            pass
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, 'w') as f:
        json.dump(dict(host=socket.gethostname(), pid=os.getpid(), time=time.time()), f)
    return True


def worker(args):
    import torch
    if args.device == 'cpu':
        device = torch.device('cpu')
        torch.set_num_threads(int(os.environ.get('NMR_SLOT_CORES', os.environ.get('OMP_NUM_THREADS', '1'))))
        PRECISION['fp16'] = False
        name = 'cpu x%d' % torch.get_num_threads()
    else:
        assert torch.cuda.is_available(), 'E239 GPU worker needs a GPU'
        device = torch.device('cuda')
        torch.backends.cudnn.benchmark = False
        PRECISION['fp16'] = torch.cuda.get_device_capability(0)[0] >= 7 and not args.fp32
        name = torch.cuda.get_device_name(0)
    configs = plan()
    order = configs[args.offset % len(configs):] + configs[:args.offset % len(configs)]
    if args.configs:
        order = [c for c in order if c['id'] in args.configs.split(',')]
    families = args.families.split(',')
    print('WORKER', socket.gethostname(), os.environ.get('CUDA_VISIBLE_DEVICES'), name,
          'fp16' if PRECISION['fp16'] else 'fp32', flush=True)
    for config in order:
        p, units = asset_units(config)
        assets = sorted(units)[:args.limit_assets] if args.limit_assets else sorted(units)
        if args.reverse:
            assets = assets[::-1]
        todo = [(a, f) for a in assets for f in families
                if not (ROOT / 'fits' / f'{config["id"]}_{f}' / 'assets' / f'{a}.json').exists()]
        if not todo:
            continue
        dev = None
        for asset, family in todo:
            tag = f'{config["id"]}_{family}'
            out = ROOT / 'fits' / tag / 'assets'
            if (out / f'{asset}.json').exists():
                continue
            lock = SCR / 'locks' / tag / f'{asset}.lock'
            if not claim(lock):
                continue
            try:
                if dev is None:
                    t0 = time.time()
                    dev = Device(config['id'], device)
                    print('LOADED', config['id'], dev.width, f'{time.time() - t0:.0f}s', flush=True)
                trials = sample_trials(config['id'], family, asset, args.trials)
                data, record = fit_unit(family, dev, p, config['id'], asset, units[asset], trials,
                                        args.max_epochs, heartbeat=lambda: os.utime(lock))
                out.mkdir(parents=True, exist_ok=True)
                parquet(out / f'{asset}.parquet', data)
                save(out / f'{asset}.json', record)
                print('ASSET', tag, asset, f'{record["seconds"]:.0f}s', 'val', f'{record["selected_val_mse"]:.5f}',
                      'L', record['selected']['seq_len'], 'ep', record['refit_epochs'], flush=True)
            except Exception as error:
                save(SCR / 'failures' / tag / f'{asset}.json',
                     dict(error=str(error), traceback=traceback.format_exc(), host=socket.gethostname(), time=time.time()))
                print('FAILED', tag, asset, error, flush=True)
            finally:
                try:
                    lock.unlink()
                except FileNotFoundError:
                    pass
        del dev
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if not args.no_assemble:
        assemble(args)


def assemble(args=None):
    for config in plan():
        p, units = asset_units(config)
        for family in FAMILIES:
            tag = f'{config["id"]}_{family}'
            root = ROOT / 'fits' / tag
            if (root / 'COMPLETE.json').exists():
                continue
            missing = [a for a in units if not (root / 'assets' / f'{a}.json').exists()]
            if missing:
                continue
            out = p.loc[p.test, ['row', 'ucid', 'symbol', 'date', E.TARGET, 'meta_model']].copy()
            out['prediction'] = np.nan
            for a in units:
                m = pd.read_parquet(root / 'assets' / f'{a}.parquet').set_index('row').prediction
                sel = out.row.isin(m.index)
                out.loc[sel, 'prediction'] = out.loc[sel, 'row'].map(m)
            parquet(root / 'predictions.parquet', out)
            save(root / 'COMPLETE.json', dict(task=dict(tag=tag, model=family + '_sigmoid'), assets=len(units),
                                              predictions=int(out.prediction.notna().sum()), time=time.time()))
            print('ASSEMBLED', tag, len(units), flush=True)


def status(args=None):
    for config in plan():
        _, units = asset_units(config)
        for family in FAMILIES:
            tag = f'{config["id"]}_{family}'
            done = sum((ROOT / 'fits' / tag / 'assets' / f'{a}.json').exists() for a in units)
            locks = len(list((SCR / 'locks' / tag).glob('*.lock'))) if (SCR / 'locks' / tag).exists() else 0
            fails = len(list((SCR / 'failures' / tag).glob('*.json'))) if (SCR / 'failures' / tag).exists() else 0
            print(f'{tag:16s} {done:4d}/{len(units)} running {locks} failure-records {fails}'
                  + ('  COMPLETE' if (ROOT / 'fits' / tag / 'COMPLETE.json').exists() else ''))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('worker')
    w.add_argument('--offset', type=int, default=0, help='start config index, spreads workers')
    w.add_argument('--configs', default='')
    w.add_argument('--families', default=','.join(FAMILIES))
    w.add_argument('--trials', type=int, default=TRIALS)
    w.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    w.add_argument('--limit-assets', type=int, default=0)
    w.add_argument('--device', choices=['gpu', 'cpu'], default='gpu')
    w.add_argument('--fp32', action='store_true', help='force fp32 on a GPU (automatic below compute capability 7)')
    w.add_argument('--reverse', action='store_true', help='walk assets last-to-first (meets forward workers at the end)')
    w.add_argument('--no-assemble', action='store_true', help='skip assembly at exit (hosts without the full fit tree)')
    w.add_argument('--root', default='', help='override output roots (smoke tests)')
    sub.add_parser('assemble')
    sub.add_parser('status')
    sub.add_parser('report')
    args = ap.parse_args()
    global ROOT, SCR
    if getattr(args, 'root', ''):
        ROOT = Path(args.root) / 'results'
        SCR = Path(args.root) / 'scratch'
    if args.cmd == 'worker':
        worker(args)
    elif args.cmd == 'assemble':
        assemble()
    elif args.cmd == 'status':
        status()
    elif args.cmd == 'report':
        from experiments.e239_report import report
        report()


if __name__ == '__main__':
    main()
