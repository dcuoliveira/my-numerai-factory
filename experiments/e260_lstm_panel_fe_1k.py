"""E260: E251's panel LSTM with EITHER asset FE OR learnable asset embeddings, CORR / PAYOUT,
trained up to 1000 epochs with patience 1000 (the user's setting; E246/E251 use 150 / 15).

The network, asset slots and every protocol detail are E251's (and through it E246's): this file
only changes the root, the losses (CORR, PAYOUT; no MSE), the arms (panelfe, panelemb) and the
training length. With patience equal to the epoch cap, selection runs all 1000 epochs on
selection-train and keeps the best validation epoch; the refit trains on train+val for that count.

    python3 experiments/e260_lstm_panel_fe_1k.py link
    python3 experiments/e260_lstm_panel_fe_1k.py smoke
    python3 experiments/e260_lstm_panel_fe_1k.py worker
    python3 experiments/e260_lstm_panel_fe_1k.py status | assemble | publish

Tags are lstm1k_<arm>_<loss>, so they sit beside E251's lstm_<arm>_<loss> in E246's fits/.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments import e246_lstm_walkforward as E  # noqa: E402
from experiments import e251_lstm_panel_fe as L  # noqa: E402  (no patching at import)

E246_ROOT = E.ROOT
ROOT = REPO / 'results/reports/crypto/e260_lstm_panel_fe_1k'
MAX_EPOCHS, PATIENCE = 1000, 1000
ARMS = ['panelfe', 'panelemb']
LOSSES = ['corr', 'payout']
SHARED = L.SHARED


def tag_of(loss, arm):
    return f'lstm1k_{arm}_{loss}'


def units(arms=tuple(ARMS)):
    out = []
    for fold in reversed(range(len(E.REFITS))):
        for arm in arms:
            for loss in LOSSES:
                for seed in E.SEEDS:
                    tag = tag_of(loss, arm)
                    out.append(dict(mode=arm, loss=loss, fold=fold, seed=seed, tag=tag, name=f'{tag}_f{fold}_s{seed}'))
    return out


def variant_rows():
    ks = pd.read_parquet(ROOT / 'covered_keys.parquet')
    for arm in ARMS:
        for loss in LOSSES:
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


def install():
    L.install()                                    # E251's network, per-phase slots, gradients
    E.ROOT = ROOT
    E.MAX_EPOCHS, E.PATIENCE = MAX_EPOCHS, PATIENCE
    E.units = units
    E.variant_rows = variant_rows


def link():
    (ROOT / 'fits').mkdir(parents=True, exist_ok=True)
    for name in SHARED:
        dst = ROOT / name
        if not dst.exists():
            dst.symlink_to(E246_ROOT / name)
    print('linked', sorted(p.name for p in ROOT.iterdir()))


def publish():
    n = 0
    for name in [u['name'] for u in units()] + [tag_of(l, a) for a in ARMS for l in LOSSES]:
        src, dst = ROOT / 'fits' / name, E246_ROOT / 'fits' / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
            n += 1
    print('published', n)


def smoke():
    import torch
    install()
    assert (E.ROOT, E.MAX_EPOCHS, E.PATIENCE) == (ROOT, 1000, 1000) and len(E.units()) == 48
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = E.Data(dev)
    for arm in ARMS:
        fit = E.Fit(data, arm, 'corr', 3, 0)
        t = time.time()
        net, sel = fit.train(fit.sp['tr'], 2, val_rows=fit.sp['va'])
        base = getattr(net, '_orig_mod', net)
        print(arm, f'{time.time() - t:.1f}s for 2 epochs', 'fe', base.fe is not None, 'emb', base.emb is not None,
              'val curve', [round(v, 5) for v in sel['val_curve']], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['link', 'smoke', 'worker', 'status', 'assemble', 'publish'])
    cmd = ap.parse_args().command
    if cmd in ('worker', 'status', 'assemble'):
        install()
    dict(link=link, smoke=smoke, worker=lambda: E.worker(), status=lambda: E.status(),
         assemble=lambda: E.assemble(), publish=publish)[cmd]()
