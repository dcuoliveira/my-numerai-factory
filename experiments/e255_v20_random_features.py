"""E255: E249's RFF and ROCKET generators on E247's v2.0 panel, heads C / A (per asset) and FE (panel + asset FE).

E249's code is imported unchanged; only its module globals are repointed from E206's momentum3 panel to E247's
v2.0 panel and common rows, and its two 33-feature literals are generalised to the panel's 22 features
(Panel's width assert, rff's W shape). 15 configs x 5 seeds x 3 heads = 225 fits; scoring averages the
seeds' predictions per (config, head) and writes an HTML section that E247's score() inlines.

    python3 experiments/e255_v20_random_features.py fit --config rff_rbf_bw1_d1024
    python3 experiments/e255_v20_random_features.py score
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e247_v20_tsfm_norms as M  # noqa: E402  (also repoints the E206 module at E247)
import e249_rff_momentum3 as R  # noqa: E402

E, N = M.E, M.N
ROOT = M.ROOT/'random_features'
TARGET = M.TARGET
R.ROOT, R.E206, R.E206_SCR = ROOT, M.ROOT, M.SCR


class Panel(R.Panel):
    """E249 Panel on E247's v2.0 panel (22 features) and E247's common training rows."""
    def __init__(self):
        p = pd.read_parquet(M.ROOT/'panel.parquet')
        assert (p.row.to_numpy() == np.arange(len(p))).all()
        self.p = p
        self.features = [c for c in p if c.startswith('feature_')]
        assert len(self.features) == 22
        self.y = p[TARGET].to_numpy(float)
        self.covered = p.covered.to_numpy(bool)
        self.common = common_rows(len(p))
        assert not (self.common & ~self.covered).any()
        self.cov_idx = np.flatnonzero(self.covered)
        self.pos = np.full(len(p), -1); self.pos[self.cov_idx] = np.arange(len(self.cov_idx))
        self.assets = p.ucid.to_numpy(); self.steps = p.step.to_numpy()
        self.n_steps = int(self.steps.max())+1


def common_rows(n):
    """E247's common training rows. Under E247_VARIANT=e256 the merged file may not exist yet while TSFM states
    are still being extracted; E255 only reads common rows on train / validation / final-fit dates (all before the
    fence, where E256's common rows are E247's -- e256_forward.merge asserts it), so E247's file padded with False
    for the forward rows is the same input."""
    path = M.SCR/'common_rows.npy'
    if path.exists():
        return np.load(path)
    assert getattr(M, 'VARIANT', '') == 'e256', path
    old = np.load(M.E247_ROOT/'cache'/'common_rows.npy')
    return np.r_[old, np.zeros(n-len(old), bool)]


def rff(P, cfg, seed):
    """E249 rff with the input width read from the panel instead of the literal 33."""
    x = P.p.loc[P.cov_idx, P.features].to_numpy(float)-.5
    med = R.bandwidth(P, cfg['kernel']); scale = cfg['mult']*med
    rng = np.random.default_rng(1000+seed); D = cfg['width']; k = x.shape[1]
    w = (rng.standard_normal((k, D)) if cfg['kernel'] == 'rbf' else rng.standard_cauchy((k, D)))/scale
    b = rng.uniform(0, 2*np.pi, D)
    z = np.empty((len(x), D), np.float32)
    for i in range(0, len(x), 20000):
        z[i:i+20000] = np.sqrt(2/D)*np.cos(x[i:i+20000]@w+b)
    return z, dict(median_distance=med, lengthscale=scale, distance='L1' if cfg['kernel'] == 'laplace' else 'L2', inputs=k)


R.Panel, R.rff = Panel, rff


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['fit', 'score'])
    ap.add_argument('--config', choices=R.CONFIGS)
    a = ap.parse_args()
    if a.command == 'fit':
        R.fit(a.config)
    else:
        from e255_score import score
        score()
