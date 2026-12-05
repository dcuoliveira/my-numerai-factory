"""E261: the E247 family on the full out-of-sample window 2025-01-01..2026-11-03, with no refitting.

    E247_VARIANT=full python3 experiments/e261_full_sample.py          # build, then score everything + PDF
    E247_VARIANT=full python3 experiments/e261_full_sample.py build    # join predictions only

E256's fits equal E247's (same per-asset alpha, rolling window and training rows -- checked for all 32 TSFM fits
to floating ulp), and E256's panel equals E247's before the fence with identical row ids. So each configuration's
E247 test predictions (2025-01-01..2026-02-19) and E256 forward predictions (2026-02-20..2026-11-03) are one
out-of-sample series of a single fitted model. This script joins them, per section, into ROOT:

  fits/<tag>/                        E247 per-asset TSFM x norm (32) -- E247 root + E256 root
  momentum_baseline.parquet          v2.0 feature ridge
  panel_fe/fits/<tag>/               E254 panel + FE (33)
  random_features/fits/<tag>/        E255 RFF / ROCKET (225)
  momentum3/{fits,momentum_baseline} E206 test predictions + E256 momentum3 forward predictions
  panel.parquet, grid.json, cache/common_rows.npy   E256's, with the test split widened to the full window

then runs E247's, E253's, E254's and E255's scoring under E247_VARIANT=full.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]
assert os.environ.get('E247_VARIANT') == 'full', 'run with E247_VARIANT=full'

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e247_v20_tsfm_norms as M  # noqa: E402

ROOT, OLD, FWD = M.ROOT, M.E247_ROOT, M.E256_ROOT
FENCE = M.FORWARD_FROM
E206_ROOT = M.E206_ROOT


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(value, indent=2, default=str)); tmp.replace(path)


def join(old_file, new_file, dest_file):
    """Old-window rows strictly before the fence + forward rows on/after it; row ids must not overlap."""
    a, b = pd.read_parquet(old_file), pd.read_parquet(new_file)
    assert list(a.columns) == list(b.columns), (old_file, a.columns, b.columns)
    a = a[pd.to_datetime(a.date) < FENCE]; b = b[pd.to_datetime(b.date) >= FENCE]
    assert not set(a.row) & set(b.row), dest_file
    out = pd.concat([a, b], ignore_index=True).sort_values('row', kind='stable').reset_index(drop=True)
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_file.with_suffix('.partial'); out.to_parquet(tmp, index=False); tmp.replace(dest_file)
    return dict(old=int(np.isfinite(a.prediction).sum()), forward=int(np.isfinite(b.prediction).sum()))


def join_fits(old_dir, new_dir, dest_dir):
    """Every configuration completed on both sides; COMPLETE.json is the forward one, with both counts recorded."""
    names = sorted(p.parent.name for p in new_dir.glob('*/COMPLETE.json'))
    missing = [n for n in names if not (old_dir/n/'COMPLETE.json').exists()]
    assert not missing, (old_dir, missing)
    for n in names:
        counts = join(old_dir/n/'predictions.parquet', new_dir/n/'predictions.parquet', dest_dir/n/'predictions.parquet')
        rec = json.loads((new_dir/n/'COMPLETE.json').read_text())
        rec.update(predictions=counts['old']+counts['forward'], predictions_e247_window=counts['old'], predictions_forward=counts['forward'],
                   joined_from=[str(old_dir/n), str(new_dir/n)])
        save(dest_dir/n/'COMPLETE.json', rec)
    return len(names)


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    # panel: E256's, test widened to the full window. Splits before 2025 are unchanged by construction.
    p = pd.read_parquet(FWD/'panel.parquet')
    test = M.N.split_masks(p.date.to_numpy())[3]
    for c, mask in zip(['train', 'validation', 'final_fit'], M.N.split_masks(p.date.to_numpy())[:3]):
        assert (p[c].to_numpy() == mask).all(), c
    p['test'] = test
    tmp = ROOT/'panel.partial'; p.to_parquet(tmp, index=False); tmp.replace(ROOT/'panel.parquet')
    for f in ['grid.json', 'PREPARED.json']:
        shutil.copy(FWD/f, ROOT/f)
    (ROOT/'cache').mkdir(exist_ok=True); shutil.copy(FWD/'cache'/'common_rows.npy', ROOT/'cache'/'common_rows.npy')
    report = {}
    report['baseline'] = join(OLD/'momentum_baseline.parquet', FWD/'momentum_baseline.parquet', ROOT/'momentum_baseline.parquet')
    report['e247_fits'] = join_fits(OLD/'fits', FWD/'fits', ROOT/'fits')
    report['e254_fits'] = join_fits(OLD/'panel_fe'/'fits', FWD/'panel_fe'/'fits', ROOT/'panel_fe'/'fits')
    report['e255_fits'] = join_fits(OLD/'random_features'/'fits', FWD/'random_features'/'fits', ROOT/'random_features'/'fits')
    # momentum3 comparison: E206's test predictions (old window) + E256's momentum3 forward predictions
    m3 = ROOT/'momentum3'; m3.mkdir(exist_ok=True)
    shutil.copy(FWD/'momentum3'/'grid.json', m3/'grid.json')
    report['m3_baseline'] = join(E206_ROOT/'momentum_baseline.parquet', FWD/'momentum3'/'momentum_baseline.parquet', m3/'momentum_baseline.parquet')
    report['m3_fits'] = join_fits(E206_ROOT/'fits', FWD/'momentum3'/'fits', m3/'fits')
    save(m3/'COMPLETE.json', dict(experiment='E261', joined_from=[str(E206_ROOT), str(FWD/'momentum3')], time=time.time()))
    save(ROOT/'BUILT.json', dict(report, time=time.strftime('%Y-%m-%dT%H:%M:%S'), test_dates=int(p.loc[p.test, 'date'].nunique()),
                                 test_rows=int(p.test.sum())))
    print('BUILT', report, flush=True)


def score():
    import e253_e247_norm_ensembles as EN
    import e254_e247_panel_fe as P
    import e255_score as S
    M.score()                                     # writes E261_daily_payout.csv, which E253 reads
    EN.main()
    P.score()
    S.score()
    M.score()                                     # final page with the E253/E254/E255 sections


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd in ('build', 'all'):
        build()
    if cmd in ('score', 'all'):
        score()
