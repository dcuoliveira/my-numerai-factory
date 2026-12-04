"""Keep the research copy of Numerai Crypto v2.0 current: train.parquet and historical_meta_models.parquet.

    python3 -m src.data_mani.refresh_crypto_data            # what cron runs (src/data_mani/cron_refresh_crypto_data.sh)
    python3 -m src.data_mani.refresh_crypto_data --check    # download + validate, install nothing

Why it exists. The live round (src/live/run_round.py) already refreshes data/crypto/v2.0/train.parquet, but it
writes the meta model only to data/crypto/live/, so data/crypto/v2.0/historical_meta_models.parquet -- the file
every research loader and scorer reads for MMC -- sat at 2026-08-06 while labels reached 2026-11-03. This job
fetches both files itself (no credentials: the datasets are public), so it does not depend on the round having run.

Validation before anything replaces the copy on disk:
  * same columns, no duplicate (symbol, date) keys;
  * the new file covers every date the old one had (a shorter download is refused, never installed);
  * history is not rewritten: on keys present in both, every feature / prediction must be equal, and a target may
    only go from NaN to a value (labels resolving). Any other change is a revision: the file is NOT installed,
    the job exits 2, and the revision count is written to the status file -- a silent revision would move every
    frozen-protocol study that reads data/crypto/v2.0.
Install is an atomic os.replace of a fully written staging file. The status of every run is appended to
logs/data_refresh/refresh.jsonl and the latest one is written to data/crypto/v2.0/REFRESH.json.

Derived research datasets (data/crypto/v2.0-*) are snapshots built by their own builders and are deliberately
NOT rebuilt here; a study that wants newer dates rebuilds or extends its own panel from this file.
"""
import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DEST = REPO/'data/crypto/v2.0'
LOGS = REPO/'logs/data_refresh'
FILES = ('train.parquet', 'historical_meta_models.parquet')
ATTEMPTS = int(os.environ.get('REFRESH_ATTEMPTS', '4'))
# Numerai serves historical_meta_models.parquet only while a round is open (outside it the API answers "the
# requested file does not exist"), and the round itself saves it to data/crypto/live/. That copy is the fallback,
# and whichever candidate reaches the later date wins -- both go through the same validation.
FALLBACK = {'historical_meta_models.parquet': REPO/'data/crypto/live/historical_meta_models.parquet'}


def download(name, staging):
    from numerapi import CryptoAPI
    api = CryptoAPI()
    error = None
    for attempt in range(ATTEMPTS):
        try:
            if staging.exists():
                staging.unlink()
            api.download_dataset(f'crypto/v2.0/{name}', str(staging))
            return
        except Exception as e:                                     # S3 / DNS blips: retry with backoff
            error = e
            time.sleep(30*2**attempt)
    raise RuntimeError(f'download of {name} failed after {ATTEMPTS} attempts: {error}')


def frame(path):
    f = pd.read_parquet(path)
    if not {'symbol', 'date'} <= set(f.columns):
        f = f.reset_index()
    return f.drop(columns=[c for c in ('index',) if c in f.columns])


def compare(name, old, new):
    """Returns a dict of checks; 'ok' False means the new file must not be installed."""
    out = dict(file=name, old_rows=len(old), new_rows=len(new),
               old_last=str(old.date.max().date()), new_last=str(new.date.max().date()))
    problems = []
    if set(old.columns) != set(new.columns):
        problems.append(f'columns changed: -{sorted(set(old.columns)-set(new.columns))} +{sorted(set(new.columns)-set(old.columns))}')
    if new.duplicated(['symbol', 'date']).any():
        problems.append('duplicate (symbol, date) keys')
    missing_dates = set(old.date.unique())-set(new.date.unique())
    if missing_dates:
        problems.append(f'{len(missing_dates)} dates of the old file are absent from the new one')
    if problems:
        return dict(out, ok=False, problems=problems)
    m = old.merge(new, on=['symbol', 'date'], how='left', suffixes=('', '__new'), indicator=True)
    out['old_keys_missing'] = int((m._merge == 'left_only').sum())
    if out['old_keys_missing']:
        problems.append(f"{out['old_keys_missing']} old (symbol, date) keys are absent from the new file")
    m = m[m._merge == 'both']
    revisions, resolved = {}, 0
    for c in old.columns:
        if c in ('symbol', 'date'):
            continue
        a, b = m[c].to_numpy(), m[c+'__new'].to_numpy()
        if a.dtype.kind in 'fc':
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            if c.startswith('target'):
                newly = np.isnan(a) & ~np.isnan(b)
                resolved += int(newly.sum()); same |= newly
        else:
            same = a == b
        if (~same).sum():
            revisions[c] = int((~same).sum())
    out.update(revised_cells=revisions, newly_resolved_targets=resolved,
               new_dates=int(new.date.nunique()-old.date.nunique()))
    if revisions:
        problems.append(f'history revised in {len(revisions)} columns ({sum(revisions.values())} cells)')
    if 'target_binned_return_20' in new:
        out['last_labelled'] = str(new.loc[new.target_binned_return_20.notna(), 'date'].max().date())
    return dict(out, ok=not problems, problems=problems)


def main(check_only=False):
    LOGS.mkdir(parents=True, exist_ok=True); DEST.mkdir(parents=True, exist_ok=True)
    status = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), host=socket.gethostname(), check_only=check_only, files=[])
    failed = False
    for name in FILES:
        target, staging = DEST/name, DEST/(name+'.refresh.partial')
        try:
            source = 'numerai'
            try:
                download(name, staging)
            except RuntimeError as error:
                if name not in FALLBACK or not FALLBACK[name].exists():
                    raise
                print(f'{name}: {error}; using the round copy {FALLBACK[name]}', flush=True)
                staging.write_bytes(FALLBACK[name].read_bytes()); source = str(FALLBACK[name].relative_to(REPO))
            new = frame(staging)
            if name in FALLBACK and source == 'numerai' and FALLBACK[name].exists():
                live = frame(FALLBACK[name])
                if live.date.max() > new.date.max():
                    staging.write_bytes(FALLBACK[name].read_bytes()); new = live; source = str(FALLBACK[name].relative_to(REPO))
            if target.exists():
                result = compare(name, frame(target), new)
            else:
                result = dict(file=name, ok=True, new_rows=len(new), new_last=str(new.date.max().date()), problems=[])
            result['source'] = source
            if result['ok'] and not check_only:
                os.replace(staging, target); result['installed'] = True
            else:
                result['installed'] = False
                failed |= not result['ok']
        except Exception as error:
            result = dict(file=name, ok=False, installed=False, problems=[f'{type(error).__name__}: {error}'])
            failed = True
        finally:
            staging.unlink(missing_ok=True)
        status['files'].append(result)
        print(json.dumps(result, default=str), flush=True)
    status['ok'] = not failed
    with open(LOGS/'refresh.jsonl', 'a') as f:
        f.write(json.dumps(status, default=str)+'\n')
    if not check_only:
        tmp = DEST/'REFRESH.json.tmp'; tmp.write_text(json.dumps(status, indent=2, default=str)); tmp.replace(DEST/'REFRESH.json')
    return 2 if failed else 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', action='store_true', help='download and validate only; install nothing')
    sys.exit(main(ap.parse_args().check))
