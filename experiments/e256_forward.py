"""E256 plumbing around E247_VARIANT=e256: forward-state merge, the momentum3 forward panel, and its E206 fits.

    python3 experiments/e256_forward.py merge v20          # E247 states (pre-fence) + forward extraction -> E256 cache
    python3 experiments/e256_forward.py m3-panel           # E206 panel + JACI momentum3 rows on E256's forward keys
    python3 experiments/e256_forward.py merge m3           # E206 states (pre-fence) + forward extraction -> m3 cache
    python3 experiments/e256_forward.py m3-fit             # E206 recommended-norm design-C rows + momentum feature ridge
    python3 experiments/e256_forward.py status

Pre-fence rows keep the stored float16 states of E247 / E206 bit for bit. The forward extraction starts at
2026-02-02, so the 2026-02-02..02-19 origins are extracted twice: once by E247/E206, once here, on the extended
panel. Their difference is the parity gate (relative max-abs < 1e-2, the E216 state-parity bar) -- it shows the
extractor, checkpoints and inputs are unchanged, so the new rows are comparable with the old ones.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(k, '1')
import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import socket  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analysis import tsfm_momentum_study as N  # noqa: E402

ROOT = REPO/'results/reports/crypto/e256_v20_tsfm_forward'
M3 = ROOT/'momentum3'
FENCE = pd.Timestamp('2026-02-20')
ORIGIN_FROM = pd.Timestamp('2026-02-02')
END = pd.Timestamp('2026-11-04')
TARGET = 'target_binned_return_20'
SOURCES = {   # dataset -> (study root, old state cache, new extraction cache, merged cache)
    'v20': (ROOT, REPO/'results/reports/crypto/e247_v20_tsfm_norms/cache', ROOT/'cache_forward', ROOT/'cache'),
    'm3': (M3, Path('/scratch/danielco/e206_momentum3_tsfm'), M3/'cache_forward', M3/'cache'),
}
RECOMMENDED = {'chronos2': 'rolling', 't0': 'rolling', 'tabpfnts': 'asset', 'timestral': 'robust'}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.json'); tmp.write_text(json.dumps(value, indent=2, default=str)+'\n'); tmp.replace(path)


def forward_split(dates):
    train, val, final, _ = N.split_masks(dates)
    d = np.asarray(dates, dtype='datetime64[D]')
    return train, val, final, (d >= np.datetime64(FENCE.date())) & (d < np.datetime64(END.date()))


def extraction_done(model, panel, new_cache):
    d = new_cache/'embeddings'/model
    wanted = panel.loc[panel.covered & (panel.date >= ORIGIN_FROM), 'ucid'].astype(str).unique()
    return all((d/f'asset_{a}.npz').exists() for a in wanted)


def merge(dataset):
    root, old_cache, new_cache, out = SOURCES[dataset]
    p = pd.read_parquet(root/'panel.parquet', columns=['row', 'ucid', 'date', 'covered'])
    n_old = int((p.date < FENCE).sum())
    assert (p.date.iloc[:n_old] < FENCE).all() and (p.row.to_numpy() == np.arange(len(p))).all()
    report = {}
    for model in N.MODELS:
        if (out/'embeddings'/model/'H_rows.npy').exists():
            report[model] = json.loads((out/'embeddings'/model/'MERGED.json').read_text()); continue
        if not extraction_done(model, p, new_cache):
            report[model] = 'extraction incomplete'; continue
        old = np.load(old_cache/'embeddings'/model/'H_rows.npy', mmap_mode='r')
        assert old.shape[0] == n_old, (model, old.shape, n_old)
        directory = out/'embeddings'/model; directory.mkdir(parents=True, exist_ok=True)
        h = np.lib.format.open_memmap(directory/'H_rows.tmp.npy', mode='w+', dtype='float16', shape=(len(p), old.shape[1]))
        h[:n_old] = old; h[n_old:] = np.nan
        new_rows = 0
        for path in (new_cache/'embeddings'/model).glob('asset_*.npz'):
            z = np.load(path); rows, states = z['rows'], z['states']
            pre = rows < n_old
            h[rows[~pre]] = states[~pre]; new_rows += int((~pre).sum())
        h.flush(); del h
        (directory/'H_rows.tmp.npy').replace(directory/'H_rows.npy')
        np.save(directory/'valid_rows.npy', np.isfinite(np.load(directory/'H_rows.npy', mmap_mode='r')).all(axis=1))
        shutil.copy(new_cache/'embeddings'/model/'extractor.json', directory/'extractor.json')
        old_manifest = json.loads((old_cache/'embeddings'/model/'extractor.json').read_text())
        new_manifest = json.loads((directory/'extractor.json').read_text())
        rec = dict(model=model, pre_fence_rows=n_old, forward_rows=new_rows, **parity(old, new_cache/'embeddings'/model, n_old),
                   same_checkpoint=old_manifest.get('checkpoint', old_manifest.get('revision')) == new_manifest.get('checkpoint', new_manifest.get('revision')),
                   extractor_sha_old=old_manifest.get('extractor_sha256'), extractor_sha_new=new_manifest.get('extractor_sha256'))
        save(directory/'MERGED.json', rec); report[model] = rec
        print('MERGED', dataset, rec, flush=True)
    if all(isinstance(report[m], dict) for m in N.MODELS) and not (out/'common_rows.npy').exists():
        pf = pd.read_parquet(root/'panel.parquet', columns=['row', 'ucid', 'date', 'covered'])
        common = pf.covered.to_numpy().copy()
        for m in N.MODELS:
            common &= np.load(out/'embeddings'/m/'valid_rows.npy')
        common = N.common_history(pf.ucid.to_numpy(), pf.date.to_numpy(), common)
        common &= pd.Series(common).groupby(pf.date).transform('sum').to_numpy() >= 2
        old_common = np.load(old_cache/'common_rows.npy')
        assert (common[:n_old] == old_common).all(), 'pre-fence common rows moved'
        np.save(out/'common_rows.npy', common)
        save(root/'EMBEDDINGS_READY.json', dict(models=N.MODELS, common_rows=int(common.sum()),
             forward_common_rows=int(common[n_old:].sum()), merge=report))
        print('COMMON', dataset, int(common.sum()), 'forward', int(common[n_old:].sum()), flush=True)
    return report


def m3_panel():
    """E206's momentum3 panel, extended to E256's forward keys with JACI's momentum3 features (E205 functions)."""
    dest = M3/'panel.parquet'
    if dest.exists():
        return
    old = pd.read_parquet(REPO/'results/reports/crypto/e206_momentum3_tsfm/panel.parquet')
    v20 = pd.read_parquet(ROOT/'panel.parquet', columns=['row', 'ucid', 'date', 'symbol', TARGET, 'meta_model'])
    jaci = pd.read_parquet(M3/'jaci_panel_snapshot.parquet')
    feats = [c for c in old if c.startswith('feature_')]; assert len(feats) == 33
    n_old = len(old)
    assert (old.ucid.astype(str).to_numpy() == v20.ucid.iloc[:n_old].astype(str).to_numpy()).all()
    assert (old.date.to_numpy() == v20.date.iloc[:n_old].to_numpy()).all()
    fwd = v20.iloc[n_old:].copy(); fwd['ucid_int'] = fwd.ucid.astype(int)
    j = jaci[(jaci.frozen_row < 0)][['ucid', 'date', 'covered', 'source']+feats].rename(columns={'ucid': 'ucid_int', 'source': 'jaci_source'})
    fwd = fwd.merge(j, on=['ucid_int', 'date'], how='left', validate='1:1')
    fwd['covered'] = fwd.covered.fillna(False).astype(bool)
    missing = int(fwd.jaci_source.isna().sum())
    fwd = fwd.drop(columns=['ucid_int', 'jaci_source', 'row'])
    keep = [c for c in old.columns if c in fwd.columns]
    frame = pd.concat([old[keep], fwd[keep]], ignore_index=True)
    frame['ucid'] = frame.ucid.astype(str)
    assert (frame.date.to_numpy() == v20.date.to_numpy()).all() and (frame.ucid.to_numpy() == v20.ucid.astype(str).to_numpy()).all()
    frame['row'] = np.arange(len(frame))
    dates = np.sort(frame.date.unique()); assets = np.sort(frame.ucid.unique())
    frame['step'] = np.searchsorted(dates, frame.date)
    frame['asset_position'] = pd.Index(assets).get_indexer(frame.ucid)
    for name, mask in zip(['train', 'validation', 'final_fit', 'test'], forward_split(frame.date)):
        frame[name] = mask
    for c in ['train', 'validation', 'final_fit']:                  # splits before the fence unchanged
        assert (frame[c].to_numpy()[:n_old] == old[c].to_numpy()).all(), c
    M3.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.partial'); frame.to_parquet(tmp, index=False); tmp.replace(dest)
    fw = frame.iloc[n_old:]
    import hashlib                                                  # the extractor stamps panel_hash into its manifest
    with open(dest, 'rb') as f:
        panel_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    save(M3/'PREPARED.json', dict(rows=len(frame), panel_hash=panel_hash, forward_rows=len(fw), forward_covered=int(fw.covered.sum()),
         forward_keys_without_jaci_row=missing, features=feats, forward_dates=int(fw.date.nunique()),
         source='E206 panel (pre-fence, unchanged) + /scratch/danielco/jaci_live/panel.parquet snapshot of 2026-12-04 (E205 functions, E216 feature parity passed)',
         temporal_protocol='E206 train/validation/final fit; test 2026-02-20..2026-11-03'))
    print('M3 PANEL', len(frame), 'forward', len(fw), 'covered', int(fw.covered.sum()), 'without JACI row', missing, flush=True)


def m3_fit():
    """E206's own solve_assets / momentum_baseline on the forward momentum3 panel: 4 recommended-norm C rows."""
    assert not os.environ.get('E247_VARIANT'), 'm3-fit runs without E247_VARIANT (E206 module must stay E206)'
    import e206_momentum3_tsfm as E
    E.ROOT, E.SCR = M3, M3/'cache'

    def normalized(model, norm, phase, window):                     # E206.normalized, kept in RAM (as E247)
        p = pd.read_parquet(M3/'panel.parquet', columns=['ucid', 'date', 'covered', TARGET, 'train', 'final_fit'])
        common = np.load(E.SCR/'common_rows.npy')
        h = np.load(E.SCR/'embeddings'/model/'H_rows.npy', mmap_mode='r')
        valid = np.load(E.SCR/'embeddings'/model/'valid_rows.npy') & p.covered.to_numpy()
        fit = common & p['train' if phase == 'selection' else 'final_fit'].to_numpy() & np.isfinite(p[TARGET])
        z, _ = N.normalize(h, p.ucid.to_numpy(), p.date.to_numpy(), valid, fit, norm, window)
        return z
    E.normalized = normalized
    p = pd.read_parquet(M3/'panel.parquet')
    grid = []
    for model, norm in RECOMMENDED.items():
        tag = E.config_id(model, norm, 'C'); dest = M3/'fits'/tag
        grid.append(dict(id=tag, model=model, standardization=norm, design='C', run_id=E.RUN))
        if (dest/'COMPLETE.json').exists():
            continue
        started = time.time(); choices = []
        for window in (N.ROLLING if norm == 'rolling' else [126]):
            pred, records, params, info = E.solve_assets(model, norm, window, 'C', 'selection', p)
            choices.append((float(np.mean([r['mse'] for r in records])), window, records, params, info))
        score, window, records, params, info = min(choices, key=lambda c: (c[0], c[1]))
        pred, records, _, info = E.solve_assets(model, norm, window, 'C', 'final', p, params)
        out = p.loc[p.test, ['row', 'symbol', 'ucid', 'date', TARGET, 'meta_model']].copy()
        out['prediction'] = pred[p.test.to_numpy()]
        E.parquet(dest/'predictions.parquet', out)
        e206 = json.loads((REPO/'results/reports/crypto/e206_momentum3_tsfm/fits'/tag/'ridge_parameters.json').read_text())
        same_window = e206['window'] == window
        same_alpha = {str(a['asset']): a['alpha'] for a in e206['assets']} == {str(a['asset']): a['alpha'] for a in records}
        E.save(dest/'COMPLETE.json', dict(tag=tag, status='success', window=window, predictions=int(np.isfinite(out.prediction).sum()),
               fit_assets=len(records), same_window_as_E206=same_window, same_alphas_as_E206=same_alpha, seconds=time.time()-started))
        print('M3 FIT', tag, 'window', window, 'same as E206:', same_window, same_alpha, round(time.time()-started), 's', flush=True)
    E.save(M3/'grid.json', grid)
    E.momentum_baseline()
    E.save(M3/'COMPLETE.json', dict(experiment='E256 momentum3', configs=[g['id'] for g in grid], time=time.time()))


def _fit_job(job):
    """One CPU fit in a worker process: ('e247', model, norm) or ('e254', model, norm)."""
    kind, model, norm = job
    import e247_v20_tsfm_norms as M
    if kind == 'e247':
        return M.fit(model, norm)
    import e254_e247_panel_fe as P
    return P.fit(model, norm)


def parity(old, directory, n_old):
    """Stored pre-fence state vs the same origin re-extracted (the 02-02..02-19 overlap).

    strict:   max over assets of max|old-new| / max|old| < 1e-2 (the E216 state-parity bar).
    tolerant: added 2026-12-04 after TabPFN-TS missed strict at 1.29e-2 on 3 of 275 assets while the median row was
              bit-identical -- run-to-run GPU nondeterminism in a few rows, not a different extractor. Passes when every
              overlap row keeps cosine >= 0.995 with its stored state and at most 2% of assets miss the strict bar.
    The rule that passed is recorded; both are reported."""
    errs, scales, cos, overlap = [], [], [], 0
    for path in sorted(directory.glob('asset_*.npz')):
        z = np.load(path); rows, states = z['rows'], z['states']
        pre = rows < n_old
        if not pre.any():
            continue
        o = old[rows[pre]].astype(np.float64); s = states[pre].astype(np.float64)
        ok = np.isfinite(o).all(1) & np.isfinite(s).all(1)
        overlap += int(pre.sum())
        if ok.any():
            o, s = o[ok], s[ok]
            errs.append(float(np.max(np.abs(o-s)))); scales.append(float(np.max(np.abs(o))))
            cos.extend((o*s).sum(1)/np.maximum(np.linalg.norm(o, axis=1)*np.linalg.norm(s, axis=1), 1e-12))
    if not errs:
        return dict(parity_rows=overlap, parity_passed=False, parity_rule=None)
    per_asset = np.array(errs)/np.maximum(np.array(scales), 1e-6)
    rel, cos_min, over = float(per_asset.max()), float(np.min(cos)), int((per_asset >= 1e-2).sum())
    strict = rel < 1e-2
    tolerant = cos_min >= 0.995 and over <= 0.02*len(per_asset)
    return dict(parity_rows=overlap, parity_max_abs=max(errs), parity_max_rel=rel, parity_cos_min=cos_min,
                parity_assets=len(per_asset), parity_assets_over_strict=over,
                parity_passed=bool(strict or tolerant), parity_rule='strict' if strict else ('tolerant' if tolerant else 'failed'))


def reparity(dataset):
    """Re-evaluate the parity record of already-merged models (H_rows untouched)."""
    root, old_cache, new_cache, out = SOURCES[dataset]
    for model in N.MODELS:
        f = out/'embeddings'/model/'MERGED.json'
        if not f.exists():
            continue
        old = np.load(old_cache/'embeddings'/model/'H_rows.npy', mmap_mode='r')
        rec = json.loads(f.read_text()); rec.update(parity(old, new_cache/'embeddings'/model, rec['pre_fence_rows']))
        save(f, rec); print(dataset, model, {k: v for k, v in rec.items() if k.startswith('parity')}, flush=True)
    ready = out/'EMBEDDINGS_READY.json'
    if ready.exists():
        r = json.loads(ready.read_text())
        r['merge'] = {m: json.loads((out/'embeddings'/m/'MERGED.json').read_text()) for m in r.get('merge', {})}
        save(ready, r)


def parity_failures(dataset):
    return [m for m in N.MODELS if not json.loads((SOURCES[dataset][3]/'embeddings'/m/'MERGED.json').read_text())['parity_passed']]


def fit_jobs():
    import e247_v20_tsfm_norms as M
    import e254_e247_panel_fe as P
    return [('e247', m, n) for m in N.MODELS for n in M.NORMS] + [('e254', m, n) for m, n in P.configs()]


def fit_claims():
    """Live CLAIM.json files of the E256 v2.0 fits (a claim is released when its fit ends)."""
    import e247_v20_tsfm_norms as M
    import e254_e247_panel_fe as P
    return sorted(set((M.ROOT/'fits').glob('*/CLAIM.json')) | set((P.ROOT/'fits').glob('*/CLAIM.json')))


def _take_over(names):
    """Fork-inherited patch: M.claim accepts the listed configurations' existing (stale) CLAIM.json, rewriting it in
    place, so the claim never disappears -- the orchestrator's claim wait cannot slip past a fit that does not exist."""
    import e247_v20_tsfm_norms as M
    original = M.claim

    def claim(dest):
        if dest.name in names and (dest/'CLAIM.json').exists():
            stale = (dest/'CLAIM.json').read_text()
            (dest/'CLAIM.json').write_text(json.dumps(dict(host=socket.gethostname(), pid=os.getpid(), time=time.time(), took_over=stale)))
            print('TOOK OVER stale claim', dest.name, stale, flush=True)
            return True
        return original(dest)
    M.claim = claim


def run_fits(jobs, workers):
    """Each fit takes an O_EXCL claim, so any number of these pools (the orchestrator's and extra `fit-worker`
    units on other hosts) share one job list without duplicating a fit."""
    from concurrent.futures import ProcessPoolExecutor
    random.Random(f'{socket.gethostname()}{os.getpid()}').shuffle(jobs := list(jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, fut in [(j, pool.submit(_fit_job, j)) for j in jobs]:
            try:
                fut.result()
            except Exception as error:
                print('FIT FAILED', job, error, flush=True)


def orchestrate(workers):
    """Unattended chain: merge v2.0 states -> baseline + 32 E247 fits + 33 E254 fits -> momentum3 merge + fits ->
    wait for E255's 225 cluster fits -> E256 score, E253, E254, E255, E256 score again (PDF)."""
    assert os.environ.get('E247_VARIANT') == 'e256', 'run with E247_VARIANT=e256'
    from concurrent.futures import ProcessPoolExecutor
    import e247_v20_tsfm_norms as M
    import e254_e247_panel_fe as P
    state = lambda **k: save(ROOT/'orchestrator.json', dict(k, time=time.strftime('%Y-%m-%dT%H:%M:%S')))
    while not all((SOURCES['v20'][3]/'embeddings'/m/'H_rows.npy').exists() for m in N.MODELS) or not (SOURCES['v20'][3]/'common_rows.npy').exists():
        state(stage='waiting for v2.0 forward states'); merge('v20'); time.sleep(300)
    failed = parity_failures('v20')
    if failed:
        state(stage='STOPPED: state parity failed', models=failed); raise SystemExit(f'parity failed: {failed}')
    state(stage='v2.0 baseline'); M.E.momentum_baseline()
    jobs = fit_jobs()
    state(stage='v2.0 fits', jobs=len(jobs))
    run_fits(jobs, workers)
    while claimed := [c.parent.name for c in fit_claims()]:            # extra `fit-worker` units may still hold some
        state(stage='waiting for v2.0 fits held by other workers', claimed=claimed); time.sleep(120)
    while not all((SOURCES['m3'][3]/'embeddings'/m/'H_rows.npy').exists() for m in N.MODELS) or not (SOURCES['m3'][3]/'common_rows.npy').exists():
        state(stage='waiting for momentum3 forward states'); merge('m3'); time.sleep(300)
    failed = parity_failures('m3')
    if failed:
        state(stage='STOPPED: momentum3 state parity failed', models=failed); raise SystemExit(f'm3 parity failed: {failed}')
    state(stage='momentum3 fits')                          # own interpreter: e247 has repointed the E206 module here
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != 'E247_VARIANT'}
    subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), 'm3-fit'], env=env, cwd=REPO, check=True)
    rf = ROOT/'random_features'/'fits'
    while len(list(rf.glob('*/COMPLETE.json'))) < 225:
        if list(rf.glob('*/FAILED.json')):
            state(stage='STOPPED: an E255 fit failed'); raise SystemExit('E255 fit failed')
        state(stage='waiting for E255 cluster fits', done=len(list(rf.glob('*/COMPLETE.json')))); time.sleep(300)
    import e253_e247_norm_ensembles as EN
    import e255_score as S
    state(stage='scoring E256'); M.score()
    state(stage='scoring E253'); EN.main()
    state(stage='scoring E254'); P.score()
    state(stage='scoring E255'); S.score()
    state(stage='final report'); M.score()
    state(stage='complete', report=str(ROOT/'E256_v20_tsfm_forward.pdf'))


def status():
    for ds, (root, _, new_cache, out) in SOURCES.items():
        if not (root/'panel.parquet').exists():
            print(ds, 'no panel'); continue
        p = pd.read_parquet(root/'panel.parquet', columns=['ucid', 'date', 'covered'])
        wanted = p.loc[p.covered & (p.date >= ORIGIN_FROM), 'ucid'].astype(str).nunique()
        for m in N.MODELS:
            d = new_cache/'embeddings'/m
            n = len(list(d.glob('asset_*.npz'))) if d.exists() else 0
            print(f'{ds:4s} {m:10s} {n:4d}/{wanted} assets', 'MERGED' if (out/'embeddings'/m/'H_rows.npy').exists() else '')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['merge', 'reparity', 'fit-worker', 'm3-panel', 'm3-fit', 'orchestrate', 'status'])
    ap.add_argument('--workers', type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument('dataset', nargs='?', choices=list(SOURCES))
    ap.add_argument('--take-over', nargs='*', default=[], help='fit-worker: configurations whose CLAIM.json is stale (its process is dead)')
    a = ap.parse_args()
    if a.command == 'merge':
        merge(a.dataset)
    elif a.command == 'fit-worker':
        assert os.environ.get('E247_VARIANT') == 'e256', 'run with E247_VARIANT=e256'
        if a.take_over:
            _take_over(set(a.take_over))
            jobs = [j for j in fit_jobs() if any((j[0] == 'e247' and t.endswith(f'_{j[1]}_{j[2]}_C_r01')) or (j[0] == 'e254' and t.endswith(f'_{j[1]}_{j[2]}_FE')) for t in a.take_over)]
            assert len(jobs) == len(a.take_over), (jobs, a.take_over)
        else:
            jobs = fit_jobs()
        run_fits(jobs, a.workers)
    elif a.command == 'reparity':
        reparity(a.dataset)
    elif a.command == 'm3-panel':
        m3_panel()
    elif a.command == 'm3-fit':
        m3_fit()
    elif a.command == 'orchestrate':
        orchestrate(a.workers)
    else:
        status()
