"""E247: frozen TSFM states on the ORIGINAL v2.0 22 features, every H standardization, design-C per-asset ridge.

The panel is split into assets and each asset is passed on its own through Timestral, t0, Chronos-2 and
TabPFN-TS (context = that asset's resolved target20 history, lagged by the 35-day wall, plus its 22 native
v2.0 features as covariates). The pre-head state at each origin is H. Every available H standardization
(src.analysis.tsfm_momentum_study NORMS + ROW_NORMS = 8) is applied, standardized H is concatenated across the
fixed training-asset vocabulary (design C), and a separate ridge is fitted for every predicted asset. Per-asset
forecasts are re-assembled into one cross-section per date (the portfolio) and scored with CORR / proxy MMC.

E206 machinery, unchanged numerically: extractor src.data_mani.e206_tsfm_embeddings (one asset per call,
context 256, >=32 resolved labels, 35-day wall), E206.collect / normalized / solve_assets, the 33-alpha grid
chosen per asset on 2024 validation MSE, rolling window 63/126/252 chosen on validation, fresh final fit,
test 2025-01-01..2026-02-19. Matched baseline: E206.momentum_baseline() on the 22 v2.0 features (per-asset
ridge, same common training rows) -- named 'v2.0 feature ridge' here.

    python3 experiments/e247_v20_tsfm_norms.py prepare
    python3 experiments/e247_v20_tsfm_norms.py extract --models chronos2,t0,timestral,tabpfnts   # GPU worker
    python3 experiments/e247_v20_tsfm_norms.py all --workers 2                                    # CPU orchestrator
"""
import os
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/'experiments')]
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(k, '1')
import argparse
import json
import signal
import socket
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

import e206_momentum3_tsfm as E
from src.analysis import tsfm_momentum_study as N

ROOT = REPO/'results/reports/crypto/e247_v20_tsfm_norms'
SCR = ROOT/'cache'                                               # /scratch/danielco is at quota (2026-12-02)
SOURCE = REPO/'data/crypto/v2.0-e156-frozen'                     # frozen v2.0 (data/crypto/v2.0 is live-refreshed)
META = REPO/'data/crypto/v2.0-e205-ts-momentum3/historical_meta_models.parquet'   # same 474,496-row spine as E206
CUTOFF = pd.Timestamp('2026-02-20')                              # E206/E212 fence: nothing on or after
TARGET = E.TARGET
NORMS = list(N.NORMS)+list(N.ROW_NORMS)
DESIGN = 'C'
RECOMMENDED = {'chronos2': 'rolling', 't0': 'rolling', 'tabpfnts': 'asset', 'timestral': 'robust'}
E206_ROOT = E.ROOT                                               # read-only, comparison rows only

# E256: the same study on refreshed v2.0, scored on the FORWARD window only. With E247_VARIANT=e256 every path
# below moves to E256's own directory, the panel runs through the newest labelled date, and the test split becomes
# 2026-02-20..2026-11-03 -- dates no E206-family study has scored. Train / validation / final-fit splits, the 35-day
# wall and every selection rule are E247's, so fits equal E247's and only the predicted dates are new. E253/E254/E255
# import this module and follow ROOT, so they rerun on the same panel unchanged. Unset = E247 exactly as published.
VARIANT = os.environ.get('E247_VARIANT', '')
STUDY = 'E247'
TEST_LABEL = '2025-01-01..2026-02-19'
if VARIANT == 'e256':
    STUDY = 'E256'
    ROOT = REPO/'results/reports/crypto/e256_v20_tsfm_forward'
    SCR = ROOT/'cache'
    SOURCE = REPO/'data/crypto/v2.0-asof-e256'                   # snapshot of refreshed v2.0 taken at registration
    META = SOURCE/'historical_meta_models.parquet'
    CUTOFF = pd.Timestamp('2026-11-04')                          # day after the last labelled date in the snapshot
    FORWARD_FROM = pd.Timestamp('2026-02-20')
    TEST_LABEL = '2026-02-20..2026-11-03 (forward window)'
    E247_ROOT = REPO/'results/reports/crypto/e247_v20_tsfm_norms'
    _split_masks = N.split_masks

    def _forward_split(dates):
        train, val, final, _ = _split_masks(dates)
        d = np.asarray(dates, dtype='datetime64[D]')
        return train, val, final, (d >= np.datetime64(FORWARD_FROM.date())) & (d < np.datetime64(CUTOFF.date()))
    N.split_masks = _forward_split
elif VARIANT == 'full':
    # E261: the full out-of-sample window 2025-01-01..2026-11-03 on E256's panel. Nothing is fitted under this flag:
    # experiments/e261_full_sample.py joins each configuration's E247 test predictions with its E256 forward
    # predictions (identical fits) into ROOT, and score() here scores them.
    STUDY = 'E261'
    ROOT = REPO/'results/reports/crypto/e261_v20_tsfm_full'
    SCR = ROOT/'cache'
    SOURCE = REPO/'data/crypto/v2.0-asof-e256'
    META = SOURCE/'historical_meta_models.parquet'
    CUTOFF = pd.Timestamp('2026-11-04')
    FULL_FROM = pd.Timestamp('2025-01-01')
    FORWARD_FROM = pd.Timestamp('2026-02-20')
    TEST_LABEL = '2025-01-01..2026-11-03 (full out-of-sample window: E247 test + E256 forward)'
    E247_ROOT = REPO/'results/reports/crypto/e247_v20_tsfm_norms'
    E256_ROOT = REPO/'results/reports/crypto/e256_v20_tsfm_forward'
    _split_masks = N.split_masks

    def _full_split(dates):
        train, val, final, _ = _split_masks(dates)
        d = np.asarray(dates, dtype='datetime64[D]')
        return train, val, final, (d >= np.datetime64(FULL_FROM.date())) & (d < np.datetime64(CUTOFF.date()))
    N.split_masks = _full_split
elif VARIANT:
    raise SystemExit(f'unknown E247_VARIANT {VARIANT!r}')



def normalized_in_memory(model, norm, phase, window):
    """E206.normalized, identical arithmetic, but H stays in RAM (only the scaler refs are written)."""
    p = pd.read_parquet(ROOT/'panel.parquet', columns=['ucid', 'date', 'covered', TARGET, 'train', 'final_fit'])
    common = np.load(SCR/'common_rows.npy')
    h = np.load(SCR/'embeddings'/model/'H_rows.npy', mmap_mode='r')
    valid = np.load(SCR/'embeddings'/model/'valid_rows.npy') & p.covered.to_numpy()
    fit = common & p['train' if phase == 'selection' else 'final_fit'].to_numpy() & np.isfinite(p[TARGET])
    z, refs = N.normalize(h, p.ucid.to_numpy(), p.date.to_numpy(), valid, fit, norm, window)
    directory = SCR/'scalers'/model/norm/f'{phase}_{window}'; directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory/'scaler.npz', **refs)
    return z


def collect():
    """E206.collect without the dense [asset, date, q] tensor (unused by design C; ~3 GB per model)."""
    p = pd.read_parquet(ROOT/'panel.parquet')
    for model in N.MODELS:
        directory = SCR/'embeddings'/model
        assert E.extraction_complete(model, p), model
        q = json.loads((directory/'extractor.json').read_text())['width']
        if not (directory/'H_rows.npy').exists():
            flat = np.lib.format.open_memmap(directory/'H_rows.tmp.npy', mode='w+', dtype='float16', shape=(len(p), q)); flat[:] = np.nan
            for path in directory.glob('asset_*.npz'):
                z = np.load(path); flat[z['rows']] = z['states']
            flat.flush(); del flat; (directory/'H_rows.tmp.npy').replace(directory/'H_rows.npy')
            np.save(directory/'valid_rows.npy', np.isfinite(np.load(directory/'H_rows.npy', mmap_mode='r')).all(axis=1))
    common = p.covered.to_numpy().copy()
    for model in N.MODELS:
        common &= np.load(SCR/'embeddings'/model/'valid_rows.npy')
    common = N.common_history(p.ucid.to_numpy(), p.date.to_numpy(), common)
    common &= pd.Series(common).groupby(p.date).transform('sum').to_numpy() >= 2
    np.save(SCR/'common_rows.npy', common)
    diagnostics = p[['row', 'ucid', 'date', 'covered']].copy()
    for model in N.MODELS:
        diagnostics[model+'_embedding_valid'] = np.load(SCR/'embeddings'/model/'valid_rows.npy')
    diagnostics['common_training_eligible'] = common
    E.parquet(ROOT/'embedding_coverage.parquet', diagnostics)
    E.save(ROOT/'EMBEDDINGS_READY.json', dict(models=N.MODELS, common_rows=int(common.sum())))


# Point the E206 module at this study. Its functions read these globals at call time.
E.ROOT, E.SCR = ROOT, SCR
E.normalized = normalized_in_memory
E.config_id = lambda model, norm, design: f'e247_crypto-v2_0_{model}_{norm}_{design}_r01'
EMBED_ENV = dict(TSFM_EMBED_ROOT=str(ROOT), TSFM_EMBED_SCR=str(SCR), TSFM_EMBED_TARGET=TARGET, TSFM_EMBED_WALL='35')


def tag(model, norm):
    return E.config_id(model, norm, DESIGN)


def prepare():
    if (ROOT/'PREPARED.json').exists():
        assert E.sha(ROOT/'panel.parquet') == json.loads((ROOT/'PREPARED.json').read_text())['panel_hash']
        return
    ROOT.mkdir(parents=True, exist_ok=True); SCR.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(SOURCE/'train.parquet').reset_index()
    frame = frame[frame.date < CUTOFF].sort_values(['date', 'ucid']).reset_index(drop=True)
    features = [c for c in frame if c.startswith('feature_')]
    assert len(features) == 22, features
    assert not frame.duplicated(['ucid', 'date']).any() and not frame.duplicated(['symbol', 'date']).any()
    frame = frame.drop(columns=['target_binned_return_60'])
    # Coverage = every one of the 22 native features present on that date. Missing values stay NaN in the
    # panel; an uncovered row is never an origin, a training row or a prediction (past NaN inside a context
    # window is passed to the model as missing, natively masked).
    frame['covered'] = np.isfinite(frame[features]).all(axis=1)
    meta = pd.read_parquet(META).reset_index().rename(columns={'prediction': 'meta_model'})
    frame = frame.merge(meta[['symbol', 'date', 'meta_model']], on=['symbol', 'date'], how='left', validate='1:1')
    if VARIANT == 'e256':
        # Rows before the fence must be E247's rows, in E247's order, with E247's values: then row ids, states,
        # common rows and fits on them are E247's, and only rows on/after FORWARD_FROM are new.
        old = pd.read_parquet(E247_ROOT/'panel.parquet', columns=['ucid', 'date', 'symbol', TARGET, 'meta_model']+features)
        head = frame.iloc[:len(old)]
        assert (frame.date.iloc[len(old):] >= FORWARD_FROM).all() and (head.date < FORWARD_FROM).all()
        for c in ['ucid', 'date', 'symbol']:
            assert (head[c].to_numpy() == old[c].to_numpy()).all(), c
        for c in [TARGET, 'meta_model']+features:
            np.testing.assert_array_equal(head[c].to_numpy(float), old[c].to_numpy(float), err_msg=c)
    else:
        spine = pd.read_parquet(E206_ROOT/'panel.parquet', columns=['ucid', 'date', 'symbol', TARGET])
        check = frame[['ucid', 'date', 'symbol', TARGET]].merge(spine, on=['ucid', 'date'], how='outer', indicator=True, suffixes=('', '_e206'))
        assert check._merge.eq('both').all(), 'panel keys differ from the E206 spine'
        assert check.symbol.eq(check.symbol_e206).all()
        # Same sort -> same row ids as E206, so E206 forecasts can be scored on this panel by 'row'.
        assert (spine.ucid.to_numpy() == frame.ucid.to_numpy()).all() and (spine.date.to_numpy() == frame.date.to_numpy()).all()
        np.testing.assert_array_equal(check[TARGET].to_numpy(), check[TARGET+'_e206'].to_numpy())
    frame['row'] = np.arange(len(frame))
    dates = np.sort(frame.date.unique()); assets = np.sort(frame.ucid.unique())
    frame['step'] = np.searchsorted(dates, frame.date)
    frame['asset_position'] = pd.Index(assets).get_indexer(frame.ucid)
    for name, mask in zip(['train', 'validation', 'final_fit', 'test'], N.split_masks(frame.date)):
        frame[name] = mask
    E.parquet(ROOT/'panel.parquet', frame)
    E.coverage_reports(frame)
    configs = [dict(id=tag(m, n), model=m, standardization=n, design=DESIGN, run_id='r01') for m in N.MODELS for n in NORMS]
    E.save(ROOT/'grid.json', configs)
    E.save(ROOT/'PREPARED.json', dict(experiment=STUDY, dataset=f'{SOURCE.relative_to(REPO)} (date < {CUTOFF.date()})',
        rows=len(frame), covered_rows=int(frame.covered.sum()), features=features, assets=assets.tolist(), dates=list(map(str, dates)),
        dataset_hash=E.sha(SOURCE/'train.parquet'), meta_hash=E.sha(META), panel_hash=E.sha(ROOT/'panel.parquet'),
        channels='one asset: target_binned_return_20 (through D-35 calendar days) plus the 22 native v2.0 features (through D). '
                 'The extractor manifest string "33 momentum covariates" is inherited from the unchanged E206 extractor and is wrong here: there are 22.',
        temporal_protocol=f'E206: train 2020..2023-11-27; validation 2024-01-01..2024-11-27; final fit <=2024-11-27; test {TEST_LABEL}',
        normalizations=NORMS, design='C only', configurations=len(configs),
        limitation=('Forward window: never scored by an E206-family study; nothing selected on it; pretrained checkpoints may overlap history.'
                    if VARIANT else 'Test window already inspected by E206/E245; pretrained checkpoints may overlap history; historical comparison only.')))
    print('PREPARED', len(frame), 'rows,', int(frame.covered.sum()), 'covered,', len(configs), 'configurations', flush=True)


def extract(models, device='cuda:0'):
    """GPU worker: claim-based, so several workers on different hosts share one model asset by asset."""
    prepare()
    for model in models:
        p = pd.read_parquet(ROOT/'panel.parquet', columns=['ucid', 'covered'])
        if E.extraction_complete(model, p):
            continue
        env = {**os.environ, **EMBED_ENV}
        r = subprocess.run([E.VENVS[model], '-u', '-m', 'src.data_mani.e206_tsfm_embeddings', '--model', model, '--device', device],
                           cwd=REPO, env=env)
        if r.returncode:
            raise SystemExit(f'extractor {model} exited {r.returncode}')
    print('WORKER_DONE', models, flush=True)


def claim(dest):
    """One writer per configuration: O_EXCL claim file; a claim is released when the fit ends."""
    dest.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(dest/'CLAIM.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        return False
    os.write(fd, json.dumps(dict(host=socket.gethostname(), pid=os.getpid(), time=time.time())).encode()); os.close(fd)
    return True


def fit(model, norm):
    name = tag(model, norm); dest = ROOT/'fits'/name
    if (dest/'COMPLETE.json').exists() or (dest/'FAILED.json').exists():
        return name
    if not claim(dest):
        print('SKIP claimed elsewhere', name, flush=True)
        return None
    # systemd stop sends SIGTERM: turn it into SystemExit so the claim is released.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    p = pd.read_parquet(ROOT/'panel.parquet')
    started = time.time()
    try:
        choices = []
        for window in (N.ROLLING if norm == 'rolling' else [126]):
            pred, records, params, info = E.solve_assets(model, norm, window, DESIGN, 'selection', p)
            if not records:
                raise RuntimeError('No eligible validation assets: '+name)
            score = float(np.mean([r['mse'] for r in records]))       # equal weight per asset, validation only
            choices.append((score, window, records, params, info))
            E.parquet(dest/f'validation_w{window}.parquet', p.loc[np.isfinite(pred), ['row', 'ucid', 'date', TARGET]].assign(prediction=pred[np.isfinite(pred)]))
        score, window, records, params, info = min(choices, key=lambda c: (c[0], c[1]))
        E.save(dest/'validation_selection.json', dict(window=window, mean_asset_mse=score,
               candidate_windows=[dict(window=c[1], mse=c[0]) for c in choices], assets=records, design=info))
        pred, records, _, info = E.solve_assets(model, norm, window, DESIGN, 'final', p, params)
        out = p.loc[p.test, ['row', 'symbol', 'ucid', 'date', TARGET, 'meta_model']].copy()
        out['prediction'] = pred[p.test.to_numpy()]
        E.parquet(dest/'predictions.parquet', out)
        E.save(dest/'ridge_parameters.json', dict(window=window, assets=records, design=info))
        E.save(dest/'COMPLETE.json', dict(task=dict(tag=name, model=model, norm=norm), status='success', window=window,
               predictions=int(np.isfinite(out.prediction).sum()), fit_assets=len(records), seconds=time.time()-started, time=time.time()))
        print('FIT COMPLETE', name, round(time.time()-started), 's', flush=True)
    except Exception as error:
        E.save(dest/'FAILED.json', dict(error=str(error), traceback=traceback.format_exc(), time=time.time()))
        raise
    finally:
        (dest/'CLAIM.json').unlink(missing_ok=True)
    return name


def fit_loop(order):
    """Worker: take every unclaimed, unfinished configuration in the given model order."""
    for m in order:
        for n in NORMS:
            try:
                fit(m, n)
            except Exception as error:
                print('FIT FAILED', tag(m, n), error, flush=True)
    print('FIT_LOOP_DONE', order, flush=True)


def _fit(args):
    return fit(*args)


def run_all(workers):
    prepare()
    p = pd.read_parquet(ROOT/'panel.parquet', columns=['ucid', 'covered'])
    last = 0
    while not all(E.extraction_complete(m, p) for m in N.MODELS):
        if time.time()-last > 600:
            E.recover_locks(); last = time.time()
            try:
                E.save(ROOT/'status.json', dict(stage='extracting', progress=progress(), time=time.time()))
            except Exception as error:
                print('status write skipped:', error, flush=True)
        time.sleep(60)
    if not (ROOT/'EMBEDDINGS_READY.json').exists():
        E.save(ROOT/'status.json', dict(stage='collecting', time=time.time())); collect()
    E.save(ROOT/'status.json', dict(stage='baseline', time=time.time())); E.momentum_baseline()
    jobs = [(m, n) for m in N.MODELS for n in NORMS if not (ROOT/'fits'/tag(m, n)/'COMPLETE.json').exists()]
    E.save(ROOT/'status.json', dict(stage='fitting', remaining=len(jobs), time=time.time()))
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, fut in [(j, pool.submit(_fit, j)) for j in jobs]:
            try:
                fut.result()
            except Exception as error:
                failed.append((tag(*job), str(error)))
            E.save(ROOT/'status.json', dict(stage='fitting', done=len(list((ROOT/'fits').glob('*/COMPLETE.json'))), failed=failed, time=time.time()))
    # Other claim-aware workers may still be fitting: score only once every configuration is terminal.
    terminal = lambda: all(any((ROOT/'fits'/tag(m, n)/f).exists() for f in ['COMPLETE.json', 'FAILED.json']) for m in N.MODELS for n in NORMS)
    while not terminal():
        E.save(ROOT/'status.json', dict(stage='waiting_for_other_fit_workers', done=len(list((ROOT/'fits').glob('*/COMPLETE.json'))), failed=failed, time=time.time()))
        time.sleep(120)
    E.save(ROOT/'status.json', dict(stage='scoring', failed=failed, time=time.time()))
    score()
    E.save(ROOT/'status.json', dict(stage='complete', failed=failed, time=time.time()))


def progress():
    p = pd.read_parquet(ROOT/'panel.parquet', columns=['ucid', 'covered'])
    wanted = set(map(str, p.loc[p.covered, 'ucid'].unique())); out = {}
    for m in N.MODELS:
        d = SCR/'embeddings'/m
        # Only finished-asset records; workers' atomic-rename temp files (*.tmp.json) can vanish mid-glob.
        done = [f for f in d.glob('asset_*.json') if '.tmp.' not in f.name and not f.name.endswith(('progress.json', 'error.json'))] if d.exists() else []
        records = []
        for f in done:
            try:
                records.append(json.loads(f.read_text()))
            except (FileNotFoundError, ValueError):
                continue
        rows = sum(r.get('rows', 0) for r in records)
        sec = sum(r.get('seconds', 0) for r in records)
        out[m] = dict(assets_done=len(done), assets=len(wanted), origins_done=rows, gpu_hours=round(sec/3600, 2))
    return out


# ------------------------------------------------------------------ scoring and report

def daily_scores(frame, base, common):
    """E206.score() universe 'common', CORR/MMC part (same as E245.daily_scores)."""
    g = base.drop(columns=['prediction']).merge(frame[['row', 'prediction']], on='row', how='left', validate='1:1')
    out = []
    for d, day in g.groupby('date', sort=True):
        day = day.sort_values('ucid'); valid = np.isfinite(day.prediction) & day.row.isin(common)
        candidate = np.where(valid, day.prediction, np.nan)
        finite = valid & np.isfinite(day[TARGET]) & np.isfinite(day.meta_model)
        if finite.sum() < 10:
            continue
        y = day.loc[finite, TARGET].to_numpy()
        corr, mmc = E.matrix_scores(candidate[finite, None], y, day.loc[finite, 'meta_model'].to_numpy())
        out.append(dict(date=d, n=int(valid.sum()), corr=float(corr[0]) if np.isfinite(corr[0]) else 0., mmc=float(mmc[0]),
                        rank_ic=N.rank_ic(candidate[finite], y), mse=float(np.mean((candidate[finite]-y)**2))))
    return pd.DataFrame(out).set_index('date')


def summarize(s):
    pay = .1*s['corr']+s.mmc; cum = np.r_[0., pay.cumsum()]; cc = np.r_[0., s['corr'].cumsum()]
    dd = float((np.maximum.accumulate(cum)-cum).max())
    return {'corr': s['corr'].mean(), 'mmc': s.mmc.mean(), 'payout': pay.mean(), 'sharpe.p': pay.mean()/pay.std(ddof=0),
            'maxdd.p': dd, 'c.sharpe': s['corr'].mean()/s['corr'].std(ddof=0), 'dd(corr)': float((np.maximum.accumulate(cc)-cc).max()),
            'calmar': pay.mean()/dd if dd > 0 else np.nan, 'burn(d)': int((pay < 0).sum()), 'rank_ic': s.rank_ic.mean(), 'mse': s.mse.mean()}


def bear_stats(pay, bear_summary):
    s = pd.DataFrame(dict(payout=pay.to_numpy()), index=pd.DatetimeIndex(pay.index))
    b = bear_summary(s, BEARS_CACHE)
    return {'bear p.sharpe': b['bear_payout_sharpe'], 'bear dd(pay)': b['bear_payout_maxdd'], 'bear_n': b['bear_n']}


def score():
    from src.analysis.cross_target import newey_west
    from src.analysis.btc_regimes import BEAR_DROP, bear_periods, bear_summary, describe, shade_bears
    global BEARS_CACHE
    bears = BEARS_CACHE = bear_periods()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base = pd.read_parquet(ROOT/'momentum_baseline.parquet')
    grid = json.loads((ROOT/'grid.json').read_text())
    done = [c for c in grid if (ROOT/'fits'/c['id']/'COMPLETE.json').exists()]
    excluded = [c['id'] for c in grid if c not in done]
    preds = {c['id']: pd.read_parquet(ROOT/'fits'/c['id']/'predictions.parquet') for c in done}
    common = set(base.loc[np.isfinite(base.prediction), 'row'])
    for f in preds.values():
        common &= set(f.loc[np.isfinite(f.prediction), 'row'])
    own = pd.DataFrame([dict(tag=k, test_rows=int(np.isfinite(f.prediction).sum())) for k, f in preds.items()]
                       + [dict(tag='v2.0 feature ridge', test_rows=int(np.isfinite(base.prediction).sum()))])
    streams = {c['id']: daily_scores(preds[c['id']], base, common) for c in done}
    info = {c['id']: dict(model=c['model'], standardization=c['standardization'], inputs='TSFM H (v2.0 22 covariates)') for c in done}
    streams['v2.0 feature ridge'] = daily_scores(base, base, common)
    info['v2.0 feature ridge'] = dict(model='feature ridge', standardization='asset z-score (features)', inputs='v2.0 22 features')
    dates = sorted(set.intersection(*[set(s.index) for s in streams.values()]))
    ref_n = None; rows = []; pay = {}
    for k, s in streams.items():
        s = s.loc[dates]
        ref_n = s.n.to_numpy() if ref_n is None else ref_n
        np.testing.assert_array_equal(s.n.to_numpy(), ref_n)
        pay[k] = .1*s['corr']+s.mmc
        rows.append(dict(tag=k, **info[k], **summarize(s), **bear_stats(pay[k], bear_summary), n=len(dates)))
    table = pd.DataFrame(rows)
    for i, r in table.iterrows():
        if r.tag == 'v2.0 feature ridge':
            continue
        m, t = newey_west((pay[r.tag]-pay['v2.0 feature ridge']).to_numpy(), lag=20)
        table.loc[i, ['dpay', 't']] = [m, t]
    table['recommended'] = [RECOMMENDED.get(r.model) == r.standardization for r in table.itertuples()]
    table = table.sort_values('payout', ascending=False, kind='stable').reset_index(drop=True)
    table.to_csv(ROOT/f'{STUDY}_summary.csv', index=False); own.to_csv(ROOT/f'{STUDY}_own_coverage.csv', index=False)
    daily = pd.DataFrame(pay).loc[:, table.tag]; daily.to_csv(ROOT/f'{STUDY}_daily_payout.csv', index_label='date')
    pivot = table[table.model.ne('feature ridge')].pivot(index='standardization', columns='model', values='payout').reindex(NORMS)
    pivot.to_csv(ROOT/f'{STUDY}_payout_by_norm.csv')
    label = {r.tag: f'{r.model} | {r.standardization}' for r in table.itertuples()}
    colors = {'chronos2': 'tab:blue', 't0': 'tab:orange', 'timestral': 'tab:green', 'tabpfnts': 'tab:purple', 'feature ridge': 'black'}

    fig, ax = plt.subplots(figsize=(15, 9), layout='constrained')
    for c, r in zip(plt.get_cmap('turbo')(np.linspace(.03, .97, len(table))), table.itertuples()):
        base_row = r.model == 'feature ridge'
        ax.plot(daily.index, daily[r.tag].cumsum(), label=label[r.tag], color='black' if base_row else c, lw=2.6 if base_row else 1.1, ls='--' if base_row else '-')
    t0_, t1_ = pd.Timestamp(daily.index.min()), pd.Timestamp(daily.index.max())
    shade_bears(ax, bears, t0_, t1_)
    ax.set(title=f'{STUDY} — TSFM states on v2.0 features, design-C per-asset ridge: cumulative payout (all rows; dashed black = v2.0 feature ridge; shaded = BTC-USD bear markets)',
           xlabel='Date', ylabel='Cumulative payout score (0.1 CORR + proxy MMC)')
    ax.grid(alpha=.2); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.07), ncol=5, fontsize=7)
    fig.savefig(ROOT/f'{STUDY}_cumulative_all.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), layout='constrained', sharey=True)
    for ax, m in zip(axes.ravel(), N.MODELS):
        sub = table[table.model.eq(m)]
        for c, r in zip(plt.get_cmap('tab10')(np.arange(len(sub))), sub.itertuples()):
            ax.plot(daily.index, daily[r.tag].cumsum(), color=c, lw=2.2 if r.recommended else 1.1, label=r.standardization+(' (recommended)' if r.recommended else ''))
        ax.plot(daily.index, daily['v2.0 feature ridge'].cumsum(), color='black', ls='--', lw=2, label='v2.0 feature ridge')
        shade_bears(ax, bears, t0_, t1_)
        ax.set_title(m); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('Cumulative payout by TSFM, one line per H standardization (shaded = BTC-USD bear markets)')
    fig.savefig(ROOT/f'{STUDY}_cumulative_by_model.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10), layout='constrained', sharey=True)
    for ax, n in zip(axes.ravel(), NORMS):
        sub = table[table.standardization.eq(n)].sort_values('payout', ascending=False)
        for r in sub.itertuples():
            ax.plot(daily.index, daily[r.tag].cumsum(), color=colors[r.model], lw=2.2 if r.recommended else 1.3,
                    label=f'{r.model} {r.payout:.4f}'+(' (rec.)' if r.recommended else ''))
        ax.plot(daily.index, daily['v2.0 feature ridge'].cumsum(), color='black', ls='--', lw=1.8,
                label=f"feature ridge {table.set_index('tag').payout['v2.0 feature ridge']:.4f}")
        shade_bears(ax, bears, t0_, t1_)
        ax.set_title(n); ax.grid(alpha=.2); ax.legend(fontsize=7, loc='upper left'); ax.tick_params(axis='x', labelrotation=30, labelsize=7)
    fig.suptitle('Cumulative payout by H standardization, one line per TSFM (legend: mean daily payout; thick = recommended norm; dashed = v2.0 feature ridge; shaded = BTC-USD bear markets)')
    fig.savefig(ROOT/f'{STUDY}_cumulative_by_norm.png', dpi=150); plt.close(fig)

    # one series per standardization: the equal-weight mean of the 4 TSFMs' daily payouts, cumulated
    norm_avg = pd.DataFrame({n: daily[table[table.standardization.eq(n) & table.model.ne('feature ridge')].tag].mean(axis=1) for n in NORMS})
    norm_avg.to_csv(ROOT/f'{STUDY}_daily_payout_norm_average.csv', index_label='date')
    fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
    for c, n in zip(plt.get_cmap('tab10')(np.arange(len(NORMS))), norm_avg.mean().sort_values(ascending=False).index):
        ax.plot(norm_avg.index, norm_avg[n].cumsum(), color=c, lw=1.8, ls=':' if n in N.ROW_NORMS else '-',
                label=f'{n} {norm_avg[n].mean():.4f}')
    ax.plot(daily.index, daily['v2.0 feature ridge'].cumsum(), color='black', ls='--', lw=2.2,
            label=f"v2.0 feature ridge {daily['v2.0 feature ridge'].mean():.4f}")
    shade_bears(ax, bears, t0_, t1_)
    ax.set(title='Cumulative payout of the 4-TSFM average, by H standardization (legend: mean daily payout; dotted = per-row norms; shaded = BTC-USD bear markets)',
           xlabel='Date', ylabel='Cumulative payout score (0.1 CORR + proxy MMC)')
    ax.grid(alpha=.2); ax.legend(loc='upper left', fontsize=9)
    fig.savefig(ROOT/f'{STUDY}_cumulative_norm_average.png', dpi=150); plt.close(fig)

    order = list(norm_avg.mean().sort_values(ascending=False).index)
    cm = norm_avg[order].assign(**{'v2.0 feature ridge': daily['v2.0 feature ridge']}).corr()
    cm.to_csv(ROOT/f'{STUDY}_norm_average_correlation.csv')
    fig, ax = plt.subplots(figsize=(9, 7.5), layout='constrained')
    im = ax.imshow(cm.to_numpy(), vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(len(cm)), cm.columns, rotation=45, ha='right'); ax.set_yticks(range(len(cm)), cm.index)
    for i in range(len(cm)):
        for j in range(len(cm)):
            v = cm.iat[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=9, color='white' if abs(v) > .6 else 'black')
    fig.colorbar(im, ax=ax, shrink=.8)
    ax.set_title('Correlation of DAILY payouts: 4-TSFM average per standardization and the v2.0 feature ridge (same dates)')
    fig.savefig(ROOT/f'{STUDY}_norm_average_correlation.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 12), layout='constrained')
    im = ax.imshow(np.corrcoef(daily.to_numpy().T), vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(len(table)), [label[t] for t in table.tag], rotation=90, fontsize=7)
    ax.set_yticks(range(len(table)), [label[t] for t in table.tag], fontsize=7)
    fig.colorbar(im, ax=ax); ax.set_title('Correlation of DAILY payouts (same dates)')
    fig.savefig(ROOT/f'{STUDY}_payout_correlation.png', dpi=150); plt.close(fig)

    # Inputs comparison on the intersection with E206's common sample: v2.0 22 covariates (E247) vs E206's
    # 33 momentum covariates, recommended standardization only (no test-window choice of norm).
    cmp_rows, cmp_pay = [], {}
    CMP = E206_ROOT if not VARIANT else ROOT/'momentum3'          # E256: E206's protocol on the forward momentum3 panel
    have_cmp = (CMP/'COMPLETE.json').exists() if VARIANT else True
    if not have_cmp:
        print('momentum3 comparison not ready: section omitted', flush=True)
    e206_common = set(pd.read_parquet(CMP/'momentum_baseline.parquet').row) if have_cmp else set()
    e206_grid = json.loads((CMP/'grid.json').read_text()) if have_cmp else []
    for c in e206_grid:
        e206_common &= set(pd.read_parquet(CMP/'fits'/c['id']/'predictions.parquet').query('prediction == prediction').row)
    inter = common & e206_common
    e206_base = pd.read_parquet(CMP/'momentum_baseline.parquet') if have_cmp else None
    entries = []
    if have_cmp:
        entries = [('E247', m, RECOMMENDED[m], preds.get(tag(m, RECOMMENDED[m]))) for m in N.MODELS]
        entries += [('E247', 'feature ridge', 'v2.0 22 features', base)]
        for m in N.MODELS:
            cid = next(c['id'] for c in e206_grid if c['model'] == m and c['standardization'] == RECOMMENDED[m] and c['design'] == 'C')
            entries.append(('E206', m, RECOMMENDED[m], pd.read_parquet(CMP/'fits'/cid/'predictions.parquet')))
        entries.append(('E206', 'feature ridge', 'momentum3 33 features', e206_base))
    for study, m, n, f in entries:
        if f is None:
            continue
        s = daily_scores(f, base, inter); key = f'{study} {m} {n}'
        cmp_pay[key] = s
        cmp_rows.append(dict(row=key, study=study, inputs='v2.0 22' if study == 'E247' else 'momentum3 33', model=m, standardization=n))
    cdates = sorted(set.intersection(*[set(s.index) for s in cmp_pay.values()])) if cmp_pay else []
    for r in cmp_rows:
        cs = cmp_pay[r['row']].loc[cdates]
        r.update(summarize(cs)); r.update(bear_stats(.1*cs['corr']+cs['mmc'], bear_summary)); r['n'] = len(cdates)
    cmp = pd.DataFrame(cmp_rows, columns=None if cmp_rows else ['row', 'study', 'inputs', 'model', 'standardization', 'payout'])
    for i, r in cmp[cmp.study.eq('E247')].iterrows():
        twin = cmp[(cmp.study == 'E206') & (cmp.model == r.model)].row.iloc[0]
        d = (.1*cmp_pay[r.row].loc[cdates, 'corr']+cmp_pay[r.row].loc[cdates, 'mmc'])-(.1*cmp_pay[twin].loc[cdates, 'corr']+cmp_pay[twin].loc[cdates, 'mmc'])
        cmp.loc[i, ['dpay_vs_E206', 't']] = newey_west(d.to_numpy(), lag=20)
    cmp = cmp.sort_values('payout', ascending=False).reset_index(drop=True)
    cmp.to_csv(ROOT/f'{STUDY}_vs_E206_inputs.csv', index=False)

    fwd_html = ''
    if VARIANT == 'full':
        prev = pd.read_csv(E247_ROOT/'E247_summary.csv')[['tag', 'payout']].rename(columns={'payout': 'payout E247 window'})
        fwdp = pd.read_csv(E256_ROOT/'E256_summary.csv')[['tag', 'payout']].rename(columns={'payout': 'payout forward'})
        fw = table[['tag', 'model', 'standardization', 'payout', 'sharpe.p', 'maxdd.p']].merge(prev, on='tag').merge(fwdp, on='tag')
        for c, r in [('payout', 'rank full'), ('payout E247 window', 'rank E247'), ('payout forward', 'rank fwd')]:
            fw[r] = fw[c].rank(ascending=False).astype(int)
        rho = fw[['payout E247 window', 'payout forward']].corr(method='spearman').iloc[0, 1]
        fw.to_csv(ROOT/f'{STUDY}_full_vs_windows.csv', index=False)
        fwd_html = ('<h2>Full window against its two parts, same fitted models</h2>'
                    '<p>Payout on the full 2025-01-01..2026-11-03 window (this report) next to the same row on E247\'s test window '
                    '(2025-01-01..2026-02-19, already inspected) and on E256\'s forward window (2026-02-20..2026-11-03, clean). '
                    f'Spearman rank correlation of payouts between the two parts across the {len(fw)} rows: {rho:+.2f}. '
                    'Each part is on its own common rows, so the full figure is close to, not exactly, the date-weighted mean of the two.</p>'
                    + fw[['model', 'standardization', 'payout', 'payout E247 window', 'payout forward', 'rank full', 'rank E247', 'rank fwd', 'sharpe.p', 'maxdd.p']]
                    .to_html(index=False, float_format=lambda v: f'{v:.5f}'))
    elif VARIANT:
        prev = pd.read_csv(E247_ROOT/'E247_summary.csv')[['tag', 'payout', 'sharpe.p', 'maxdd.p']]
        fw = table[['tag', 'model', 'standardization', 'payout', 'sharpe.p', 'maxdd.p']].merge(prev, on='tag', suffixes=('', ' E247'))
        fw['rank fwd'] = fw.payout.rank(ascending=False).astype(int); fw['rank E247'] = fw['payout E247'].rank(ascending=False).astype(int)
        rho = fw[['payout', 'payout E247']].corr(method='spearman').iloc[0, 1]
        fw.to_csv(ROOT/f'{STUDY}_forward_vs_E247.csv', index=False)
        fwd_html = ('<h2>Forward window against E247\'s window, same fitted models</h2>'
                    f'<p>Payout on the forward window (this report) next to the same row on E247\'s 2025-01-01..2026-02-19 test window. '
                    f'Spearman rank correlation of payouts across the {len(fw)} rows: {rho:+.2f}. Fits are identical; only the scored dates differ.</p>'
                    + fw[['model', 'standardization', 'payout', 'payout E247', 'rank fwd', 'rank E247', 'sharpe.p', 'sharpe.p E247', 'maxdd.p', 'maxdd.p E247']]
                    .to_html(index=False, float_format=lambda v: f'{v:.5f}'))
    cols = ['model', 'standardization', 'corr', 'mmc', 'payout', 'sharpe.p', 'bear p.sharpe', 'maxdd.p', 'bear dd(pay)', 'calmar', 'burn(d)', 'rank_ic', 'dpay', 't', 'n']
    fmt = {c: (lambda x: f'{x:.5f}' if isinstance(x, float) and np.isfinite(x) else ('' if isinstance(x, float) else str(x))) for c in cols+['dpay_vs_E206']}
    best = table[table.model.ne('feature ridge')].groupby('model').head(1)
    html = ('<html><head><meta charset="utf-8"><style>body{font-family:sans-serif;margin:22px;font-size:12px}table{border-collapse:collapse;font-size:10px;page-break-inside:avoid}'
            'td,th{border:1px solid #ccc;padding:2px 5px}img{width:100%;page-break-inside:avoid}</style></head><body>'
            '<h1>E247 — frozen TSFM states on the original v2.0 features, every H standardization, design-C per-asset ridge</h1>'
            '<p>The v2.0 panel is split into assets. Each asset is passed on its own through Timestral, t0, Chronos-2 and TabPFN-TS: '
            'its resolved target20 history (labels only through D−35 calendar days) plus its 22 native v2.0 features (through D), 256-date context. '
            'The pre-head state at each origin is H. Each of the eight H standardizations is applied, standardized H is concatenated over the fixed '
            'training-asset vocabulary (design C), and one ridge per predicted asset is fitted (alpha from 33 values on 2024 validation MSE, '
            'rolling window chosen on validation, fresh final fit). Per-asset forecasts are re-assembled into one cross-section per date and scored. '
            f'Test {TEST_LABEL}; every row is on the same {len(common):,} asset-dates / {len(dates)} dates where all rows predict. '
            'Payout = 0.1 CORR + historical-meta proxy MMC; sharpe.p = mean / population sd of daily payout; maxdd.p = deepest fall of cumulative payout; '
            'burn(d) = days with negative payout. dpay / t: paired Newey-West (lag 20) daily-payout delta vs the v2.0 feature ridge '
            '(per-asset ridge on the same 22 features, same training rows). '
            f'bear p.sharpe / bear dd(pay): the same two statistics on the {int(table.bear_n.iloc[0])} of {len(dates)} test dates inside BTC-USD bear markets '
            f'(peak-to-trough falls of at least {BEAR_DROP:.0%} in the BTC-USD close, labelled ex post; bear dates are cumulated in order with the gaps skipped): '
            f'{describe(bears, pd.Timestamp(dates[0]), pd.Timestamp(dates[-1]))}. Shaded on the cumulative-payout plots.</p>'
            + (f'<p><b>Excluded (no completed fit):</b> {", ".join(excluded)}</p>' if excluded else '')
            + '<h2>Payout by standardization</h2>'+pivot.to_html(float_format=lambda v: f'{v:.5f}')
            + '<h2>Best standardization per TSFM</h2>'+best[cols].to_html(index=False, formatters=fmt, na_rep='')
            + '<h2>All rows, by payout</h2>'+table[cols].to_html(index=False, formatters=fmt, na_rep='')
            + '<h2>Cumulative payout</h2><img src="E247_cumulative_all.png"><img src="E247_cumulative_by_model.png"><img src="E247_cumulative_by_norm.png">'
            + '<p>Average by standardization: for each standardization, the daily payouts of Chronos-2, t0, Timestral and TabPFN-TS are averaged with equal weight (an average of the four payout series, not a prediction-level blend), then cumulated.</p>'
            + '<img src="E247_cumulative_norm_average.png">'
            + f'<p>Pearson correlation of the same daily payout series, over the {len(dates)} common dates (ordered by mean payout).</p><img style="width:70%" src="E247_norm_average_correlation.png">'
            + '<h2>Daily-payout correlation</h2><img style="width:88%" src="E247_payout_correlation.png">'
            + fwd_html
            + ('' if not have_cmp else '<h2>Same models, other inputs: v2.0 22 vs E206 momentum3 33 covariates</h2>'
            f'<p>Recommended standardization only (Chronos-2/t0 rolling, TabPFN-TS asset, Timestral robust), so no row picks its norm on the test window. '
            f'Intersection of both studies\' common samples: {len(inter):,} asset-dates, {len(cdates)} dates. dpay_vs_E206 / t: paired NW20 delta vs the same TSFM on momentum3.</p>'
            + cmp[['study', 'inputs', 'model', 'standardization', 'corr', 'mmc', 'payout', 'sharpe.p', 'bear p.sharpe', 'maxdd.p', 'bear dd(pay)', 'dpay_vs_E206', 't', 'n']].to_html(index=False, formatters=fmt, na_rep='')
            + ('<p>Historical comparison on a test window already inspected by E206/E245; pretrained checkpoints may overlap the history. '
               'Choosing the best standardization per model on this table is selection on the test window. No live or investment-return claim.</p>'
               if not VARIANT else ('<p>Full window: the first 297 dates (to 2026-02-19) were already inspected by E206/E245/E247 and the '
               'recommended standardizations were set there; the last 183 dates are E256\'s clean forward window. Pretrained checkpoints may '
               'overlap the history. No live or investment-return claim.</p>' if VARIANT == 'full' else
               '<p>Forward window: no E206-family study has scored these dates and nothing in this report was selected on '
               'them. Pretrained checkpoints may overlap the history. No live or investment-return claim.</p>')))
            + ((ROOT/'ensembles'/'E253_section.html').read_text() if (ROOT/'ensembles'/'E253_section.html').exists() else '')  # E253 add-on
            + ''.join((ROOT/sub/f'{e}_section.html').read_text() for sub, e in [('panel_fe', 'E254'), ('random_features', 'E255')]
                      if (ROOT/sub/f'{e}_section.html').exists())  # E254 / E255 add-ons
            + '</body></html>')
    if VARIANT:
        window = 'full out-of-sample window 2025-01-01..2026-11-03' if VARIANT == 'full' else 'forward window'
        html = (html.replace('src="E247_', f'src="{STUDY}_').replace('<h1>E247 — frozen TSFM states on the original v2.0 features',
                f'<h1>{STUDY} — E247 on refreshed v2.0, {window}: frozen TSFM states on the original v2.0 features'))
    page = ROOT/('E247_v20_tsfm_norms.html' if not VARIANT else f'{STUDY}_v20_tsfm_{"full" if VARIANT == "full" else "forward"}.html'); page.write_text(html)
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', 'lovelace', f'cd {REPO} && {E.PYTHON} -m src.analysis.html_pdf {page}'],
                       capture_output=True, text=True, timeout=900)
    E.save(ROOT/'COMPLETE.json', dict(experiment=STUDY, status='success' if r.returncode == 0 else 'pdf_failed', rows=len(table), dates=len(dates),
           common_rows=len(common), excluded=excluded, report=str(page.with_suffix('.pdf')), stderr=r.stderr[-2000:], time=time.time()))
    print(table[cols].to_string(index=False)); print(cmp.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['prepare', 'extract', 'fit', 'fitloop', 'all', 'score', 'progress'])
    ap.add_argument('--models', default=','.join(N.MODELS)); ap.add_argument('--model'); ap.add_argument('--norm')
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    if a.command == 'extract':
        extract(a.models.split(','), a.device)
    elif a.command == 'fit':
        fit(a.model, a.norm)
    elif a.command == 'fitloop':
        fit_loop(a.models.split(','))
    elif a.command == 'all':
        run_all(a.workers)
    elif a.command == 'progress':
        print(json.dumps(progress(), indent=1))
    else:
        globals()[a.command]()
