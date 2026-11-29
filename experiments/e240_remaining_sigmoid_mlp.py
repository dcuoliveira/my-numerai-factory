"""E240: finish the five E218 design-C inputs missing E238's sigmoid treatment.

Reuse the exact E238 fitting engine and E218-selected per-asset settings. Query
labels are observation-only diagnostics, never used for updates or stopping.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

import joblib
import numpy as np
import pandas as pd
import sklearn

REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO),str(REPO/'experiments')]
from experiments import e238_bounded_mlp as M
from experiments import e218_asset_ktz_states as B
from src.cluster import budget,manager
from src.analysis.e218_ktz_report import metrics
E=B.E
ROOT=REPO/'results/reports/crypto/e240_remaining_sigmoid_mlp'
SCR=Path('/scratch/danielco/e240_remaining_sigmoid_mlp')
CONFIGS=['c01','c03','c04','c05','c06']
SHARDS=4


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);SCR.mkdir(parents=True,exist_ok=True)
    if (ROOT/'PREPARED.json').exists():return
    E.save(ROOT/'status.json',dict(stage='pinning_existing_inputs',time=time.time()))
    shutil.copy2(B.ROOT/'panel.parquet',ROOT/'panel.parquet')
    configs={c['id']:c for c in json.loads((B.ROOT/'plan.json').read_text())}
    plan={}
    for cid in CONFIGS:
        c=configs[cid];tag=cid+'_mlp_ktz';directory=B.ROOT/'fits'/tag
        assert (directory/'COMPLETE.json').exists(),directory
        source=B.SCR/'inputs'/cid/'final.npy'
        destination=SCR/'inputs'/f'{cid}.npy';destination.parent.mkdir(parents=True,exist_ok=True)
        # E218 can release its caches when CatBoost finishes; own a pinned copy.
        if not destination.exists():
            # Scratch is shared: another hard link retains immutable bytes even
            # after E218 unlinks its completed cache, without recopying 7 GB.
            try:os.link(source,destination)
            except OSError:
                temporary=destination.with_suffix('.copying')
                shutil.copyfile(source,temporary)
                assert E.sha(temporary)==E.sha(source)
                temporary.replace(destination)
        width=np.load(destination,mmap_mode='r').shape[1]
        assert width%len(c['vocabulary'])==0 and len(set(c['vocabulary']))==len(c['vocabulary'])
        records={}
        for path in sorted((directory/'assets').glob('*.json')):
            asset=path.stem;checkpoint=B.SCR/'models'/tag/f'asset_{asset}.joblib'
            records[asset]=dict(checkpoint=str(checkpoint),checkpoint_hash=E.sha(checkpoint),record=json.loads(path.read_text()),record_hash=E.sha(path))
        assert len(records)==180
        plan[cid]=dict(config=c,tag=tag,matrix=str(destination),matrix_hash=E.sha(destination),assets=records)
        E.save(ROOT/'plan.json',plan)
        E.save(ROOT/'status.json',dict(stage='pinning_existing_inputs',pinned_configs=list(plan),time=time.time()))
    common=M.RESULTS/'common_keys.parquet'
    shutil.copy2(common,ROOT/'common_keys.parquet')
    E.save(ROOT/'PREPARED.json',dict(experiment='E240',sklearn=sklearn.__version__,
        model_code_hash=E.sha(REPO/'src/prediction/bounded_mlp.py'),fit_engine_hash=E.sha(REPO/'experiments/e238_bounded_mlp.py'),
        panel_hash=E.sha(ROOT/'panel.parquet'),common_keys_hash=E.sha(ROOT/'common_keys.parquet'),
        head_gain=.001,bias='logit clipped per-asset final-training target mean',
        setting='Fresh sklearn hidden initialization; exact E218 selected per-asset settings, final-fit rows, columns and scalers; no new tuning',
        query_use='Epoch diagnostics only, never updates/stopping/checkpoint selection',
        expected_assets=900,expected_portfolios=5,cpu_share=.30,worker_cores=4,worker_ram_gb=24,shards_per_config=SHARDS,host=socket.gethostname()))


def fit(cid,shard):
    prepared=json.loads((ROOT/'PREPARED.json').read_text())
    assert prepared['fit_engine_hash']==E.sha(REPO/'experiments/e238_bounded_mlp.py')
    assert prepared['panel_hash']==E.sha(ROOT/'panel.parquet')
    assert prepared['common_keys_hash']==E.sha(M.RESULTS/'common_keys.parquet')
    entry=json.loads((ROOT/'plan.json').read_text())[cid]
    assert entry['matrix_hash']==E.sha(entry['matrix'])
    # Replay a representative original head per shard, independently checking
    # that the pinned matrix/scaler/columns reproduce E218's stored forecasts.
    asset=sorted(entry['assets'])[shard::SHARDS][0]
    panel=pd.read_parquet(ROOT/'panel.parquet',columns=['row','ucid','step'])
    common_rows=pd.read_parquet(ROOT/'common_keys.parquet',columns=['row']).row
    query=panel.loc[panel.row.isin(common_rows)&panel.ucid.astype(str).eq(asset)].head(3)
    state=joblib.load(entry['assets'][asset]['checkpoint'])
    phi=np.load(entry['matrix'],mmap_mode='r')
    x=np.asarray(phi[query.step.to_numpy()][:,state['columns']],float)
    actual=state['estimator'].predict(x)
    source=B.ROOT/'fits'/entry['tag']/'predictions.parquet'
    expected=pd.read_parquet(source).set_index('row').prediction.reindex(query.row).to_numpy()
    assert len(query)==3 and np.isfinite(expected).all()
    np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)
    E.save(ROOT/'preflight'/f'{cid}_{shard}.json',dict(asset=asset,rows=query.row.tolist(),
        original_prediction_replay_max_error=float(np.max(np.abs(actual-expected))),source_prediction_sha256=E.sha(source)))
    del state,phi,x,panel
    M.ROOT,M.SCR=ROOT,SCR
    M.SHARDS=SHARDS
    M.fit(cid,shard)


def finish():
    plan=json.loads((ROOT/'plan.json').read_text())
    common=pd.read_parquet(ROOT/'common_keys.parquet').sort_values(['date','ucid']).reset_index(drop=True)
    assert len(common)==40652 and common.date.nunique()==297
    streams=[];columns=[];extra=[]
    for cid in CONFIGS:
        c=plan[cid]['config'];tag=cid+'_mlp_sigmoid'
        paths=sorted((ROOT/'fits'/cid/'assets').glob('*/COMPLETE.json'))
        assert len(paths)==180
        frames=[pd.read_parquet(path.parent/'predictions.parquet') for path in paths]
        frame=pd.concat(frames,ignore_index=True)
        assert frame.row.is_unique and set(frame.row)==set(common.row)
        values=frame.set_index('row').prediction.reindex(common.row).to_numpy(float)
        assert np.isfinite(values).all() and ((values>=0)&(values<=1)).all()
        E.parquet(ROOT/'fits'/tag/'predictions.parquet',frame)
        E.save(ROOT/'fits'/tag/'COMPLETE.json',dict(task=dict(tag=tag,model='mlp_sigmoid'),assets=180,source_config=cid))
        columns.append(values)
        streams.append(dict(tag=tag,learner='mlp_sigmoid',foundation=c['model'],standardization=c['norm'],design='C'))
        extra.append(dict(root=str(ROOT),source_tag=tag,config=c))
    raw=np.column_stack(columns);daily=[];mses=[];dates=[];counts=[]
    for date,idx in common.groupby('date',sort=True).indices.items():
        y=common.loc[idx,E.TARGET].to_numpy();meta=common.loc[idx,'meta_model'].to_numpy()
        corr,mmc=E.matrix_scores(raw[idx],y,meta)
        daily.append(np.column_stack([corr,mmc]));mses.append(np.mean((raw[idx]-y[:,None])**2,axis=0));dates.append(date);counts.append(len(idx))
    scores=np.stack(daily);assert np.isfinite(scores).all()
    table=pd.DataFrame(streams).assign(n_dates=len(dates),mean_coverage=np.mean(counts),mse=np.mean(mses,axis=0),**metrics(scores))
    table.sort_values('payout',ascending=False).to_csv(ROOT/'all_model_window_rows.csv',index=False)
    np.savez_compressed(ROOT/'daily_scores.npz',dates=np.asarray(dates,dtype='datetime64[ns]'),scores=scores,tags=np.asarray([s['tag'] for s in streams]))
    # E236 also checks all 21 historical streams and E238's two existing sigmoids,
    # routes the full panel and verifies each new metric against this table.
    from experiments import e236_e218_completed_heads_report as comparison
    comparison.main(additional_sigmoid=extra)
    audit=json.loads((comparison.ROOT/'audit.json').read_text())
    E.save(ROOT/'audit.json',dict(outcome='PASS WITH CONDITIONS',rows=40652,dates=297,assets=900,
        source_prepared_sha256=E.sha(ROOT/'PREPARED.json'),source_plan_sha256=E.sha(ROOT/'plan.json'),
        consolidated_audit_sha256=E.sha(comparison.ROOT/'audit.json'),same_original_common_keys=audit['same_original_common_keys'],
        original_21_scores_unchanged_atol=audit['original_21_scores_unchanged_atol'],routing=audit['routing'],
        conditions=['Original source-vintage/pretraining limits and original learner tuning budgets remain',
                    'Sigmoid head and head initialization change together, with original hyperparameters frozen',
                    'Historical comparison only; no live or marginal native-feature claim']))
    E.save(ROOT/'COMPLETE.json',dict(status='complete',experiment='E240',new_portfolios=5,asset_fits=900,
        report=str(comparison.ROOT/'E236_E218_MLP_LightGBM_Ridge.pdf'),time=time.time()))
    failed=ROOT/'FAILED.json'
    if failed.exists():
        recovery=ROOT/'recovery';recovery.mkdir(exist_ok=True)
        failed.replace(recovery/f'report_failure_before_recovery_{time.time_ns()}.json')
    E.save(ROOT/'status.json',dict(stage='complete',completed_assets=900,expected_assets=900,completed_portfolios=5,time=time.time()))


def supervise():
    def interrupt(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    prepare();file=ROOT/'supervisor.json'
    state=json.loads(file.read_text()) if file.exists() else dict(attempts={},owned={})
    try:
        while not (ROOT/'COMPLETE.json').exists():
            try:
                probes=B.placement_probes()
                snapshots=manager.status(names=[h.name for h in probes],timeout=5)
                active,_=E.unit_states(snapshots);jobs=[]
                for cid in CONFIGS:
                    for shard in range(SHARDS):
                        if (ROOT/'shards'/f'{cid}_{shard}.json').exists():continue
                        name=f'e240_{cid}_s{shard}';unit='nmr-'+name
                        if unit in active:continue
                        if unit in state['owned'] and state['owned'][unit] not in snapshots:continue
                        if state['attempts'].get(name,0)>=3:raise RuntimeError('Three failed attempts: '+name)
                        jobs.append(budget.Job(name,f'{B.PY} -u experiments/e240_remaining_sigmoid_mlp.py fit --config {cid} --shard {shard}',cores=4,ram_gb=24))
                reporting=all((ROOT/'shards'/f'{c}_{s}.json').exists() for c in CONFIGS for s in range(SHARDS))
                if reporting:
                    # Keep the strict original-score replay on its reference CPU
                    # host; float32 power transforms differ slightly across CPUs.
                    probes=[h for h in probes if h.name=='deepfive']
                    name='e240_report';unit='nmr-'+name
                    jobs=[]
                    if unit not in active:
                        if state['attempts'].get(name,0)>=3:raise RuntimeError('Three failed report attempts')
                        jobs=[budget.Job(name,f'{B.PY} -u experiments/e240_remaining_sigmoid_mlp.py finish',cores=1,ram_gb=8)]
                placements,waiting=budget.distribute(jobs,probes,share=.30)
                # Conservative admission on RAM, including every managed job.
                reserved={h:sum(24 for r in rows if r['state'].startswith('active')) for h,rows in snapshots.items()}
                for placement in placements:
                    host=next(h for h in probes if h.name==placement.host)
                    if reserved.get(host.name,0)+placement.job.ram_gb>budget.ram_cap_gb(host,.30):continue
                    subprocess.run(['ssh','-o','BatchMode=yes',placement.host,'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user reset-failed '+placement.unit],capture_output=True,timeout=15)
                    ok,message=manager.launch(placement);print('LAUNCH',ok,message,flush=True)
                    if ok:
                        state['owned'][placement.unit]=placement.host
                        state['attempts'][placement.job.name]=state['attempts'].get(placement.job.name,0)+1
                        reserved[host.name]=reserved.get(host.name,0)+placement.job.ram_gb
                        E.save(file,state)
                E.save(ROOT/'status.json',dict(stage='scoring_and_reporting' if reporting else 'fitting',completed_assets=len(list((ROOT/'fits').glob('*/assets/*/COMPLETE.json'))),expected_assets=900,
                    waiting=[j.name for j,_ in waiting],time=time.time()))
            except (OSError,subprocess.TimeoutExpired) as error:
                print('TRANSIENT',repr(error),flush=True)
            time.sleep(30)
    except Exception as error:
        E.save(ROOT/'FAILED.json',dict(error=str(error),traceback=traceback.format_exc(),time=time.time()));raise
    finally:
        for host in set(state['owned'].values()):
            manager.stop(host,[u for u,h in state['owned'].items() if h==host],timeout=20)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','supervise','fit','finish'])
    parser.add_argument('--config',choices=CONFIGS);parser.add_argument('--shard',type=int,choices=range(SHARDS))
    args=parser.parse_args()
    if args.command=='fit':
        if args.config is None or args.shard is None:parser.error('fit requires --config and --shard')
        fit(args.config,args.shard)
    elif args.command=='prepare':prepare()
    elif args.command=='finish':finish()
    else:supervise()
