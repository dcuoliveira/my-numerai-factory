"""E238: native sklearn sigmoid heads; fixed E218 configurations and real telemetry."""
import argparse,json,os,sys,time,shutil,socket,signal,subprocess,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib,sklearn
from sklearn.pipeline import Pipeline
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO),str(REPO/'experiments')]
from experiments import e218_asset_ktz_states as B
from src.prediction.bounded_mlp import SigmoidMLPRegressor
from src.analysis.asset_ktz_states import wrapper
from src.cluster import budget,manager
E=B.E
ROOT=REPO/'results/reports/crypto/e238_bounded_mlp';SCR=Path('/scratch/danielco/e238_bounded_mlp')
DIAG=REPO/'results/reports/crypto/e237_mlp_diagnostics';RESULTS=REPO/'results/reports/crypto/e236_e218_completed_heads'
SHARDS=4


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);SCR.mkdir(parents=True,exist_ok=True)
    if (ROOT/'PREPARED.json').exists():return
    E.save(ROOT/'status.json',dict(stage='preparing_pinned_inputs',time=time.time()))
    shutil.copy2(B.ROOT/'panel.parquet',ROOT/'panel.parquet')
    configs={c['id']:c for c in json.loads((B.ROOT/'plan.json').read_text())};plan={}
    for role in ['best','worst']:
        info=json.loads((DIAG/role/'reconstruction.json').read_text());tag=info['tag'];c=configs[tag.split('_')[0]]
        assert E.sha(ROOT/'panel.parquet')==info['source_panel_sha256']
        source=Path(info['input_matrix']);destination=SCR/'inputs'/f'{role}.npy';destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():
            temporary=destination.with_suffix('.copying');shutil.copyfile(source,temporary)
            assert E.sha(temporary)==info['input_matrix_sha256'];temporary.replace(destination)
        assert E.sha(destination)==info['input_matrix_sha256']
        records={}
        for checkpoint in info['checkpoint_sources']:
            asset=checkpoint['asset'];path=B.ROOT/'fits'/tag/'assets'/f'{asset}.json';record=json.loads(path.read_text())
            records[asset]=dict(checkpoint=checkpoint['checkpoint'],checkpoint_hash=checkpoint['sha256'],record=record,record_hash=E.sha(path))
        assert len(records)==180
        plan[role]=dict(config=c,tag=tag,matrix=str(destination),matrix_hash=info['input_matrix_sha256'],assets=records)
        E.save(ROOT/'status.json',dict(stage='preparing_pinned_inputs',copied_role=role,time=time.time()))
    E.save(ROOT/'plan.json',plan)
    E.save(ROOT/'PREPARED.json',dict(experiment='E238',head_gain=.001,bias='logit clipped per-asset final-training target mean',
       sklearn=sklearn.__version__,model_code_hash=E.sha(REPO/'src/prediction/bounded_mlp.py'),panel_hash=E.sha(ROOT/'panel.parquet'),
       setting='Exact E218 selected per-asset hyperparameters and final-fit inputs/scalers; fresh sklearn hidden init; no new tuning',
       query_use='Epoch diagnostics only, never updates/stopping/checkpoint selection',original_groups_selected_posthoc=True,
       cpu_share=.30,worker_cores=4,worker_ram_gb=24,shards_per_role=SHARDS,host=socket.gethostname()))


def fit(role,shard):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=int(os.getenv('NMR_SLOT_CORES','4'))):_fit(role,shard)


def _fit(role,shard):
    prepared=json.loads((ROOT/'PREPARED.json').read_text())
    assert prepared['sklearn']==sklearn.__version__ and prepared['model_code_hash']==E.sha(REPO/'src/prediction/bounded_mlp.py')
    plan=json.loads((ROOT/'plan.json').read_text())[role]
    phi=np.load(plan['matrix'],mmap_mode='r');p=pd.read_parquet(ROOT/'panel.parquet');assert np.array_equal(p.row,np.arange(len(p)))
    common=pd.read_parquet(RESULTS/'common_keys.parquet',columns=['row']).row.to_numpy(int)
    common_mask=np.zeros(len(p),bool);common_mask[common]=True
    assets=sorted(plan['assets']);mine=assets[shard::SHARDS];finished=0
    for asset in mine:
        root=ROOT/'fits'/role/'assets'/asset;marker=root/'COMPLETE.json'
        if marker.exists():finished+=1;continue
        root.mkdir(parents=True,exist_ok=True);started=time.time()
        entry=plan['assets'][asset];record=entry['record']
        assert E.sha(entry['checkpoint'])==entry['checkpoint_hash']
        state=joblib.load(entry['checkpoint']);scaler=state['estimator'].steps[0][1];columns=state['columns']
        ft=np.asarray(record['final_rows'],int)
        query=p.index[common_mask & p.ucid.astype(str).eq(asset).to_numpy()].to_numpy()
        assert len(ft)==record['n_final'] and len(query)>0
        assert p.loc[ft,'final_fit'].all() and not p.loc[ft,'test'].any() and p.loc[query,'test'].all()
        assert p.loc[ft,'date'].max()+pd.Timedelta(days=35)<=p.loc[query,'date'].min()
        x=scaler.transform(np.asarray(phi[p.step.iloc[ft]][:,columns],float))
        q=scaler.transform(np.asarray(phi[p.step.iloc[query]][:,columns],float))
        y=p.loc[ft,E.TARGET].to_numpy();qy=p.loc[query,E.TARGET].to_numpy()
        options=wrapper('mlp_ktz').ModelClass.steps[-1][1].get_params()
        options.update({k.removeprefix('mlp__'):v for k,v in record['selected']['parameters'].items()})
        model=SigmoidMLPRegressor(**options)
        print('START',role,asset,len(ft),len(query),flush=True)
        try:
            model.fit(x,y,diagnostic_X=q,diagnostic_y=qy)
            prediction=model.predict(q)
            assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
            np.testing.assert_allclose(prediction,model.query_snapshots_[-1],rtol=1e-7,atol=1e-9)
            np.testing.assert_allclose(model.predict(x[:3]),model.train_snapshots_[-1][:3],rtol=1e-7,atol=1e-9)
            trace=pd.DataFrame(model.trace_);E.parquet(root/'epochs.parquet',trace)
            E.save(root/'gradients.json',model.gradient_trace_)
            snapshots=SCR/'snapshots'/role/f'{asset}.npz';snapshots.parent.mkdir(parents=True,exist_ok=True)
            temp=snapshots.with_suffix('.tmp.npz')
            np.savez_compressed(temp,epoch=trace.epoch.to_numpy(),train_rows=ft,test_rows=query,train=np.stack(model.train_snapshots_),test=np.stack(model.query_snapshots_))
            temp.replace(snapshots)
            # Preserve real final factors and loss history, without unused copies
            # or moment buffers. Epoch predictions are kept in a separate archive.
            for name in ['_optimizer','_best_coefs','_best_intercepts','train_snapshots_','query_snapshots_']:
                model.__dict__.pop(name,None)
            destination=SCR/'models'/role/f'{asset}.joblib';destination.parent.mkdir(parents=True,exist_ok=True)
            temporary=destination.with_suffix('.tmp')
            joblib.dump(dict(estimator=Pipeline([('scale',scaler),('mlp',model)]),columns=columns),temporary,compress=3);temporary.replace(destination)
            E.parquet(root/'predictions.parquet',pd.DataFrame(dict(row=query,prediction=prediction)))
            E.save(marker,dict(asset=asset,role=role,n_final=len(ft),n_query=len(query),n_iter=int(model.n_iter_),
              settings=options,head_gain=model.head_gain,training_target_mean=model.initial_training_mean_,
              initial_prediction_mean=float(trace.iloc[0].train_prediction_mean),initial_prediction_std=float(trace.iloc[0].train_prediction_std),
              final_train_mse=float(trace.iloc[-1].train_mse),final_test_mse=float(trace.iloc[-1].query_mse),
              source_checkpoint_hash=entry['checkpoint_hash'],model_path=str(destination),snapshot_path=str(snapshots),seconds=time.time()-started))
        except Exception as error:
            E.save(root/'FAILED.json',dict(error=str(error),traceback=traceback.format_exc(),time=time.time()));raise
        finished+=1
        E.save(ROOT/'progress'/f'{role}_s{shard}.json',dict(completed=finished,expected=len(mine),latest_asset=asset,seconds=time.time()-started,time=time.time()))
        print('DONE',role,asset,model.n_iter_,time.time()-started,flush=True)
    E.save(ROOT/'shards'/f'{role}_{shard}.json',dict(complete=True,assets=finished,time=time.time()))


def supervise():
    def interrupt(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    prepare();file=ROOT/'supervisor.json'
    state=json.loads(file.read_text()) if file.exists() else dict(attempts={},owned={})
    try:
        while not (ROOT/'COMPLETE.json').exists():
            try:
                probes=B.placement_probes();snapshots=manager.status(names=[h.name for h in probes],timeout=5);active,_=E.unit_states(snapshots)
                jobs=[]
                for role in ['best','worst']:
                    for shard in range(SHARDS):
                        if (ROOT/'shards'/f'{role}_{shard}.json').exists():continue
                        name=f'e238_{role}_s{shard}';unit='nmr-'+name
                        if unit in active:continue
                        if state['owned'].get(unit) not in snapshots and unit in state['owned']:continue
                        if state['attempts'].get(name,0)>=3:raise RuntimeError('Three failed attempts: '+name)
                        jobs.append(budget.Job(name,f'{B.PY} -u experiments/e238_bounded_mlp.py fit --role {role} --shard {shard}',cores=4,ram_gb=24))
                if all((ROOT/'shards'/f'{r}_{s}.json').exists() for r in ['best','worst'] for s in range(SHARDS)):
                    from src.analysis.e238_bounded_report import report
                    report(ROOT,SCR,plan=json.loads((ROOT/'plan.json').read_text()))
                    E.save(ROOT/'COMPLETE.json',dict(status='complete',new_portfolios=2,asset_fits=360,time=time.time()));break
                placements,waiting=budget.distribute(jobs,probes,share=.30)
                # Reserve this study's declared RAM across successive cycles.
                reserved={h:sum(8 if 'e238_bounded_supervisor' in r['unit'] else 24 for r in rs if 'e238_' in r['unit'] and r['state'].startswith('active')) for h,rs in snapshots.items()}
                for placement in placements:
                    host=next(h for h in probes if h.name==placement.host)
                    if reserved.get(host.name,0)+placement.job.ram_gb>budget.ram_cap_gb(host,.30):continue
                    subprocess.run(['ssh','-o','BatchMode=yes',placement.host,'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user reset-failed '+placement.unit],capture_output=True,timeout=15)
                    ok,message=manager.launch(placement);print('LAUNCH',ok,message,flush=True)
                    if ok:
                        state['owned'][placement.unit]=placement.host;state['attempts'][placement.job.name]=state['attempts'].get(placement.job.name,0)+1
                        reserved[host.name]=reserved.get(host.name,0)+placement.job.ram_gb;E.save(file,state)
                E.save(ROOT/'status.json',dict(stage='fitting',completed_assets=len(list((ROOT/'fits').glob('*/assets/*/COMPLETE.json'))),expected_assets=360,
                  waiting=[j.name for j,_ in waiting],time=time.time()))
                time.sleep(30)
            except (OSError,subprocess.TimeoutExpired) as error:
                print('TRANSIENT',repr(error),flush=True);time.sleep(30)
    except Exception as error:
        E.save(ROOT/'FAILED.json',dict(error=str(error),traceback=traceback.format_exc(),time=time.time()));raise
    finally:
        for host in set(state['owned'].values()):
            manager.stop(host,[u for u,h in state['owned'].items() if h==host],timeout=20)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['supervise','fit']);parser.add_argument('--role',choices=['best','worst']);parser.add_argument('--shard',type=int)
    args=parser.parse_args()
    if args.command=='fit':fit(args.role,args.shard)
    else:supervise()
