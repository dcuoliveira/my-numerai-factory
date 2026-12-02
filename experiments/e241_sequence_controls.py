"""E241: matched-scaler, L=1 and frozen-MLP residual controls for E239."""
import argparse,json,os,shutil,socket,subprocess,sys,time,traceback,signal
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO),str(REPO/'experiments')]
from experiments import e239_asset_seq_sigmoid as M
from experiments import e218_asset_ktz_states as B
from src.analysis import sequence_sigmoid_controls as S
from src.analysis.asset_ktz_states import wrapper
from src.cluster import budget,manager
E=B.E
ROOT=REPO/'results/reports/crypto/e241_sequence_controls'
SCR=Path('/scratch/danielco/e241_sequence_controls')
IDS=['c00','c02','c04'];VARIANTS=['scaled_seq','scaled_l1','mlp_residual'];FAMILIES=['lstm','transformer']
TRIALS=20;MAX_EPOCHS=150;WORKERS=3


def pin(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        try:os.link(source,dest)
        except OSError:shutil.copy2(source,dest)
    assert source.stat().st_size==dest.stat().st_size


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);SCR.mkdir(parents=True,exist_ok=True)
    if (ROOT/'PREPARED.json').exists():return
    E.save(ROOT/'status.json',dict(stage='pinning_inputs',time=time.time()))
    shutil.copy2(B.ROOT/'panel.parquet',ROOT/'panel.parquet')
    shutil.copy2(M.E236/'common_keys.parquet',ROOT/'common_keys.parquet')
    plan={};p=M.panel()
    for c in M.plan():
        cid=c['id']
        if cid not in IDS:continue
        for family in FAMILIES:
            assert (M.ROOT/'fits'/f'{cid}_{family}'/'COMPLETE.json').exists(),(cid,family)
        phases={}
        for phase in ['selection','final']:
            source=B.SCR/'inputs'/cid/f'{phase}.npy';dest=SCR/'inputs'/cid/f'{phase}.npy';pin(source,dest)
            phases[phase]=dict(path=str(dest),sha256=E.sha(dest))
        _,units=M.asset_units(c);assert len(units)==180
        assets={}
        for asset,rows in units.items():
            source_record=B.ROOT/'fits'/f'{cid}_mlp_ktz/assets/{asset}.json'
            old=json.loads(source_record.read_text());assert np.array_equal(rows['ft'],old['final_rows'])
            if cid in ['c00','c02']:
                role='worst' if cid=='c00' else 'best'
                source_root=REPO/'results/reports/crypto/e238_bounded_mlp'
                final_record=json.loads((source_root/'fits'/role/'assets'/asset/'COMPLETE.json').read_text())
            else:
                source_root=REPO/'results/reports/crypto/e240_remaining_sigmoid_mlp'
                final_record=json.loads((source_root/'fits'/cid/'assets'/asset/'COMPLETE.json').read_text())
            source=Path(final_record['model_path']);dest=SCR/'baseline_sources'/cid/f'{asset}.joblib';pin(source,dest)
            assets[asset]=dict(rows={k:v.tolist() for k,v in rows.items()},settings=old['selected']['parameters'],
                baseline_path=str(dest),baseline_source=str(source),source_record_sha256=E.sha(source_record))
        plan[cid]=dict(config=c,phases=phases,assets=assets)
        E.save(ROOT/'plan.json',plan);E.save(ROOT/'status.json',dict(stage='pinning_inputs',pinned_configs=list(plan),time=time.time()))
    assert len(plan)==3
    E.save(ROOT/'PREPARED.json',dict(experiment='E241',panel_sha256=E.sha(ROOT/'panel.parquet'),common_keys_sha256=E.sha(ROOT/'common_keys.parquet'),
        code_sha256=E.sha(REPO/'src/analysis/sequence_sigmoid_controls.py'),runner_sha256=E.sha(Path(__file__)),source_engine_sha256=E.sha(Path(M.__file__)),
        configs=IDS,variants=VARIANTS,portfolios=18,asset_fits=3240,selection_baselines=540,trials=TRIALS,max_epochs=MAX_EPOCHS,
        defaults='Existing H standardizations/design C preserved; extra scaler uses own eligible fit rows, never validation/query rows',
        residual='Frozen per-asset sigmoid MLP logit plus zero-initialized sequence correction. Selection MLP fit on selection train only; final MLP reused from E238/E240.',
        stopping='Same E239 validation-MSE/patience15 and best-epoch refit; residual includes zero-epoch baseline candidate. No forced minimum epochs.',
        conditions=['Post-hoc study on the existing historical holdout, no new-holdout or live claim','Input filtering/scaling treatment includes the MLP nonconstant-column mask','Frozen final MLP uses final-fit labels only; never applied to validation selection'],time=time.time()))


def cache_asset(cid,asset,entry,phi,p,heartbeat):
    root=SCR/'baselines'/cid/asset;marker=root/'COMPLETE.json'
    if marker.exists():
        info=json.loads(marker.read_text())
        assert info['source_sha256']==E.sha(entry['baseline_path'])
        return {phase:joblib.load(root/f'{phase}.joblib') for phase in ['selection','final']},info
    root.mkdir(parents=True,exist_ok=True);rows={k:np.asarray(v,int) for k,v in entry['rows'].items()}
    options=wrapper('mlp_ktz').ModelClass.steps[-1][1].get_params()
    options.update({k.removeprefix('mlp__'):v for k,v in entry['settings'].items()})
    print('BASELINE',cid,asset,flush=True)
    sel=S.selection_baseline(phi['selection'],p.step.iloc[rows['tr']].to_numpy(),p.loc[rows['tr'],E.TARGET].to_numpy(),options)
    heartbeat()
    source=joblib.load(entry['baseline_path']);pipe=source['estimator'];coef,bias=S.affine(pipe.steps[-1][1])
    final=dict(columns=source['columns'],scaler=pipe.steps[0][1],coef=coef,bias=bias)
    phases={'selection':sel,'final':final}
    for phase,state in phases.items():
        state['logits']=S.logits(phi[phase],state)
        tmp=root/f'{phase}.tmp';joblib.dump(state,tmp,compress=3);tmp.replace(root/f'{phase}.joblib');heartbeat()
    # Verify the exact frozen final baseline against stored common-sample forecasts.
    ref=pd.read_csv(M.E236/'all_model_window_rows.csv').set_index('tag')
    assert f'{cid}_mlp_sigmoid' in ref.index
    source_root=REPO/'results/reports/crypto'/('e240_remaining_sigmoid_mlp' if cid=='c04' else 'e238_bounded_mlp')
    source_tag='c04_mlp_sigmoid' if cid=='c04' else ('worst_mlp_sigmoid' if cid=='c00' else 'best_mlp_sigmoid')
    expected=pd.read_parquet(source_root/'fits'/source_tag/'predictions.parquet').set_index('row').prediction
    te=rows['te'];wanted=expected.reindex(te).to_numpy();mask=np.isfinite(wanted)
    got=expit(final['logits'][p.step.iloc[te].to_numpy()])
    assert mask.sum()>0
    np.testing.assert_allclose(got[mask],wanted[mask],rtol=1e-7,atol=1e-9)
    assert p.loc[rows['tr'],'train'].all() and p.loc[rows['va'],'validation'].all() and p.loc[rows['ft'],'final_fit'].all()
    assert p.loc[rows['tr'],'date'].max()+pd.Timedelta(days=35)<=p.loc[rows['va'],'date'].min()
    assert p.loc[rows['ft'],'date'].max()+pd.Timedelta(days=35)<=p.loc[te,'date'].min()
    info=dict(source_sha256=E.sha(entry['baseline_path']),source_replay_max_error=float(np.max(np.abs(got[mask]-wanted[mask]))),
        selection_fit_rows=len(rows['tr']),final_fit_rows=len(rows['ft']),selection_epochs=sel['n_iter'],selection_settings=options,time=time.time())
    E.save(marker,info);return phases,info


def _fit_one(cid,asset,family,variant,c,phases,entry,p,amp,heartbeat,cache_info):
    import torch
    root=ROOT/'fits'/f'{cid}_{family}_{variant}'/'assets';root.mkdir(parents=True,exist_ok=True)
    marker=root/f'{asset}.json'
    if marker.exists():return
    started=time.time();rows={k:np.asarray(v,int) for k,v in entry['rows'].items()};step=p.step.to_numpy();y=p[E.TARGET].to_numpy()
    residual=variant=='mlp_residual'
    selection=S.Inputs(c['selection'],phases['selection']['logits'],phases['selection'])
    trials=M.sample_trials(cid,family,asset,TRIALS);records=[]
    for trial_index,hp in enumerate(trials):
        if variant=='scaled_l1':hp=dict(hp,seq_len=1)
        try:
            net,info=S.train(family,selection,hp,step[rows['tr']],y[rows['tr']],MAX_EPOCHS,
                val=(step[rows['va']],y[rows['va']]),residual=residual,amp=amp,heartbeat=heartbeat)
            records.append(dict(hp=hp,**info));del net
            print('TRIAL',cid,asset,family,variant,trial_index+1,'best_epoch',info['best_epoch'],flush=True)
            E.save(ROOT/'progress'/f'{cid}_{asset}_{family}_{variant}.json',dict(stage='selecting',completed_trials=trial_index+1,expected_trials=TRIALS,best_val_mse=min(r['best_val_mse'] for r in records if 'error' not in r),time=time.time()))
        except (FloatingPointError,RuntimeError) as error:
            if 'out of memory' in str(error).lower():raise
            records.append(dict(hp=hp,error=str(error)))
    ok=[r for r in records if 'error' not in r and np.isfinite(r['best_val_mse']) and (r['best_epoch']>0 or residual)]
    if not ok:raise RuntimeError('No finite selected trial')
    chosen=min(ok,key=lambda r:r['best_val_mse']);del selection
    final=S.Inputs(c['final'],phases['final']['logits'],phases['final'])
    net,refit=S.train(family,final,chosen['hp'],step[rows['ft']],y[rows['ft']],chosen['best_epoch'],residual=residual,amp=amp,heartbeat=heartbeat)
    prediction=S.predict(net,final,step[rows['te']],chosen['hp'],residual,amp)
    fit_prediction=S.predict(net,final,step[rows['ft']],chosen['hp'],residual,amp)
    assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
    if residual and chosen['best_epoch']==0:
        np.testing.assert_allclose(prediction,expit(phases['final']['logits'][step[rows['te']]]),rtol=0,atol=1e-12)
    # Save actual final weights and stopping diagnostics for the requested follow-up.
    checkpoint=SCR/'models'/f'{cid}_{family}_{variant}'/f'{asset}.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True)
    tmp=checkpoint.with_suffix('.tmp')
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in net.state_dict().items()},hp=chosen['hp'],family=family,variant=variant,
        width=final.width,baseline_cache=str(SCR/'baselines'/cid/asset),baseline_source_sha256=cache_info['source_sha256']),tmp);tmp.replace(checkpoint)
    E.parquet(root/f'{asset}.parquet',pd.DataFrame(dict(row=rows['te'],prediction=prediction)))
    record=dict(asset=asset,config=cid,family=family,variant=variant,selected=chosen['hp'],selected_val_mse=chosen['best_val_mse'],
        refit_epochs=chosen['best_epoch'],refit_optimizer_updates=refit['optimizer_updates'],refit_train_mse=refit['train_mse'],
        refit_gradient_median=refit['gradient_median'],final_fit_mse=float(np.mean((fit_prediction-y[rows['ft']])**2)),
        test_pred_std=float(np.std(prediction)),parameters=sum(t.numel() for t in net.parameters()),rows={k:len(v) for k,v in rows.items()},
        trials=records,model_path=str(checkpoint),baseline_replay_max_error=cache_info['source_replay_max_error'],
        precision='fp16-autocast' if amp else 'fp32',host=socket.gethostname(),seconds=time.time()-started,time=time.time())
    E.save(marker,record);print('DONE',cid,asset,family,variant,'epochs',chosen['best_epoch'],flush=True)
    del net,final


def fit_one(cid,asset,family,variant,c,phases,entry,p,amp,heartbeat,cache_info):
    """E244: deterministically retry numerical AMP failures in FP32 only."""
    try:
        return _fit_one(cid,asset,family,variant,c,phases,entry,p,amp,heartbeat,cache_info)
    except (FloatingPointError,RuntimeError,AssertionError) as error:
        numeric=isinstance(error,(FloatingPointError,AssertionError)) or 'No finite selected trial' in str(error)
        if not amp or not numeric:raise
        E.save(ROOT/'precision_retries'/f'{cid}_{asset}_{family}_{variant}.json',dict(study='E244',error=str(error),action='full FP32 selection/refit/prediction retry',time=time.time()))
        _fit_one(cid,asset,family,variant,c,phases,entry,p,False,heartbeat,cache_info)
        marker=ROOT/'fits'/f'{cid}_{family}_{variant}'/'assets'/f'{asset}.json'
        record=json.loads(marker.read_text());record.update(recovery_study='E244_auto',original_amp_failure=str(error))
        E.save(marker,record)


def worker(offset):
    import torch
    prepared=json.loads((ROOT/'PREPARED.json').read_text())
    assert prepared['code_sha256']==E.sha(REPO/'src/analysis/sequence_sigmoid_controls.py')
    assert prepared['panel_sha256']==E.sha(ROOT/'panel.parquet')
    assert prepared['source_engine_sha256']==E.sha(Path(M.__file__))
    torch.set_num_threads(int(os.getenv('NMR_SLOT_CORES','2')))
    assert torch.cuda.is_available()
    device=torch.device('cuda');amp=torch.cuda.get_device_capability(0)[0]>=7
    torch.backends.cudnn.benchmark=False
    p=pd.read_parquet(ROOT/'panel.parquet');plan=json.loads((ROOT/'plan.json').read_text())
    ids=IDS[offset%3:]+IDS[:offset%3]
    with threadpool_limits(limits=int(os.getenv('NMR_SLOT_CORES','2'))):
        for cid in ids:
            spec=plan[cid];phi={k:np.load(v['path'],mmap_mode='r') for k,v in spec['phases'].items()}
            for phase,info in spec['phases'].items():assert E.sha(info['path'])==info['sha256']
            c=None
            for asset,entry in spec['assets'].items():
                markers=[ROOT/'fits'/f'{cid}_{f}_{v}'/'assets'/f'{asset}.json' for f in FAMILIES for v in VARIANTS]
                if all(m.exists() for m in markers):continue
                lock=SCR/'locks'/cid/f'{asset}.lock'
                if not M.claim(lock):continue
                heartbeat=lambda:os.utime(lock,None)
                try:
                    if c is None:
                        c={}
                        for phase,array in phi.items():
                            tensor=torch.zeros((40+len(array),array.shape[1]),dtype=torch.float32,device=device)
                            for start in range(0,len(array),64):
                                block=np.array(array[start:start+64],np.float32)
                                assert np.isfinite(block).all()
                                tensor[40+start:40+start+len(block)]=torch.from_numpy(block).to(device)
                            c[phase]=tensor
                    phases,info=cache_asset(cid,asset,entry,phi,p,heartbeat)
                    for family in FAMILIES:
                        for variant in VARIANTS:fit_one(cid,asset,family,variant,c,phases,entry,p,amp,heartbeat,info)
                    E.save(ROOT/'progress'/f'w{offset}.json',dict(config=cid,latest_asset=asset,time=time.time()))
                except Exception as error:
                    E.save(ROOT/'failures'/cid/f'{asset}.json',dict(error=str(error),traceback=traceback.format_exc(),host=socket.gethostname(),time=time.time()))
                    print('FAILED',cid,asset,repr(error),flush=True)
                finally:lock.unlink(missing_ok=True)
            del c,phi;torch.cuda.empty_cache()


def assemble():
    plan=json.loads((ROOT/'plan.json').read_text());p=pd.read_parquet(ROOT/'panel.parquet');complete=0
    for cid in IDS:
        for family in FAMILIES:
            for variant in VARIANTS:
                tag=f'{cid}_{family}_{variant}';root=ROOT/'fits'/tag
                if (root/'COMPLETE.json').exists():complete+=1;continue
                if not all((root/'assets'/f'{a}.json').exists() for a in plan[cid]['assets']):continue
                frames=[pd.read_parquet(root/'assets'/f'{a}.parquet') for a in plan[cid]['assets']]
                raw=pd.concat(frames,ignore_index=True);assert raw.row.is_unique
                out=p.loc[p.test,['row','ucid','symbol','date',E.TARGET,'meta_model']].copy()
                out['prediction']=out.row.map(raw.set_index('row').prediction)
                E.parquet(root/'predictions.parquet',out)
                E.save(root/'COMPLETE.json',dict(task=dict(tag=tag,model=f'{family}_{variant}'),assets=180,time=time.time()));complete+=1
    return complete


def unclaimed_assets():
    """Incomplete (config, asset) pairs with no live lock; stale locks count as free."""
    plan=json.loads((ROOT/'plan.json').read_text());out=[]
    for cid in IDS:
        for asset in plan[cid]['assets']:
            if all((ROOT/'fits'/f'{cid}_{f}_{v}'/'assets'/f'{asset}.json').exists() for f in FAMILIES for v in VARIANTS):continue
            lock=SCR/'locks'/cid/f'{asset}.lock'
            try:
                if time.time()-lock.stat().st_mtime<=M.STALE_SECONDS:continue
            except FileNotFoundError:pass
            out.append((cid,asset))
    return out


def supervise():
    def interrupt(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    prepare();state_file=ROOT/'supervisor.json'
    state=json.loads(state_file.read_text()) if state_file.exists() else dict(owned={},attempts={})
    try:
        while not (ROOT/'COMPLETE.json').exists():
            try:
                n=assemble();probes=B.placement_probes();ss=manager.status(names=[h.name for h in probes],timeout=5);active,_=E.unit_states(ss)
                jobs=[]
                if n==18:
                    probes=[h for h in probes if h.name=='deepfive'];name='e241_report'
                    if 'nmr-'+name not in active:jobs=[budget.Job(name,f'{B.PY} -u experiments/e241_sequence_controls.py report',cores=1,ram_gb=8)]
                else:
                    from dataclasses import replace
                    busy={host for unit,host in state['owned'].items() if unit in active and '_w' in unit}
                    probes=[replace(h,busy_gpus=tuple(range(h.gpus))) if h.name in busy else h for h in probes]
                    # Resume fix (2026-12-02): a worker that exits 0 because every remaining
                    # asset is claimed by another worker is not a failure. Launch only as many
                    # workers as there are unclaimed incomplete assets, and count only failed
                    # exits toward the retry cap.
                    _,failed=E.unit_states(ss);free=len(unclaimed_assets())
                    for offset in range(WORKERS):
                        name=f'e241_w{offset}';unit='nmr-'+name
                        if unit in active:continue
                        if unit in state['owned'] and state['owned'][unit] not in ss:continue
                        if unit not in failed:state['attempts'][name]=0
                        if free<=0:continue
                        free-=1
                        if state['attempts'].get(name,0)>=3:raise RuntimeError('Three worker attempts exhausted: '+name)
                        jobs.append(budget.Job(name,f'{B.PY} -u experiments/e241_sequence_controls.py worker --offset {offset}',cores=2,ram_gb=32,gpus=1))
                placements,waiting=budget.distribute(jobs,probes,share=.30,gpu_slots=1)
                for placement in placements:
                    if state['attempts'].get(placement.job.name,0)>=3:raise RuntimeError('Three attempts exhausted: '+placement.job.name)
                    subprocess.run(['ssh','-o','BatchMode=yes',placement.host,'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user reset-failed '+placement.unit],capture_output=True,timeout=15)
                    ok,message=manager.launch(placement);print('LAUNCH',ok,message,flush=True)
                    if ok:
                        state['owned'][placement.unit]=placement.host;state['attempts'][placement.job.name]=state['attempts'].get(placement.job.name,0)+1
                        E.save(state_file,state)
                E.save(ROOT/'status.json',dict(stage='reporting' if n==18 else 'training',completed_portfolios=n,expected_portfolios=18,
                    completed_asset_fits=len(list((ROOT/'fits').glob('*/assets/*.json'))),expected_asset_fits=3240,waiting=[j.name for j,_ in waiting],time=time.time()))
            except (OSError,subprocess.TimeoutExpired) as error:print('TRANSIENT',repr(error),flush=True)
            time.sleep(30)
    except Exception as error:
        E.save(ROOT/'FAILED.json',dict(error=str(error),traceback=traceback.format_exc(),time=time.time()));raise
    finally:
        for host in set(state['owned'].values()):manager.stop(host,[u for u,h in state['owned'].items() if h==host],timeout=20)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','worker','supervise','report','assemble']);ap.add_argument('--offset',type=int,default=0)
    args=ap.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='worker':worker(args.offset)
    elif args.command=='supervise':supervise()
    elif args.command=='assemble':print(assemble())
    else:
        from experiments.e241_sequence_report import report
        report()
