"""E242: ci-proto frozen target-row states, six H standards and three asset heads."""
import os,sys,json,time,shutil,subprocess,socket,traceback
from pathlib import Path
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO),str(REPO/'experiments')]
from experiments import e218_asset_ktz_states as B
from src.analysis import tsfm_momentum_study as N
from src.analysis import asset_ktz_states as K
from src.cluster import budget,manager
E=B.E
ROOT=REPO/'results/reports/crypto/e242_ciproto';SCR=Path('/scratch/danielco/e242_ciproto')
UPSTREAM='38c95a97fac6110f718aebf6c20faa464f9109c8'
PY=str(SCR/'venv/bin/python');NORMS=N.NORMS;FAMILIES=['ridge','lgbm_ktz','mlp_sigmoid']


def prepare():
 ROOT.mkdir(parents=True,exist_ok=True);SCR.mkdir(parents=True,exist_ok=True)
 if (ROOT/'READY.json').exists():return
 E.save(ROOT/'status.json',dict(stage='environment_and_checkpoint',time=time.time()))
 if not Path(PY).exists():subprocess.run([B.PY,'-m','venv','--system-site-packages',str(SCR/'venv')],check=True)
 subprocess.run([PY,'-m','pip','install','--no-deps',str(SCR/'upstream')],check=True)
 from huggingface_hub import HfApi,hf_hub_download
 revision=HfApi().model_info('ContinuousIntelligence/ci-proto').sha
 for name in ['model.ckpt','tta.json','config.json','LICENCE']:
  hf_hub_download('ContinuousIntelligence/ci-proto',name,revision=revision,local_dir=SCR/'checkpoint')
 shutil.copy2(B.SOURCE/'panel.parquet',ROOT/'panel.parquet')
 shutil.copy2(REPO/'results/reports/crypto/e239_asset_seq_sigmoid/E239_LSTM_Transformer_sigmoid.pdf',ROOT/'E239_before_ciproto.pdf')
 old=json.loads((B.SOURCE/'PREPARED.json').read_text());old.update(experiment='E242',panel_hash=E.sha(ROOT/'panel.parquet'))
 E.save(ROOT/'PREPARED.json',old)
 shutil.copy2(B.SOURCE_SCR/'common_rows.npy',SCR/'common_rows.npy')
 E.save(ROOT/'plan.json',dict(norms=NORMS,heads=FAMILIES,window=126,design='C',context=256,label_wall=35,
  upstream_revision=UPSTREAM,checkpoint_revision=revision,checkpoint_sha256=E.sha(SCR/'checkpoint/model.ckpt'),
  readout='Target row, last temporal patch after stack_out_norm, before forecast projection. Native observed-value normalization; no forecast TTA.',
  pretraining='Checkpoint postdates evaluation period; historical/pretraining-overlap limitation, no pristine holdout claim'))
 E.save(ROOT/'READY.json',dict(ready=True,python=PY,time=time.time()))


class Extractor:
 def __init__(self,device):
  import torch,continuousintelligence as ci
  self.torch=torch;self.device=device
  self.model=ci.load_model(str(SCR/'checkpoint'),device=device)._model.eval()
  for p in self.model.parameters():p.requires_grad_(False)
  self.dim=int(self.model.config.embedding_dim);self.captured=None
  self.model.stack_out_norm.register_forward_hook(lambda mod,args,out:setattr(self,'captured',out.detach()))
 def states(self,y,x,f,horizon,dates):
  t=self.torch;batch=len(y);channels=1+x.shape[1]
  past=np.concatenate([y[:,None,:],x],axis=1)
  future=np.concatenate([np.full((batch,1,horizon),np.nan,np.float32),f],axis=1)
  values=t.as_tensor(np.concatenate([past,future],axis=2).reshape(batch*channels,-1),device=self.device)
  targets=t.arange(len(values),device=self.device)%channels==0
  with t.inference_mode():
   self.model(dict(x=values,group_vector=t.arange(batch,device=self.device).repeat_interleave(channels),target_mask=targets,
    future_covariate_mask=~targets,past_covariate_mask=t.zeros_like(targets)),future_len=horizon)
  return self.captured[t.arange(batch,device=self.device)*channels,-1].float().cpu().numpy()



def extract(device):
 from src.data_mani import e206_tsfm_embeddings as X
 X.ROOT=ROOT;X.SCR=SCR
 assert X.CTX==256
 plan=json.loads((ROOT/'plan.json').read_text());plan['context']=X.CTX;E.save(ROOT/'plan.json',plan)
 def adapter(model,device):
  ext=Extractor(device)
  return ext,dict(model='ciproto',width=ext.dim,extractor_sha256=E.sha(Path(__file__)),checkpoint=json.loads((ROOT/'plan.json').read_text()),device=device)
 X.adapter=adapter;X.run('ciproto',device)


def collect():
 p=pd.read_parquet(ROOT/'panel.parquet');directory=SCR/'embeddings/ciproto'
 expected=sum(bool(g.covered.any()) for _,g in p.groupby('ucid'))
 if len(list(directory.glob('asset_*.npz')))<expected:return False
 if not (directory/'H_rows.npy').exists():
  q=json.loads((directory/'extractor.json').read_text())['width']
  h=np.lib.format.open_memmap(directory/'H_rows.tmp.npy',mode='w+',dtype='float16',shape=(len(p),q));h[:]=np.nan
  for path in directory.glob('asset_*.npz'):
   z=np.load(path);h[z['rows']]=z['states']
  h.flush();del h;(directory/'H_rows.tmp.npy').replace(directory/'H_rows.npy')
  np.save(directory/'valid_rows.npy',np.isfinite(np.load(directory/'H_rows.npy',mmap_mode='r')).all(1))
 return True


def build(norm):
 p=pd.read_parquet(ROOT/'panel.parquet');h=np.load(SCR/'embeddings/ciproto/H_rows.npy',mmap_mode='r');valid=np.isfinite(h).all(1)&p.covered.to_numpy()
 common=np.load(SCR/'common_rows.npy');vocab=json.loads((B.ROOT/'plan.json').read_text())[0]['vocabulary']
 for phase in ['selection','final']:
  dest=SCR/'inputs'/norm;dest.mkdir(parents=True,exist_ok=True)
  fit=common&p['train' if phase=='selection' else 'final_fit'].to_numpy()&np.isfinite(p[E.TARGET])
  z,refs=N.normalize(h,p.ucid.to_numpy(),p.date.to_numpy(),valid,fit,norm,126)
  good=np.isfinite(z).all(1);K.materialize(z,p.ucid.to_numpy(),p.step.to_numpy(),good,vocab,int(p.step.max()+1),dest/f'{phase}.npy')
  np.save(dest/f'{phase}_valid.npy',good);np.savez_compressed(dest/f'{phase}_scaler.npz',**refs)
 E.save(ROOT/'inputs'/norm/'COMPLETE.json',dict(norm=norm,window=126,vocabulary=vocab))


def fit(norm,family):
 from sklearn.base import clone
 from sklearn.pipeline import Pipeline
 from src.prediction.bounded_mlp import SigmoidMLPRegressor
 from threadpoolctl import threadpool_limits
 p=pd.read_parquet(ROOT/'panel.parquet');common=np.load(SCR/'common_rows.npy');d=SCR/'inputs'/norm
 xs=np.load(d/'selection.npy',mmap_mode='r');xf=np.load(d/'final.npy',mmap_mode='r');vs=np.load(d/'selection_valid.npy');vf=np.load(d/'final_valid.npy')
 keys=pd.read_parquet(REPO/'results/reports/crypto/e236_e218_completed_heads/common_keys.parquet').row
 tag=f'ciproto_{norm}_{family}';root=ROOT/'fits'/tag
 outputs=[]
 for asset,idx in p.groupby('ucid',sort=True).indices.items():
  idx=np.asarray(idx);tr=idx[common[idx]&p.train.to_numpy()[idx]&vs[idx]];va=idx[common[idx]&p.validation.to_numpy()[idx]&vs[idx]]
  ft=idx[common[idx]&p.final_fit.to_numpy()[idx]&vf[idx]];te=idx[p.row.iloc[idx].isin(keys).to_numpy()&vf[idx]]
  if len(tr)<60 or len(va)<20 or not len(te):continue
  marker=root/'assets'/f'{asset}.json';predpath=marker.with_suffix('.parquet')
  if marker.exists():outputs.append(pd.read_parquet(predpath));continue
  with threadpool_limits(limits=int(os.getenv('NMR_SLOT_CORES','4'))):
   if family=='ridge':
    preds,params=N.dual_ridge(xs[p.step.iloc[tr]].astype(float)@xs[p.step.iloc[tr]].astype(float).T,xs[p.step.iloc[va]].astype(float)@xs[p.step.iloc[tr]].astype(float).T,p.loc[tr,E.TARGET].to_numpy(),N.ALPHAS)
    j=int(np.argmin(np.mean((preds-p.loc[va,E.TARGET].to_numpy()[:,None])**2,axis=0)));alpha=float(N.ALPHAS[j])
    train=xf[p.step.iloc[ft]].astype(float);query=xf[p.step.iloc[te]].astype(float)
    pred,_=N.dual_ridge(train@train.T,query@train.T,p.loc[ft,E.TARGET].to_numpy(),[alpha]);prediction=pred[:,0];record=dict(alpha=alpha)
   else:
    candidates=K.candidates('mlp_ktz' if family=='mlp_sigmoid' else family)
    original=K.wrapper
    def wrapped(name,cores=1):
     w=original('mlp_ktz' if name=='mlp_sigmoid' else name,cores)
     if name=='mlp_sigmoid':
      steps=list(w.ModelClass.steps);steps[-1]=(steps[-1][0],SigmoidMLPRegressor(**steps[-1][1].get_params()));w.ModelClass=Pipeline(steps)
     return w
    K.wrapper=wrapped
    try:
     prediction,record=K.fit_asset(family,candidates,xs[p.step.iloc[tr]],p.loc[tr,E.TARGET].to_numpy(),xs[p.step.iloc[va]],p.loc[va,E.TARGET].to_numpy(),xf[p.step.iloc[ft]],p.loc[ft,E.TARGET].to_numpy(),xf[p.step.iloc[te]],int(os.getenv('NMR_SLOT_CORES','4')),SCR/'models'/tag/f'{asset}.joblib')
    finally:K.wrapper=original
  assert np.isfinite(prediction).all()
  frame=pd.DataFrame(dict(row=p.row.iloc[te].to_numpy(),prediction=prediction));E.parquet(predpath,frame);E.save(marker,record);outputs.append(frame)
  print('ASSET',tag,asset,flush=True)
 out=pd.concat(outputs);assert out.row.is_unique and set(out.row)==set(keys),'Coverage must match the original sample exactly'
 E.parquet(root/'predictions.parquet',out);E.save(root/'COMPLETE.json',dict(task=dict(tag=tag,model=family),assets=len(outputs)))


def report():
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.backends.backend_pdf import PdfPages
 from src.analysis.e218_ktz_report import metrics
 from src.analysis.asset_momentum import route_slots
 reference=REPO/'results/reports/crypto/e239_asset_seq_sigmoid/E239_LSTM_Transformer_sigmoid.pdf'
 keys=pd.read_parquet(REPO/'results/reports/crypto/e236_e218_completed_heads/common_keys.parquet').sort_values(['date','ucid']).reset_index(drop=True)
 streams=[];columns=[]
 for norm in NORMS:
  for family in FAMILIES:
   tag=f'ciproto_{norm}_{family}';df=pd.read_parquet(ROOT/'fits'/tag/'predictions.parquet');columns.append(df.set_index('row').prediction.reindex(keys.row).to_numpy());streams.append(dict(tag=tag,model='ciproto',learner=family,standardization=norm,design='C'))
 raw=np.column_stack(columns);assert np.isfinite(raw).all();scores=[];dates=[];mses=[];ics=[]
 for date,idx in keys.groupby('date',sort=True).indices.items():
  c,m=E.matrix_scores(raw[idx],keys.loc[idx,E.TARGET].to_numpy(),keys.loc[idx,'meta_model'].to_numpy());scores.append(np.column_stack([c,m]));dates.append(date)
  from scipy.stats import rankdata
  y=keys.loc[idx,E.TARGET].to_numpy();ry=rankdata(y).astype(float);ry-=ry.mean();rx=rankdata(raw[idx],axis=0).astype(float);rx-=rx.mean(0)
  denom=np.sqrt((ry@ry)*np.sum(rx*rx,axis=0));ics.append(np.divide(ry@rx,denom,out=np.full(18,np.nan),where=denom>0));mses.append(np.mean((raw[idx]-y[:,None])**2,axis=0))
 scores=np.stack(scores);pay=.1*scores[:,:,0]+scores[:,:,1]
 table=pd.DataFrame(streams).assign(score_dates=len(dates),rank_ic=np.mean(ics,axis=0),mse=np.mean(mses,axis=0),**metrics(scores)).sort_values('payout',ascending=False);table.to_csv(ROOT/'all_model_window_rows.csv',index=False)
 # Explicit full-universe ranks for uncovered assets are kept separately.
 base=pd.read_parquet(B.SOURCE/'momentum_baseline.parquet').sort_values(['date','ucid']).reset_index(drop=True)
 full=np.column_stack([pd.Series(columns[j],index=keys.row).reindex(base.row).to_numpy() for j in range(18)]);routed=np.empty_like(full)
 for _,idx in base.groupby('date').indices.items():
  for j in range(18):routed[idx,j]=route_slots(base.baseline_rank.to_numpy()[idx],full[idx,j])
 assert np.isfinite(routed).all();np.savez_compressed(SCR/'forecasts.npz',row=base.row.to_numpy(),raw=full,routed=routed)
 with PdfPages(ROOT/'E242_ciproto.pdf') as pdf:
  for family in [None]+FAMILIES:
   frame=table if family is None else table[table.learner.eq(family)]
   fig,ax=plt.subplots(figsize=(16,11));ax.axis('off');ax.set_title('E242 — ci-proto design C; descending payout'+('' if family is None else ' / '+family))
   cols=['learner','standardization','corr','mmc','payout','sharpe.p','maxdd.p'];cells=[[str(r[k]) if k in cols[:2] else f'{r[k]:.6f}' for k in cols] for _,r in frame.iterrows()]
   t=ax.table(cellText=cells,colLabels=cols,loc='center');t.auto_set_font_size(False);t.set_fontsize(10);t.scale(1,1.7)
   fig.text(.05,.05,'Same 40,652 keys and 297 dates; momentum3 inputs, target20. Payout = 0.1 CORR + historical-meta proxy MMC.\nPost-hoc historical comparison; pretrained checkpoint may overlap historical evaluation. Rolling window126; no query-label selection.',fontsize=9);pdf.savefig(fig);plt.close(fig)
  fig,ax=plt.subplots(figsize=(16,11))
  for j,s in enumerate(streams):ax.plot(dates,pay[:,j].cumsum(),label=s['tag'])
  old=pd.read_csv(REPO/'results/reports/crypto/e236_e218_completed_heads/daily_payout.csv',index_col=0,parse_dates=True).reindex(pd.DatetimeIndex(dates))
  assert not old[['c01_ridge','c05_lgbm_ktz','c03_mlp_sigmoid']].isna().any().any()
  for tag in ['c01_ridge','c05_lgbm_ktz','c03_mlp_sigmoid']:ax.plot(dates,old[tag].cumsum(),label='Reference '+tag,lw=2.5,ls='--')
  ax.set(title='ci-proto versus previous Ridge / LightGBM / sigmoid MLP cumulative payout',ylabel='Cumulative payout score');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);pdf.savefig(fig);plt.close(fig)
  fig,ax=plt.subplots(figsize=(15,14));corr=np.corrcoef(pay.T);im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r');labels=[s['tag'] for s in streams];ax.set_xticks(range(18),labels,rotation=90,fontsize=7);ax.set_yticks(range(18),labels,fontsize=7);fig.colorbar(im,ax=ax);ax.set_title('Correlation of daily payouts');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
 subprocess.run(['pdfunite',str(ROOT/'E239_before_ciproto.pdf'),str(ROOT/'E242_ciproto.pdf'),str(ROOT/'E239_plus_E242_ciproto.pdf')],check=True)
 shutil.copy2(ROOT/'E239_plus_E242_ciproto.pdf',reference)
 E.save(ROOT/'audit.json',dict(outcome='PASS WITH CONDITIONS',rows=len(keys),dates=len(dates),routing_verified=True,plan=json.loads((ROOT/'plan.json').read_text()),conditions=['Historical post-hoc comparison; source chronology/pretraining overlap unresolved']))
 E.save(ROOT/'COMPLETE.json',dict(models=18,report=str(ROOT/'E239_plus_E242_ciproto.pdf'),time=time.time()))


def unclaimed_extract():
 """Covered assets with no state file and no lock younger than 30 minutes."""
 p=pd.read_parquet(ROOT/'panel.parquet');directory=SCR/'embeddings/ciproto';n=0
 for asset,g in p.groupby('ucid'):
  if not g.covered.any() or (directory/f'asset_{asset}.npz').exists():continue
  lock=directory/f'asset_{asset}.lock'
  if lock.exists() and time.time()-lock.stat().st_mtime<1800:continue
  n+=1
 return n


def supervise():
 prepare();state=dict(owned={},attempts={})
 if (ROOT/'supervisor.json').exists():state=json.loads((ROOT/'supervisor.json').read_text())
 while not (ROOT/'COMPLETE.json').exists():
  try:
   probes=B.placement_probes();snap=manager.status(names=[h.name for h in probes],timeout=5);active,_=E.unit_states(snap);jobs=[]
   ready=collect()
   if not ready:
    from dataclasses import replace
    occupied={host for unit,host in state['owned'].items() if unit in active and unit.startswith('nmr-e242_extract') and not unit.endswith('_cpu')}
    probes=[replace(h,busy_gpus=tuple(range(h.gpus))) if h.name in occupied else h for h in probes]
    jobs.append(budget.Job('e242_extract_cpu',f'{PY} -u experiments/e242_ciproto.py extract cpu',cores=4,ram_gb=12))
    for i in range(2):jobs.append(budget.Job(f'e242_extract{i}',f'{PY} -u experiments/e242_ciproto.py extract cuda',cores=2,ram_gb=12,gpus=1))
   else:
    for norm in NORMS:
     if not (ROOT/'inputs'/norm/'COMPLETE.json').exists():jobs.append(budget.Job('e242_build_'+norm,f'{B.PY} -u experiments/e242_ciproto.py build {norm}',cores=4,ram_gb=24))
     else:
      for family in FAMILIES:
       if not (ROOT/'fits'/f'ciproto_{norm}_{family}'/'COMPLETE.json').exists():jobs.append(budget.Job(f'e242_{norm}_{family}',f'{B.PY} -u experiments/e242_ciproto.py fit {norm} {family}',cores=4,ram_gb=24))
    if not jobs:
     probes=[h for h in probes if h.name=='deepfive'];jobs=[budget.Job('e242_report',f'{B.PY} -u experiments/e242_ciproto.py report',cores=1,ram_gb=8)]
   pending=[j for j in jobs if 'nmr-'+j.name not in active and not ('nmr-'+j.name in state['owned'] and state['owned']['nmr-'+j.name] not in snap)]
   # Resume fix (2026-12-02): an extractor that exits 0 because the remaining assets
   # are locked by another extractor is not a failure. Launch extractors only for
   # unclaimed assets; count only failed exits toward the retry cap.
   _,failed=E.unit_states(snap)
   for j in pending:
    if 'nmr-'+j.name not in failed:state['attempts'][j.name]=0
   if not ready:
    free=unclaimed_extract();pending=[j for j in pending if not j.name.startswith('e242_extract') or (free:=free-1)>=0]
   for j in pending:
    if state['attempts'].get(j.name,0)>=3:raise RuntimeError('Retries exhausted: '+j.name)
   placements,waiting=budget.distribute(pending,probes,share=.30,gpu_slots=2)
   for placement in placements:
    subprocess.run(['ssh','-o','BatchMode=yes',placement.host,'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user reset-failed '+placement.unit],capture_output=True,timeout=15)
    ok,message=manager.launch(placement);print('LAUNCH',ok,message,flush=True)
    if ok:state['owned'][placement.unit]=placement.host;state['attempts'][placement.job.name]=state['attempts'].get(placement.job.name,0)+1;E.save(ROOT/'supervisor.json',state)
   E.save(ROOT/'status.json',dict(stage='fitting' if ready else 'extracting',completed_assets=len(list((SCR/'embeddings/ciproto').glob('asset_*.npz'))),completed_models=len(list((ROOT/'fits').glob('*/COMPLETE.json'))),time=time.time()))
  except (OSError,subprocess.TimeoutExpired) as error:print('TRANSIENT',repr(error),flush=True)
  time.sleep(30)


if __name__=='__main__':
 command=sys.argv[1]
 if command=='supervise':supervise()
 elif command=='extract':extract(sys.argv[2])
 elif command=='build':build(sys.argv[2])
 elif command=='fit':fit(sys.argv[2],sys.argv[3])
 elif command=='report':report()
 elif command=='prepare':prepare()
