"""E243: recover failed E241 asset fits in FP32 without touching successful fits."""
import os,sys,json,time,socket,subprocess,traceback,signal
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO),str(REPO/'experiments')]
from experiments import e241_sequence_controls as R
from src.cluster import budget,manager
E=R.E
SOURCE=R.ROOT;SOURCE_SCR=R.SCR
ROOT=REPO/'results/reports/crypto/e243_e241_recovery';SCR=Path('/scratch/danielco/e243_e241_recovery')
HOST='deepfour';OLD_UNIT='nmr-e241_w0'
STUDY='E243';PREFIX='e243';RUNNER='experiments/e243_e241_recovery.py'


def prepare():
 ROOT.mkdir(parents=True,exist_ok=True);SCR.mkdir(parents=True,exist_ok=True)
 if (ROOT/'plan.json').exists():return
 groups=[];tasks=[]
 for path in sorted((SOURCE/'failures').glob('*/*.json')):
  cid,asset=path.parent.name,path.stem
  missing=[dict(config=cid,asset=asset,family=f,variant=v) for f in R.FAMILIES for v in R.VARIANTS if not (SOURCE/'fits'/f'{cid}_{f}_{v}'/'assets'/f'{asset}.json').exists()]
  if missing:groups.append(dict(config=cid,asset=asset,failure=json.loads(path.read_text())));tasks.extend(missing)
 for phase in ['panel.parquet','common_keys.parquet']:os.link(SOURCE/phase,ROOT/phase)
 (SCR/'baselines').symlink_to(SOURCE_SCR/'baselines',target_is_directory=True)
 E.save(ROOT/'plan.json',dict(groups=groups,tasks=tasks,expected=len(tasks),source_plan_sha256=E.sha(SOURCE/'plan.json'),
  engine_sha256=E.sha(REPO/'src/analysis/sequence_sigmoid_controls.py'),precision='fp32',unchanged='Source rows/scalers/features/20 seeds/settings/stopping rule; only missing fits; no clipping or query-label selection'))
 from collections import Counter
 E.save(ROOT/'diagnosis.json',dict(failure_counts=dict(Counter(g['failure']['error'] for g in groups)),examples_from_study='E243',
  mechanism='Training-only scaling can produce values outside float16 range in later observations or sequence history; autocast converts these to infinity before the input projection.',
  examples=[dict(config='c00',asset='10407',phase='selection validation current rows',max_abs_scaled=171601.56173213778),
   dict(config='c02',asset='12999',phase='selection training full40-step windows',max_abs_scaled=445152.7500105405),
   dict(config='c00',asset='11841',phase='final query current rows',max_abs_scaled=80683.08035029055)],float16_limit=65504,
  caveat='Mechanism directly reproduced in representative cases; remaining cases are verified individually by finite FP32 refits and forecasts.'))


def worker():
 import torch
 from threadpoolctl import threadpool_limits
 plan=json.loads((ROOT/'plan.json').read_text());source_plan=json.loads((SOURCE/'plan.json').read_text())
 assert E.sha(SOURCE/'plan.json')==plan['source_plan_sha256']
 assert E.sha(REPO/'src/analysis/sequence_sigmoid_controls.py')==plan['engine_sha256']
 torch.set_num_threads(int(os.getenv('NMR_SLOT_CORES','2')));torch.backends.cudnn.benchmark=False
 p=pd.read_parquet(SOURCE/'panel.parquet');R.ROOT=ROOT;R.SCR=SCR
 with threadpool_limits(limits=int(os.getenv('NMR_SLOT_CORES','2'))):
  for cid in R.IDS:
   groups=[g for g in plan['groups'] if g['config']==cid]
   if not groups:continue
   spec=source_plan[cid];c={}
   for phase,info in spec['phases'].items():
    assert E.sha(info['path'])==info['sha256'];raw=np.load(info['path'],mmap_mode='r')
    tensor=torch.zeros((40+len(raw),raw.shape[1]),dtype=torch.float32,device='cuda')
    for a in range(0,len(raw),64):tensor[40+a:40+a+len(raw[a:a+64])]=torch.as_tensor(np.array(raw[a:a+64]),device='cuda')
    c[phase]=tensor
   for group in groups:
    asset=group['asset'];entry=spec['assets'][asset];lock=SOURCE_SCR/'locks'/cid/f'{asset}.lock'
    while not R.M.claim(lock):
     print('WAIT_SOURCE_LOCK',cid,asset,flush=True);time.sleep(15)
    try:
     phases={phase:joblib.load(SOURCE_SCR/'baselines'/cid/asset/f'{phase}.joblib') for phase in ['selection','final']}
     info=json.loads((SOURCE_SCR/'baselines'/cid/asset/'COMPLETE.json').read_text());assert info['source_sha256']==E.sha(entry['baseline_path'])
     for task in [t for t in plan['tasks'] if t['config']==cid and t['asset']==asset]:
      f,v=task['family'],task['variant'];tag=f'{cid}_{f}_{v}';dest=SOURCE/'fits'/tag/'assets'/f'{asset}.json'
      if dest.exists():
       record=json.loads(dest.read_text())
       E.save(ROOT/'recovered'/f'{tag}_{asset}.json',dict(task=task,completed_by=record.get('recovery_study','source_worker'),time=time.time()))
       E.save(ROOT/'fits'/f'{tag}_asset{asset}'/'COMPLETE.json',dict(task=dict(tag=f'{tag}_asset{asset}',model=f'{f}_{v}'),source_study='E241',reference_only=True,precision=record['precision']))
       continue
      R.fit_one(cid,asset,f,v,c,phases,entry,p,False,lambda:os.utime(lock,None),info)
      record=json.loads((ROOT/'fits'/tag/'assets'/f'{asset}.json').read_text());assert record['precision']=='fp32'
      record.update(recovery_study=STUDY,recovery_reason='float16 numerical overflow; full FP32 refit')
      # Never overwrite a result completed concurrently by an original worker.
      if not dest.exists():
       E.parquet(dest.with_suffix('.parquet'),pd.read_parquet(ROOT/'fits'/tag/'assets'/f'{asset}.parquet'));E.save(dest,record)
      E.save(ROOT/'recovered'/f'{tag}_{asset}.json',dict(task=task,time=time.time()))
      E.save(ROOT/'fits'/f'{tag}_asset{asset}'/'COMPLETE.json',dict(task=dict(tag=f'{tag}_asset{asset}',model=f'{f}_{v}'),source_study='E241',precision='fp32'))
      E.save(ROOT/'status.json',dict(stage='recovering',completed=len(list((ROOT/'recovered').glob('*.json'))),expected=plan['expected'],latest=task,time=time.time()))
     if all((SOURCE/'fits'/f'{cid}_{f}_{v}'/'assets'/f'{asset}.json').exists() for f in R.FAMILIES for v in R.VARIANTS):
      old=SOURCE/'failures'/cid/f'{asset}.json'
      if old.exists():
       archive=SOURCE/'recovered_failures'/cid/f'{asset}.json';archive.parent.mkdir(parents=True,exist_ok=True);old.replace(archive)
    except Exception as error:
     E.save(ROOT/'failures'/cid/f'{asset}.json',dict(error=str(error),traceback=traceback.format_exc()));raise
    finally:lock.unlink(missing_ok=True)
   del c;torch.cuda.empty_cache()
 for t in plan['tasks']:assert (SOURCE/'fits'/f'{t["config"]}_{t["family"]}_{t["variant"]}'/'assets'/f'{t["asset"]}.json').exists()
 E.save(ROOT/'FITS_COMPLETE.json',dict(fits=plan['expected'],assets=len(plan['groups']),time=time.time()))


def control(command):
 return subprocess.run(['ssh','-o','ControlPath=none','-o','BatchMode=yes',HOST,'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user '+command],capture_output=True,text=True,timeout=20)


def resume():
 control('unmask --runtime '+OLD_UNIT+'.service')
 for _ in range(20):
  ss=manager.status(names=[HOST],timeout=5);active,_=E.unit_states(ss)
  if OLD_UNIT in active:return
  probes=[h for h in R.B.placement_probes() if h.name==HOST]
  jobs=[budget.Job('e241_w0',f'{R.B.PY} -u experiments/e241_sequence_controls.py worker --offset 0',cores=2,ram_gb=32,gpus=1)]
  placements,_=budget.distribute(jobs,probes,share=.30,gpu_slots=2)
  if placements:
   control('reset-failed '+OLD_UNIT)
   ok,msg=manager.launch(placements[0]);print('RESUME',ok,msg,flush=True)
   if ok:return
  time.sleep(15)
 raise RuntimeError('Recovery finished but the original GPU worker could not yet resume')


def supervise():
 def interrupted(*_):raise KeyboardInterrupt
 signal.signal(signal.SIGTERM,interrupted);prepare()
 try:
  for attempt in range(3):
   if (ROOT/'FITS_COMPLETE.json').exists():break
   while True:
    probes=[h for h in R.B.placement_probes() if h.name==HOST]
    ps,_=budget.distribute([budget.Job(PREFIX+'_fp32',f'{R.B.PY} -u {RUNNER} worker',cores=2,ram_gb=32,gpus=1)],probes,share=.30,gpu_slots=2)
    if ps:break
    time.sleep(15)
   control('reset-failed nmr-'+PREFIX+'_fp32');ok,msg=manager.launch(ps[0]);print('LAUNCH',ok,msg,flush=True)
   if not ok:raise RuntimeError(msg)
   while True:
    ss=manager.status(names=[HOST],timeout=5);active,_=E.unit_states(ss)
    if 'nmr-'+PREFIX+'_fp32' not in active:break
    time.sleep(30)
  if not (ROOT/'FITS_COMPLETE.json').exists():raise RuntimeError('Three recovery worker attempts exhausted')
 finally:resume()
 E.save(ROOT/'COMPLETE.json',{**json.loads((ROOT/'FITS_COMPLETE.json').read_text()),'experiment':STUDY,'source_worker_resumed':True,'time':time.time()})
 E.save(ROOT/'status.json',dict(stage='complete',completed=json.loads((ROOT/'plan.json').read_text())['expected'],source_worker_resumed=True,time=time.time()))


if __name__=='__main__':
 if sys.argv[1]=='worker':worker()
 elif sys.argv[1]=='prepare':prepare()
 else:supervise()
