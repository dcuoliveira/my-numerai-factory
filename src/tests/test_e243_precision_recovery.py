import numpy as np
import torch
from src.analysis import sequence_sigmoid_controls as S
from src.prediction.models import ScaleContinuousOnly


def test_scaled_history_can_overflow_half_while_fp32_prediction_is_finite():
    raw=np.array([[0.,1.,0.],[1.,0.,1.],[.2,1.,.5],[.8,0.,.3]])
    scaler=ScaleContinuousOnly().fit(raw)
    # Representative scale-shift magnitude measured on failed E241 windows.
    shifted=raw.copy();shifted[0,0]=171602.
    z=scaler.transform(shifted)
    assert np.isfinite(z).all()
    assert not torch.isfinite(torch.tensor(z).half()).all()
    c=torch.tensor(np.vstack([np.zeros((40,3)),shifted]),dtype=torch.float32)
    inputs=S.Inputs(c,np.zeros(4),dict(columns=np.arange(3),scaler=scaler))
    hp=dict(seq_len=1,dropout=0.,proj=4,hidden=4,layers=1,d_model=4,heads=2,ff=2,seed=0)
    for family in ['lstm','transformer']:
        net=S.build_net(family,3,hp,.5)
        p=S.predict(net,inputs,np.arange(4),hp,amp=False)
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()


def test_parent_retries_numeric_amp_failure_once_without_changing_fit_arguments(monkeypatch,tmp_path):
    import json
    from experiments import e241_sequence_controls as R
    monkeypatch.setattr(R,'ROOT',tmp_path)
    calls=[]
    def fake(cid,asset,family,variant,c,phases,entry,p,amp,heartbeat,info):
        calls.append(amp)
        if amp:raise FloatingPointError('nonfinite training loss')
        marker=tmp_path/'fits'/f'{cid}_{family}_{variant}'/'assets'/f'{asset}.json'
        R.E.save(marker,dict(precision='fp32'))
    monkeypatch.setattr(R,'_fit_one',fake)
    R.fit_one('c00','1','lstm','scaled_seq',None,None,None,None,True,None,None)
    assert calls==[True,False]
    rec=json.loads((tmp_path/'fits/c00_lstm_scaled_seq/assets/1.json').read_text())
    assert rec['recovery_study']=='E244_auto' and rec['precision']=='fp32'


def test_parent_does_not_retry_resource_errors(monkeypatch):
    import pytest
    from experiments import e241_sequence_controls as R
    calls=[]
    def fake(*args):
        calls.append(args[8]);raise RuntimeError('CUDA out of memory')
    monkeypatch.setattr(R,'_fit_one',fake)
    with pytest.raises(RuntimeError,match='out of memory'):
        R.fit_one('c00','1','lstm','scaled_seq',None,None,None,None,True,None,None)
    assert calls==[True]
