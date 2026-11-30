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
