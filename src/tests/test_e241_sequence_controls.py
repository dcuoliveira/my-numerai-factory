import numpy as np
import pytest
import torch
from scipy.special import expit
from src.analysis import sequence_sigmoid_controls as S
from src.prediction.models import ScaleContinuousOnly


def fixture(length=3):
    rng=np.random.default_rng(41);raw=rng.normal(size=(24,4));raw[:,1]=(np.arange(24)%2)
    scaler=ScaleContinuousOnly().fit(raw[:12,[0,1,3]])
    state=dict(columns=np.array([0,1,3]),scaler=scaler)
    c=torch.tensor(np.vstack([np.zeros((40,4)),raw]),dtype=torch.float32)
    baseline=np.linspace(-1,1,len(raw))
    inputs=S.Inputs(c,baseline,state)
    hp=dict(seq_len=length,dropout=0.,lr=.001,weight_decay=.01,batch=4,proj=4,hidden=4,layers=1,d_model=4,heads=2,ff=2,seed=41)
    return raw,state,inputs,hp,baseline


def test_scaler_projection_matches_native_pipeline_and_zero_padding():
    raw,state,inputs,hp,_=fixture()
    net=S.build_net('lstm',3,hp,.5)
    idx=torch.tensor([[0,40,41],[41,42,43]])
    got=inputs.project(net,idx).detach().numpy()
    values=np.vstack([np.zeros((40,3)),state['scaler'].transform(raw[:,state['columns']])])
    expected=net.proj(torch.tensor(values[idx],dtype=torch.float32)).detach().numpy()
    np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-7)


@pytest.mark.parametrize('family',['lstm','transformer'])
def test_zero_correction_exactly_preserves_base_and_zero_epoch_selection(family):
    _,_,inputs,hp,baseline=fixture()
    rows=np.arange(3,15);y=expit(baseline[rows])
    net,info=S.train(family,inputs,hp,rows,y,2,val=(rows,y),residual=True)
    assert info['best_epoch']==0 and info['best_val_mse']<1e-25
    frozen,_=S.train(family,inputs,hp,rows,y,0,residual=True)
    result=S.predict(frozen,inputs,rows,hp,residual=True)
    np.testing.assert_allclose(result,y,rtol=0,atol=1e-15)
    assert np.isfinite(result).all() and ((result>=0)&(result<=1)).all()


def test_validation_labels_do_not_enter_gradient_updates():
    _,_,inputs,hp,_=fixture(1);rows=np.arange(3,15);y=np.linspace(.2,.8,len(rows))
    a,_=S.train('lstm',inputs,hp,rows,y,2,val=(rows,y),patience=10)
    b,_=S.train('lstm',inputs,hp,rows,y,2,val=(rows,1-y),patience=10)
    for aa,bb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(aa,bb,rtol=0,atol=0)
    assert S.windows(rows,1).shape==(len(rows),1)
    assert (S.windows(rows,5)-40<=rows[:,None]).all()


def test_selection_baseline_and_scaler_ignore_later_rows():
    rng=np.random.default_rng(9);phi=rng.normal(size=(24,4));rows=np.arange(12);y=rng.uniform(.2,.8,12)
    opts=dict(hidden_layer_sizes=(3,),activation='identity',solver='adam',random_state=0,max_iter=2,batch_size=32)
    a=S.selection_baseline(phi,rows,y,opts)
    phi[12:]=1e6
    b=S.selection_baseline(phi,rows,y,opts)
    np.testing.assert_array_equal(a['coef'],b['coef'])
    np.testing.assert_array_equal(a['scaler'].scaler_.mean_,b['scaler'].scaler_.mean_)
