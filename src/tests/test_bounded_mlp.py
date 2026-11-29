import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.utils import check_random_state
from src.prediction.bounded_mlp import SigmoidMLPRegressor


def initialized(cls,X,y):
    m=cls(hidden_layer_sizes=(3,2),activation='identity',alpha=.07,random_state=0)
    m._random_state=check_random_state(0)
    m._initialize(y,[X.shape[1],3,2,1],np.float64)
    return m


def test_hidden_sklearn_initialization_and_output_mean():
    x=np.ones((5,4));y=np.full((5,1),.7)
    a=initialized(MLPRegressor,x,y);b=initialized(SigmoidMLPRegressor,x,y)
    for aa,bb in zip(a.coefs_[:-1],b.coefs_[:-1]):np.testing.assert_array_equal(aa,bb)
    for aa,bb in zip(a.intercepts_[:-1],b.intercepts_[:-1]):np.testing.assert_array_equal(aa,bb)
    np.testing.assert_array_equal(b.coefs_[-1],a.coefs_[-1]*.001)
    np.testing.assert_allclose(b.intercepts_[-1],np.log(.7/.3))


def test_sigmoid_mse_gradient_matches_finite_differences():
    rng=np.random.default_rng(3);x=rng.normal(size=(6,4));y=rng.random((6,1))
    m=initialized(SigmoidMLPRegressor,x,y)
    m.gradient_trace_=[];m._epoch_gradients=[]
    def evaluate():
        activations=[x]+[None]*(m.n_layers_-1);deltas=[None]*(m.n_layers_-1)
        return m._backprop(x,y,None,activations,deltas,[np.zeros_like(w) for w in m.coefs_],[np.zeros_like(b) for b in m.intercepts_])
    loss,gw,gb=evaluate()
    for arrays,grads in [(m.coefs_,gw),(m.intercepts_,gb)]:
        for a,g in zip(arrays,grads):
            index=tuple(0 for _ in a.shape);value=a[index];epsilon=1e-6
            a[index]=value+epsilon;plus=evaluate()[0]
            a[index]=value-epsilon;minus=evaluate()[0];a[index]=value
            np.testing.assert_allclose(g[index],(plus-minus)/(2*epsilon),rtol=1e-4,atol=1e-8)


def test_monitoring_never_controls_fit_and_outputs_are_bounded():
    rng=np.random.default_rng(8);x=rng.normal(size=(40,5));y=rng.random(40);q=rng.normal(size=(9,5));qy=rng.random(9)
    kw=dict(hidden_layer_sizes=(4,),activation='identity',random_state=0,max_iter=8,batch_size=1024)
    a=SigmoidMLPRegressor(**kw).fit(x,y,diagnostic_X=q,diagnostic_y=qy)
    b=SigmoidMLPRegressor(**kw).fit(x,y,diagnostic_X=q,diagnostic_y=1-qy)
    for aa,bb in zip(a.coefs_,b.coefs_):np.testing.assert_array_equal(aa,bb)
    assert a.n_iter_==b.n_iter_ and a.loss_curve_==b.loss_curve_
    p=a.predict(q);assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    np.testing.assert_allclose(p,a._identity_prediction(q),atol=1e-14)
    assert len(a.trace_)==a.n_iter_+1 and len(a.query_snapshots_)==len(a.trace_)
    assert len(a.gradient_trace_)==a.n_iter_ and not hasattr(a,'_diag_train_X')


def test_checkpoint_retains_prediction_without_optimizer_buffers(tmp_path):
    import joblib
    from sklearn.pipeline import Pipeline
    from src.prediction.models import ScaleContinuousOnly
    rng=np.random.default_rng(38);x=rng.normal(size=(32,6));y=rng.random(32)
    scaler=ScaleContinuousOnly().fit(x);scaled=scaler.transform(x)
    m=SigmoidMLPRegressor(hidden_layer_sizes=(3,),activation='identity',random_state=0,max_iter=3).fit(scaled,y)
    expected=m.predict(scaled)
    for name in ['_optimizer','_best_coefs','_best_intercepts','train_snapshots_','query_snapshots_']:m.__dict__.pop(name,None)
    path=tmp_path/'model.joblib';joblib.dump(dict(estimator=Pipeline([('scale',scaler),('mlp',m)]),columns=np.arange(6)),path)
    actual=joblib.load(path)['estimator'].predict(x)
    np.testing.assert_array_equal(actual,expected)
    assert len(m.loss_curve_)==m.n_iter_ and len(m.trace_)==m.n_iter_+1
