import numpy as np
from sklearn.pipeline import Pipeline
from src.prediction.models import ScaleContinuousOnly
from src.analysis.asset_ktz_states import FrozenAffine
from src.analysis.mlp_snapshot_diagnostics import raw_affine,prediction_stats,parameter_count


def test_inverse_scaler_handles_binary_and_dropped_columns():
    rng=np.random.default_rng(5);x=rng.normal(size=(40,6));x[:,1]=rng.integers(0,2,40)
    keep=np.array([0,1,3,5]);scaler=ScaleContinuousOnly().fit(x[:,keep])
    model=Pipeline([('scale',scaler),('mlp',FrozenAffine(np.array([.2,-.5,1.,.7]),.8))])
    coef,bias,_=raw_affine(dict(estimator=model,columns=keep),6)
    np.testing.assert_allclose(x@coef+bias,model.predict(x[:,keep]),atol=1e-14)
    x[:,2]+=10000;x[:,4]-=10000
    np.testing.assert_allclose(x@coef+bias,model.predict(x[:,keep]),atol=1e-14)
    assert parameter_count(6,[4,2])==41


def test_error_diagnostics_preserve_unbounded_predictions():
    s=prediction_stats([0,.5,1],[0,2,-1])
    assert np.isclose(s['outside_target_range'],2/3)
    assert np.isclose(s['mse'],(2.25+4)/3)
