import numpy as np
from src.analysis.e238_bounded_report import pooled_curve


def test_fixed_row_epoch_statistics_match_direct_computation():
    y=np.array([0,.25,.5,.75,1.]);pred=np.array([y,1-y,np.full(5,.5)])
    r=pooled_curve(pred,y)
    np.testing.assert_allclose(r['mse'],[0,.5,.125])
    np.testing.assert_allclose(r['pearson'][:2],[1,-1]);assert np.isnan(r['pearson'][2])
    np.testing.assert_allclose(r['saturation'],[.4,.4,0])
