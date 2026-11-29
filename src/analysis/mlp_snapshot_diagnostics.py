"""Exact post-hoc diagnostics of E218 identity-MLP inference snapshots."""
import numpy as np


def raw_affine(snapshot,width):
    """Invert the fitted continuous-only scaler without changing inference."""
    pipeline=snapshot['estimator'];scale=pipeline.steps[0][1];net=pipeline.steps[-1][1]
    keep=np.asarray(snapshot['columns'],int);standardized=np.asarray(net.coef,float).copy()
    coefficient=standardized.copy();continuous=~scale.binary_
    coefficient[continuous]/=scale.scaler_.scale_
    intercept=float(net.intercept)-float(coefficient[continuous]@scale.scaler_.mean_)
    full=np.zeros(width,float);full[keep]=coefficient
    return full,intercept,standardized


def pearson(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<3 or np.std(x)==0 or np.std(y)==0:return np.nan
    return float(np.corrcoef(x,y)[0,1])


def prediction_stats(y,prediction):
    y=np.asarray(y,float);prediction=np.asarray(prediction,float)
    variance=np.var(y)
    return dict(n=len(y),mse=float(np.mean((prediction-y)**2)),mae=float(np.mean(np.abs(prediction-y))),
        r2=float(1-np.mean((prediction-y)**2)/variance) if variance>0 else np.nan,
        pearson=pearson(y,prediction),target_std=float(np.std(y)),prediction_std=float(np.std(prediction)),
        prediction_mean=float(np.mean(prediction)),outside_target_range=float(np.mean((prediction<0)|(prediction>1))),
        max_abs_prediction=float(np.max(np.abs(prediction))),target_mean=float(np.mean(y)))


def parameter_count(inputs,hidden):
    widths=[inputs,*hidden,1]
    return sum((a+1)*b for a,b in zip(widths[:-1],widths[1:]))
