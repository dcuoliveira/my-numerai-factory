"""Native sklearn identity MLP with a sigmoid/MSE link and recorded diagnostics."""
import numpy as np
from scipy.special import expit
from sklearn.neural_network import MLPRegressor


class SigmoidMLPRegressor(MLPRegressor):
    """Preserve sklearn initialization/Adam/stopping; change only the output package.

    The head uses 0.001 times sklearn's original output weights and the logit of
    the training target mean. Hidden weights, biases, and RNG draws are unchanged.
    A squared-error sigmoid needs an extra sigmoid derivative: sklearn's default
    regression residual delta alone assumes an identity link.
    """
    head_gain=1e-3

    def fit(self,X,y,sample_weight=None,*,diagnostic_X=None,diagnostic_y=None):
        if self.loss!='squared_error' or self.activation!='identity' or self.solver!='adam':
            raise ValueError('This controlled study requires squared_error, identity hidden layers and Adam')
        if self.early_stopping or self.warm_start:
            raise ValueError('Use fresh fits and native training-loss stopping only')
        y=np.asarray(y)
        if y.ndim!=1 or not np.isfinite(y).all() or np.any((y<0)|(y>1)):
            raise ValueError('Single finite target in [0,1] required')
        self._diag_train_X=np.asarray(X)
        self._diag_train_y=y
        self._diag_query_X=None if diagnostic_X is None else np.asarray(diagnostic_X)
        self._diag_query_y=None if diagnostic_y is None else np.asarray(diagnostic_y)
        self.trace_=[];self.gradient_trace_=[];self.query_snapshots_=[];self.train_snapshots_=[];self._epoch_gradients=[]
        try:return super().fit(X,y,sample_weight=sample_weight)
        finally:
            for name in ['_diag_train_X','_diag_train_y','_diag_query_X','_diag_query_y']:
                self.__dict__.pop(name,None)

    def _initialize(self,y,layer_units,dtype):
        super()._initialize(y,layer_units,dtype)
        if y.shape[1]!=1:raise ValueError('Single-output model required')
        self.out_activation_='logistic'
        self.coefs_[-1]*=self.head_gain
        mean=float(np.clip(np.asarray(y,float).mean(),1e-6,1-1e-6))
        self.intercepts_[-1][:]=np.log(mean/(1-mean))
        self.initial_training_mean_=mean
        self._best_coefs=[a.copy() for a in self.coefs_]
        self._best_intercepts=[a.copy() for a in self.intercepts_]
        if hasattr(self,'_diag_train_X'):self._record_trace(epoch=0)

    def _compute_loss_grad(self,layer,sw_sum,activations,deltas,coef_grads,intercept_grads):
        if layer==self.n_layers_-2:
            probability=activations[-1]
            deltas[layer]*=probability*(1-probability)
        return super()._compute_loss_grad(layer,sw_sum,activations,deltas,coef_grads,intercept_grads)

    def _backprop(self,*args,**kwargs):
        loss,weights,biases=super()._backprop(*args,**kwargs)
        norms=[float(np.hypot(np.linalg.norm(w),np.linalg.norm(b))) for w,b in zip(weights,biases)]
        if not np.isfinite(loss) or not np.isfinite(norms).all():
            raise FloatingPointError('Nonfinite regularized loss or gradient')
        item=dict(epoch=int(self.n_iter_)+1,total=float(np.linalg.norm(norms)),layers=norms)
        self.gradient_trace_.append(item);self._epoch_gradients.append(item)
        return loss,weights,biases

    def _identity_prediction(self,X):
        # Exact affine collapse of identity hidden layers, then sigmoid. This
        # makes observation-only telemetry cheaper without changing training.
        coef=self.coefs_[-1][:,0];bias=float(self.intercepts_[-1][0])
        for j in range(len(self.coefs_)-2,-1,-1):
            bias=float(self.intercepts_[j]@coef+bias);coef=self.coefs_[j]@coef
        return expit(X@coef+bias)

    @staticmethod
    def _stats(y,prediction):
        y=np.asarray(y,float)
        r=np.nan if np.std(y)==0 or np.std(prediction)==0 else float(np.corrcoef(y,prediction)[0,1])
        return dict(mse=float(np.mean((prediction-y)**2)),pearson=r,
            prediction_std=float(np.std(prediction)),prediction_mean=float(np.mean(prediction)),
            saturation=float(np.mean((prediction<.001)|(prediction>.999))))

    def _record_trace(self,epoch):
        p=self._identity_prediction(self._diag_train_X)
        self.train_snapshots_.append(p.copy())
        stats=self._stats(self._diag_train_y,p)
        penalty=.5*self.alpha*sum(float(np.sum(w*w)) for w in self.coefs_)/len(p)
        record=dict(epoch=int(epoch),optimizer_loss_running=float(self.loss_) if epoch else np.nan,
            train_objective_fixed=.5*stats['mse']+penalty,regularization=penalty,
            **{'train_'+k:v for k,v in stats.items()})
        if self._diag_query_X is not None:
            prediction=self._identity_prediction(self._diag_query_X)
            self.query_snapshots_.append(prediction.copy())
            if self._diag_query_y is not None:
                record.update({'query_'+k:v for k,v in self._stats(self._diag_query_y,prediction).items()})
        gradients=self._epoch_gradients
        record.update(gradient_mean=float(np.mean([g['total'] for g in gradients])) if gradients else np.nan,
                      gradient_max=float(max(g['total'] for g in gradients)) if gradients else np.nan)
        for j,w in enumerate(self.coefs_):
            record[f'layer_{j}_gradient']=float(np.mean([g['layers'][j] for g in gradients])) if gradients else np.nan
            record[f'layer_{j}_weight_norm']=float(np.linalg.norm(w))
        record['output_gradient']=record[f'layer_{len(self.coefs_)-1}_gradient']
        record['output_weight_norm']=record[f'layer_{len(self.coefs_)-1}_weight_norm']
        self.trace_.append(record);self._epoch_gradients=[]

    def _update_no_improvement_count(self,*args,**kwargs):
        super()._update_no_improvement_count(*args,**kwargs)
        # Monitoring happens AFTER sklearn updates its train-only stopping rule.
        self._record_trace(epoch=self.n_iter_)
