"""E241 matched-input sequence controls and a frozen sigmoid-MLP logit skip."""
import numpy as np
from scipy.special import expit
from src.prediction.models import ScaleContinuousOnly
from src.prediction.bounded_mlp import SigmoidMLPRegressor


def affine(model):
    coef=model.coefs_[-1][:,0].copy();bias=float(model.intercepts_[-1][0])
    for j in range(len(model.coefs_)-2,-1,-1):
        bias=float(model.intercepts_[j]@coef+bias);coef=model.coefs_[j]@coef
    return coef,bias


def vectors(scaler):
    """Exactly reproduce ScaleContinuousOnly, including binary passthrough."""
    mean=np.zeros(scaler.n_features_in_);scale=np.ones_like(mean)
    mean[~scaler.binary_]=scaler.scaler_.mean_
    scale[~scaler.binary_]=scaler.scaler_.scale_
    return mean,scale


def selection_baseline(phi,steps,y,options):
    x=np.asarray(phi[steps],float)
    columns=np.flatnonzero(np.std(x,axis=0,dtype=np.float64)>=1e-8)
    x=x[:,columns];scaler=ScaleContinuousOnly().fit(x);x=scaler.transform(x)
    net=SigmoidMLPRegressor(**options).fit(x,y)
    coef,bias=affine(net)
    np.testing.assert_allclose(expit(x[:3]@coef+bias),net.predict(x[:3]),rtol=1e-8,atol=1e-10)
    return dict(columns=columns,scaler=scaler,coef=coef,bias=bias,n_iter=int(net.n_iter_),loss_curve=net.loss_curve_)


def logits(phi,state):
    result=np.empty(len(phi))
    for start in range(0,len(phi),32):
        stop=min(len(phi),start+32)
        x=state['scaler'].transform(np.asarray(phi[start:stop][:,state['columns']],float))
        result[start:stop]=x@state['coef']+state['bias']
    assert np.isfinite(result).all()
    return result


def build_net(family,width,hp,mean,residual=False):
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            d=hp['proj'] if family=='lstm' else hp['d_model']
            self.proj=nn.Linear(width,d);self.drop=nn.Dropout(hp['dropout'])
            if family=='lstm':
                self.core=nn.LSTM(d,hp['hidden'],hp['layers'],batch_first=True,dropout=hp['dropout'] if hp['layers']>1 else 0.)
                out=hp['hidden']
            else:
                self.pos=nn.Parameter(torch.randn(hp['seq_len'],d)*.02)
                layer=nn.TransformerEncoderLayer(d,hp['heads'],d*hp['ff'],hp['dropout'],batch_first=True,norm_first=True)
                self.core=nn.TransformerEncoder(layer,hp['layers'],enable_nested_tensor=False)
                self.norm=nn.LayerNorm(d);out=d
            self.head=nn.Linear(out,1)
            with torch.no_grad():
                if residual:self.head.weight.zero_();self.head.bias.zero_()
                else:
                    self.head.weight.mul_(1e-3)
                    m=float(np.clip(mean,1e-6,1-1e-6));self.head.bias.fill_(np.log(m/(1-m)))
        def forward(self,z,base=None):
            z=self.drop(z)
            if family=='lstm':h=self.core(z)[0][:,-1]
            else:h=self.norm(self.core(z+self.pos)[:,-1])
            with torch.autocast(h.device.type,enabled=False):
                delta=self.head(h.float()).squeeze(-1)
                # Float64 frozen logits keep the epoch-zero baseline exact.
                return torch.sigmoid(delta if base is None else base+delta.double())
    return Net()


class Inputs:
    """Resident float32 C, plus per-asset training-only scaler references."""
    def __init__(self,c,steps,state,pad=40):
        import torch
        self.c=c;self.pad=pad;self.device=c.device
        self.columns=torch.as_tensor(state['columns'],dtype=torch.long,device=c.device)
        center,scale=vectors(state['scaler'])
        self.center=torch.as_tensor(center,dtype=torch.float32,device=c.device)
        self.scale=torch.as_tensor(scale,dtype=torch.float32,device=c.device)
        self.logits=torch.as_tensor(steps,dtype=torch.float64,device=c.device)
        self.width=len(state['columns'])
    def project(self,net,idx):
        import torch
        uniq,inv=torch.unique(idx,return_inverse=True)
        # PAD rows are the zero vector in standardized feature space.
        z=(self.c[uniq][:,self.columns]-self.center)/self.scale
        z=torch.where((uniq<self.pad)[:,None],torch.zeros((),device=z.device),z)
        return net.proj(z)[inv]


def windows(steps,length,pad=40):return np.asarray(steps)[:,None]+np.arange(-length+1,1)[None,:]+pad


def predict(net,inputs,steps,hp,residual=False,amp=False,chunk=128):
    import torch
    net.eval();out=[];win=windows(steps,hp['seq_len'],inputs.pad)
    with torch.no_grad(),torch.autocast(inputs.device.type,dtype=torch.float16,enabled=amp):
        for start in range(0,len(win),chunk):
            ix=torch.as_tensor(win[start:start+chunk],device=inputs.device)
            base=inputs.logits[torch.as_tensor(np.asarray(steps)[start:start+chunk],device=inputs.device)] if residual else None
            out.append(net(inputs.project(net,ix),base).double().cpu().numpy())
    return np.concatenate(out)


def train(family,inputs,hp,steps,y,epochs,val=None,residual=False,amp=False,heartbeat=None,patience=15):
    import torch
    torch.manual_seed(hp['seed']);rng=np.random.default_rng(hp['seed'])
    net=build_net(family,inputs.width,hp,float(np.mean(y)),residual).to(inputs.device)
    opt=torch.optim.AdamW(net.parameters(),lr=hp['lr'],weight_decay=hp['weight_decay'])
    scaler=torch.amp.GradScaler(inputs.device.type,enabled=amp)
    yt=torch.as_tensor(y,dtype=torch.float32,device=inputs.device)
    win=windows(steps,hp['seq_len'],inputs.pad)
    best=np.inf;best_epoch=0;vc=[];tc=[];grad=[];updates=0;attempts=0
    initial=None
    if val is not None:
        p=predict(net,inputs,val[0],hp,residual,amp)
        initial=float(np.mean((p-val[1])**2))
        if residual:best=initial
    for epoch in range(1,epochs+1):
        net.train();order=rng.permutation(len(steps));total=0.;gn=[]
        for start in range(0,len(order),hp['batch']):
            b=order[start:start+hp['batch']]
            ix=torch.as_tensor(win[b],device=inputs.device)
            base=inputs.logits[torch.as_tensor(np.asarray(steps)[b],device=inputs.device)] if residual else None
            with torch.autocast(inputs.device.type,dtype=torch.float16,enabled=amp):
                p=net(inputs.project(net,ix),base)
            loss=((p.float()-yt[b])**2).mean()
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
            opt.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.unscale_(opt)
            norm=torch.stack([p.grad.detach().float().norm() for p in net.parameters() if p.grad is not None]).norm()
            gn.append(float(norm));old_scale=scaler.get_scale();scaler.step(opt);scaler.update()
            updates+=int(not amp or scaler.get_scale()>=old_scale);attempts+=1
            total+=float(loss.detach())*len(b)
        tc.append(total/len(steps));grad.append(float(np.median(gn)))
        if val is not None:
            p=predict(net,inputs,val[0],hp,residual,amp);mse=float(np.mean((p-val[1])**2));vc.append(mse)
            if mse<best-1e-9:best,best_epoch=mse,epoch
            elif epoch-best_epoch>=patience:break
        if heartbeat:heartbeat()
    return net,dict(train_mse=tc,val_mse=vc,best_val_mse=best,best_epoch=best_epoch,
                    initial_val_mse=initial,gradient_median=grad,optimizer_updates=updates,attempted_updates=attempts)
