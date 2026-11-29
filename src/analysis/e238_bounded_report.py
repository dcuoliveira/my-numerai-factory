"""E238 matched comparison and actual recorded epoch diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from src.analysis.e218_ktz_report import metrics
from src.analysis.asset_momentum import route_slots


def pooled_curve(prediction,y):
    y=np.asarray(y,float);delta=y-y.mean();center=prediction-prediction.mean(axis=1,keepdims=True)
    denominator=np.linalg.norm(center,axis=1)*np.linalg.norm(delta)
    correlation=np.divide(center@delta,denominator,out=np.full(len(prediction),np.nan),where=denominator>0)
    return dict(mse=np.mean((prediction-y)**2,axis=1),pearson=correlation,
      spread=prediction.std(axis=1),mean=prediction.mean(axis=1),saturation=np.mean((prediction<.001)|(prediction>.999),axis=1))


def epoch_report(root,scratch,role,records,p,common,summary):
    import matplotlib.pyplot as plt
    count=max(r['n_iter'] for r in records)+1;epochs=np.arange(count)
    train_rows=np.sort(np.concatenate([np.load(r['snapshot_path'])['train_rows'] for r in records]))
    assert len(np.unique(train_rows))==len(train_rows)
    train_index=pd.Series(np.arange(len(train_rows)),index=train_rows)
    test_index=pd.Series(np.arange(len(common)),index=common.row)
    trains=np.full((count,len(train_rows)),np.nan);tests=np.full((count,len(common)),np.nan)
    running=[];fixed=[];grads=[];outgrads=[];firstgrads=[];norms=[];outnorms=[]
    for r in records:
        with np.load(r['snapshot_path']) as cache:
            inds=np.minimum(epochs,r['n_iter'])
            trains[:,train_index.loc[cache['train_rows']].to_numpy()]=cache['train'][inds]
            tests[:,test_index.loc[cache['test_rows']].to_numpy()]=cache['test'][inds]
        t=pd.read_parquet(root/'fits'/role/'assets'/r['asset']/'epochs.parquet').set_index('epoch')
        forward=t.reindex(epochs).ffill()
        running.append(forward.optimizer_loss_running.to_numpy());fixed.append(forward.train_objective_fixed.to_numpy())
        # Gradients reflect real updates only; never carry them after stopping.
        original=t.reindex(epochs)
        grads.append(original.gradient_mean.to_numpy());firstgrads.append(original.layer_0_gradient.to_numpy());outgrads.append(original.output_gradient.to_numpy())
        norms.append(forward.layer_0_weight_norm.to_numpy());outnorms.append(forward.output_weight_norm.to_numpy())
    assert np.isfinite(trains).all() and np.isfinite(tests).all()
    from experiments.e206_momentum3_tsfm import TARGET
    train=pooled_curve(trains,p.loc[train_rows,TARGET].to_numpy());test=pooled_curve(tests,common[TARGET].to_numpy())
    active=np.sum(np.array([r['n_iter'] for r in records])[:,None]>=epochs,axis=0)
    def aggregate(values):
        array=np.asarray(values);out=np.full(count,np.nan)
        for k in range(count):
            v=array[:,k];v=v[np.isfinite(v)]
            if len(v):out[k]=np.median(v)
        return out
    curve=pd.DataFrame(dict(epoch=epochs,active_heads=active,optimizer_running_median=aggregate(running),train_objective_median=aggregate(fixed),
      gradient_median=aggregate(grads),first_gradient=aggregate(firstgrads),output_gradient=aggregate(outgrads),
      first_weight_norm=aggregate(norms),output_weight_norm=aggregate(outnorms),
      **{'train_'+k:v for k,v in train.items()},**{'test_'+k:v for k,v in test.items()}))
    target=root/'diagnostics'/role;target.mkdir(parents=True,exist_ok=True);curve.to_csv(target/'epoch_summary.csv',index=False)
    pd.DataFrame(records).drop(columns=['settings']).to_csv(target/'asset_summary.csv',index=False)
    name=summary.iloc[0].foundation
    title=f'E238 — {role} input group: {name}/cross_section/C — native sigmoid MLP'
    with PdfPages(target/f'E238_{role}_sigmoid_training.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(16,10));fig.suptitle(title)
        axes[0,0].plot(epochs,train['mse'],label='Fixed final-fit training rows');axes[0,0].plot(epochs,test['mse'],label='Fixed common test rows');axes[0,0].set(title='Data MSE — real epoch snapshots',ylabel='Mean squared error',xlabel='Epoch');axes[0,0].legend()
        axes[0,1].plot(epochs,curve.optimizer_running_median,label='Optimizer running objective');axes[0,1].plot(epochs,curve.train_objective_median,label='Recomputed fixed-row objective');axes[0,1].set(title='Median regularized training objective',xlabel='Epoch');axes[0,1].legend()
        axes[1,0].plot(epochs,train['pearson'],label='Training');axes[1,0].plot(epochs,test['pearson'],label='Test');axes[1,0].set(title='Global raw Pearson on fixed rows',xlabel='Epoch');axes[1,0].legend()
        axes[1,1].plot(epochs,curve.gradient_median,label='Total');axes[1,1].plot(epochs,curve.first_gradient,label='First hidden transform');axes[1,1].plot(epochs,curve.output_gradient,label='Output transform');axes[1,1].set(yscale='log',title='Actual gradient norms — active-head medians',xlabel='Epoch');axes[1,1].legend()
        for ax in axes.flat:ax.grid(alpha=.2)
        fig.text(.04,.015,'Data curves keep all 180 heads and carry their final state after native train-loss stopping. Gradients include actual updates only.\nTest labels are telemetry only; no epoch is selected from test results. The optimizer objective is 0.5 MSE + weight L2 penalty. No gradient clipping.',fontsize=9)
        fig.tight_layout(rect=[0,.06,1,.95]);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(16,10));fig.suptitle(title+' — calibration, saturation and stopping')
        axes[0,0].plot(epochs,train['spread'],label='Training');axes[0,0].plot(epochs,test['spread'],label='Test');axes[0,0].axhline(common[TARGET].std(ddof=0),ls='--',color='gray',label='Test target std');axes[0,0].set(title='Pooled prediction spread');axes[0,0].legend()
        axes[0,1].plot(epochs,100*train['saturation'],label='Training');axes[0,1].plot(epochs,100*test['saturation'],label='Test');axes[0,1].set(title='Probabilities below .001 or above .999',ylabel='Percent saturated',ylim=(0,100));axes[0,1].legend()
        axes[1,0].hist([r['n_iter'] for r in records],bins=20);axes[1,0].set(title='Actual native stopping epochs',xlabel='Epochs',ylabel='Asset models')
        axes[1,1].plot(epochs,curve.first_weight_norm,label='First hidden transform');axes[1,1].plot(epochs,curve.output_weight_norm,label='Output transform');axes[1,1].set(yscale='log',title='Frobenius norms of actual factor weights');axes[1,1].legend()
        for ax in axes.flat:ax.grid(alpha=.2)
        fig.text(.04,.015,'Sigmoid outputs satisfy [0,1], but bounding alone does not guarantee useful ranking. Hidden initialization matches sklearn; the head is reinitialized.\nThe treatment changes the head and its initializer together. Existing hyperparameters were frozen; source groups were selected post hoc.',fontsize=9)
        fig.tight_layout(rect=[0,.06,1,.95]);pdf.savefig(fig);plt.close(fig)
        take=np.unique(np.r_[0,1,2,5,10,count-1]);take=take[take<count]
        fig,axes=plt.subplots(2,len(take),figsize=(3*len(take),8),squeeze=False);fig.suptitle(title+' — recorded prediction snapshots')
        rng=np.random.default_rng(238);training_sample=rng.choice(len(train_rows),min(4000,len(train_rows)),replace=False);testing_sample=rng.choice(len(common),min(4000,len(common)),replace=False)
        for col,e in enumerate(take):
            for line,ys,ps,ix,label,color in [(0,p.loc[train_rows,TARGET].to_numpy(),trains,training_sample,'Training','#2878c7'),(1,common[TARGET].to_numpy(),tests,testing_sample,'Test','#ec6b38')]:
                ax=axes[line,col];ax.scatter(ys[ix],ps[e,ix],s=3,alpha=.2,color=color,rasterized=True);ax.plot([0,1],[0,1],color='black',lw=1)
                ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),title=f'{label}, epoch {e}',xlabel='Target',ylabel='Prediction')
        fig.tight_layout(rect=[0,.04,1,.94]);pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(16,9));ax.axis('off');ax.set_title(title+' — final comparison')
        cols=['learner','corr','mmc','payout','sharpe.p','maxdd.p','mse']
        cells=[[str(row[k]) if k=='learner' else f'{row[k]:.6f}' for k in cols] for _,row in summary.iterrows()]
        t=ax.table(cellText=cells,colLabels=cols,loc='center');t.auto_set_font_size(False);t.set_fontsize(10);t.scale(1,1.8)
        fig.text(.06,.12,f'Fresh fits: 180. Fixed training rows: {len(train_rows):,}. Fixed test rows: {len(common):,}.\nOriginal sklearn settings and input scalers retained; output weights scaled by0.001 and bias set from the asset training mean.\nActual final neural weights and epoch/gradient traces retained separately. Original unbounded baseline has no epoch trace.\nRaw output MSE and rank-based payout measure different properties. No production, new-holdout or marginal native-feature claim.',fontsize=10)
        pdf.savefig(fig);plt.close(fig)


def report(root,scratch,plan):
    from experiments import e206_momentum3_tsfm as E
    from experiments import e218_asset_ktz_states as B
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root,scratch=map(Path,[root,scratch]);results=B.REPO/'results/reports/crypto/e236_e218_completed_heads'
    p=pd.read_parquet(root/'panel.parquet');common=pd.read_parquet(results/'common_keys.parquet').sort_values(['date','ucid']).reset_index(drop=True)
    base=pd.read_parquet(B.SOURCE/'momentum_baseline.parquet').sort_values(['date','ucid']).reset_index(drop=True)
    source_table=pd.read_csv(results/'all_model_window_rows.csv');columns=[];streams=[];record_sets={};sources=[]
    for role,c in plan.items():
        records=[json.loads(path.read_text()) for path in sorted((root/'fits'/role/'assets').glob('*/COMPLETE.json'))];assert len(records)==180;record_sets[role]=records
        fresh=pd.concat([pd.read_parquet(root/'fits'/role/'assets'/r['asset']/'predictions.parquet') for r in records],ignore_index=True)
        assert fresh.row.is_unique and set(fresh.row)==set(common.row)
        for family in ['mlp_sigmoid','mlp_ktz','ridge','lgbm_ktz']:
            tag=role+'_'+family;source_tag=c['tag'] if family=='mlp_sigmoid' else c['config']['id']+'_'+family
            if family=='mlp_sigmoid':frame=fresh
            else:
                directory=B.SOURCE/'fits'/c['config']['source'] if family=='ridge' else B.ROOT/'fits'/source_tag
                path=directory/'predictions.parquet';frame=pd.read_parquet(path);sources.append(dict(tag=tag,path=str(path),sha256=E.sha(path)))
            prediction=frame.set_index('row').prediction.reindex(base.row).to_numpy(float)
            columns.append(prediction);streams.append(dict(tag=tag,role=role,learner=family,foundation=c['config']['model'],standardization=c['config']['norm'],design='C',source_tag=source_tag))
            E.parquet(root/'fits'/tag/'predictions.parquet',pd.DataFrame(dict(row=base.row,prediction=prediction)))
    raw=np.column_stack(columns);mask=base.row.isin(common.row).to_numpy();assert mask.sum()==40652 and np.isfinite(raw[mask]).all()
    for j,s in enumerate(streams):
        if s['learner']=='mlp_sigmoid':assert ((raw[mask,j]>=0)&(raw[mask,j]<=1)).all()
    routed=np.empty_like(raw);daily=[];mse=[];counts=[];dates=[];replay=0.
    for date,idx in base.groupby('date',sort=True).indices.items():
        for j in range(8):routed[idx,j]=route_slots(base.baseline_rank.to_numpy()[idx],raw[idx,j])
        rows=idx[mask[idx]]
        if not len(rows):continue
        corr,mmc=E.matrix_scores(raw[rows],base.loc[rows,E.TARGET].to_numpy(),base.loc[rows,'meta_model'].to_numpy())
        daily.append(np.column_stack([corr,mmc]));mse.append(np.mean((raw[rows]-base.loc[rows,E.TARGET].to_numpy()[:,None])**2,axis=0));counts.append(len(rows));dates.append(date)
    assert len(dates)==297 and np.isfinite(routed).all()
    scores=np.stack(daily);pay=.1*scores[:,:,0]+scores[:,:,1]
    table=pd.DataFrame(streams).assign(n_dates=297,mean_coverage=np.mean(counts),mse=np.mean(mse,axis=0),undefined_score_dates=np.sum(~np.isfinite(scores).all(axis=2),axis=0),**metrics(scores))
    for _,s in table[table.learner.ne('mlp_sigmoid')].iterrows():
        expected=source_table.set_index('tag').loc[s.source_tag]
        for key in ['corr','mmc','payout','sharpe.p','maxdd.p','mse']:
            np.testing.assert_allclose(s[key],expected[key],rtol=1e-6,atol=1e-8);replay=max(replay,abs(s[key]-expected[key]))
    table=table.sort_values('payout',ascending=False);table.to_csv(root/'all_model_window_rows.csv',index=False)
    np.savez_compressed(root/'daily_scores.npz',dates=np.asarray(dates),scores=scores,payout=pay,n=np.asarray(counts))
    np.savez_compressed(scratch/'full_panel_forecasts.npz',row=base.row.to_numpy(),raw=raw,routed=routed,common=mask)
    with PdfPages(root/'E238_bounded_MLP_comparison.pdf') as pdf:
        fig,ax=plt.subplots(figsize=(16,10));ax.axis('off');ax.set_title('E238 — bounded sigmoid MLP versus original MLP, ridge and LightGBM')
        cols=['role','learner','foundation','corr','mmc','payout','sharpe.p','maxdd.p','mse']
        cells=[[str(row[k]) if k in ['role','learner','foundation'] else f'{row[k]:.6f}' for k in cols] for _,row in table.iterrows()]
        t=ax.table(cellText=cells,colLabels=cols,loc='center');t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.8)
        fig.text(.04,.12,'Both input groups use cross_section/C on momentum-derived H only. Same40,652 common asset/date keys and297 dates; all180 assets per group.\nSame selected hyperparameters, scalers, rows, hidden sklearn initialization and train-loss stopping. Head + initialization changed together; no retuning.\nPayout=0.1CORR + historical-meta proxyMMC. sharpe.p is unannualized; maxdd.p uses additive payout. MSE is equal-date mean.\nPost-hoc historical comparison with inherited data-vintage/pretraining limits. Bounding mechanically restricts MSE but need not improve rank metrics.\nnan denotes an undefined metric; no dates are selectively dropped. No live/production or marginal native-feature claim.',fontsize=10)
        pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(16,10))
        for j,s in enumerate(streams):ax.plot(dates,pay[:,j].cumsum(),label=f'{s["role"]} | {s["foundation"]} | {s["learner"]}',lw=2 if s['learner']=='mlp_sigmoid' else 1)
        ax.legend();ax.grid(alpha=.2);ax.set(title='Same-sample cumulative payout',ylabel='Cumulative payout score');fig.savefig(root/'cumulative_payout.png',dpi=140,bbox_inches='tight');pdf.savefig(fig);plt.close(fig)
    for role in plan:epoch_report(root,scratch,role,record_sets[role],p,common,table[table.role.eq(role)])
    for row in table.itertuples():E.save(root/'fits'/row.tag/'COMPLETE.json',dict(task=dict(tag=row.tag,model=row.learner),source_tag=row.source_tag,reference_only=row.learner!='mlp_sigmoid'))
    E.save(root/'audit.json',dict(outcome='PASS WITH CONDITIONS',new_heads=360,common_rows=40652,dates=297,controls_replay_max_error=float(replay),
      forecast_range=[0,1],full_panel_finite=True,rank_slots_verified=True,source_predictions=sources,test_only_observation=True,
      conditions=['Head and initialization package changed together','Existing selected hyperparameters reused without retuning','Post-hoc group choice and already-used historical test sample','Inherited source-vintage/pretraining limits; no production/native-feature marginal claim']))
