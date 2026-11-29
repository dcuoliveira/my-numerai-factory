"""E237: artifact-based diagnostics; no invented epoch histories or new training."""
import os,sys,json,time,socket
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO),str(REPO/'experiments')]
from experiments import e206_momentum3_tsfm as E
from src.analysis.mlp_snapshot_diagnostics import raw_affine,prediction_stats,parameter_count,pearson
ROOT=REPO/'results/reports/crypto/e237_mlp_diagnostics'
SCR=Path('/scratch/danielco/e237_mlp_diagnostics')
SOURCE=REPO/'results/reports/crypto/e218_asset_ktz_states'
SOURCE_SCR=Path('/scratch/danielco/e218_asset_ktz_states')
RESULTS=REPO/'results/reports/crypto/e236_e218_completed_heads'


def reconstruct(role,row,p,config):
    root=ROOT/role;root.mkdir(parents=True,exist_ok=True)
    artifact=root/'reconstruction.json'
    if artifact.exists():
        info=json.loads(artifact.read_text());assert info['tag']==row.tag
        return pd.read_parquet(root/'row_diagnostics.parquet'),pd.read_csv(root/'asset_diagnostics.csv'),info
    directory=SOURCE/'fits'/row.tag
    records={path.stem:json.loads(path.read_text()) for path in sorted((directory/'assets').glob('*.json'))}
    assert len(records)==180
    assets=list(records);column={a:i for i,a in enumerate(assets)}
    path=SOURCE_SCR/'inputs'/config['id']/'final.npy';phi=np.load(path,mmap_mode='r');width=phi.shape[1]
    assert width%len(config['vocabulary'])==0;q=width//len(config['vocabulary'])
    weights=np.zeros((width,len(assets)),float);bias=np.zeros(len(assets));summaries=[];sources=[];context=[];choices=[]
    for j,asset in enumerate(assets):
        record=records[asset];model_path=SOURCE_SCR/'models'/row.tag/f'asset_{asset}.joblib'
        state=joblib.load(model_path);coef,intercept,stdcoef=raw_affine(state,width)
        weights[:,j]=coef;bias[j]=intercept
        part=p[(p.ucid.astype(str)==asset)&p.test].iloc[:3]
        query=np.asarray(phi[part.step.to_numpy()],float)
        np.testing.assert_allclose(query@coef+intercept,state['estimator'].predict(query[:,state['columns']]),rtol=1e-7,atol=1e-7)
        std=np.zeros(width);std[state['columns']]=stdcoef
        energy=np.sum(std.reshape(len(config['vocabulary']),q)**2,axis=1);total=energy.sum()
        context.append(energy/total if total else energy)
        own=config['vocabulary'].index(asset) if asset in config['vocabulary'] else None
        pars=record['selected']['parameters'];hidden=pars['mlp__hidden_layer_sizes'];params=parameter_count(len(state['columns']),hidden)
        summaries.append(dict(asset=asset,symbol=p.loc[p.ucid.astype(str).eq(asset),'symbol'].iloc[-1],n_train=record['n_train'],n_validation=record['n_validation'],n_final=record['n_final'],
           columns=record['columns'],input_columns=width,trainable_parameters=params,effective_parameters=len(state['columns'])+1,parameters_per_training_row=params/record['n_final'],
           selected_validation_mse=record['selected']['mse'],learning_rate=pars['mlp__learning_rate_init'],alpha=pars['mlp__alpha'],architecture=' x '.join(map(str,hidden)),
           effective_final_batch=min(record['n_final'],pars['mlp__batch_size']),fit_seconds=record['seconds'],standardized_effective_norm=float(np.linalg.norm(stdcoef)),raw_effective_norm=float(np.linalg.norm(coef)),
           own_context_energy=float(energy[own]/total) if own is not None and total else 0))
        for ci,candidate in enumerate(record['choices']):choices.append(dict(asset=asset,candidate=ci+1,validation_mse=candidate.get('mse',np.nan),selected=candidate['parameters']==pars,error=candidate.get('error')))
        sources.append(dict(asset=asset,checkpoint=str(model_path),sha256=E.sha(model_path)))
        if j%10==0:E.save(ROOT/'progress.json',dict(role=role,stage='loading_saved_heads',loaded=j+1,total=180,time=time.time()))
    projected=np.empty((len(phi),len(assets)),float)
    for start in range(0,len(phi),64):
        stop=min(len(phi),start+64);projected[start:stop]=np.asarray(phi[start:stop],float)@weights+bias
        E.save(ROOT/'progress.json',dict(role=role,stage='reconstructing_final_predictions',steps=stop,total=len(phi),time=time.time()))
    del weights
    index=p.ucid.astype(str).map(column);known=index.notna().to_numpy();prediction=np.full(len(p),np.nan)
    prediction[known]=projected[p.step.to_numpy()[known],index[known].to_numpy(int)]
    original_path=directory/'predictions.parquet';original=pd.read_parquet(original_path);valid=original.prediction.notna()
    ids=original.loc[valid,'row'].to_numpy(int);expected=original.loc[valid,'prediction'].to_numpy()
    np.testing.assert_allclose(prediction[ids],expected,rtol=1e-6,atol=1e-6)
    replay=float(np.max(np.abs(prediction[ids]-expected)))
    common=pd.read_parquet(RESULTS/'common_keys.parquet',columns=['row']).row.to_numpy()
    test=np.zeros(len(p),bool);test[common]=True;assert len(common)==40652
    train=np.zeros(len(p),bool)
    for asset,record in records.items():train[record['final_rows']]=True
    assert not (train&test).any() and np.isfinite(prediction[train|test]).all()
    out=p.loc[train|test,['row','ucid','symbol','date',E.TARGET,'meta_model']].copy()
    out['prediction']=prediction[train|test];out['sample']=np.where(train[train|test],'final-fit training','common test')
    out.to_parquet(root/'row_diagnostics.parquet',index=False)
    stats=pd.DataFrame(summaries)
    for asset in assets:
        for label,sel in [('train',train),('test',test)]:
            mask=sel&p.ucid.astype(str).eq(asset).to_numpy()
            if not mask.any():continue
            values=prediction_stats(p.loc[mask,E.TARGET],prediction[mask])
            for name,value in values.items():stats.loc[stats.asset.eq(asset),label+'_'+name]=value
    stats.to_csv(root/'asset_diagnostics.csv',index=False);pd.DataFrame(choices).to_csv(root/'candidate_validation.csv',index=False)
    pd.DataFrame(dict(context_asset=config['vocabulary'],mean_standardized_weight_energy=np.mean(context,axis=0))).to_csv(root/'context_weight_energy.csv',index=False)
    info=dict(tag=row.tag,role=role,checkpoint_sources=sources,input_matrix=str(path),input_matrix_sha256=E.sha(path),source_prediction_sha256=E.sha(original_path),
       source_panel_sha256=E.sha(SOURCE/'panel.parquet'),max_prediction_replay_error=replay,heads=180,training_rows=int(train.sum()),test_rows=int(test.sum()),width=width,
       diagnostic_mode='Existing artifacts and exact final-inference reconstruction only; no training replay',
       missing_history=['epoch losses','original layer weights','gradient norms','optimizer state','original n_iter','epoch snapshots'],
       pipeline_parity='Affine inverse-scaler versus frozen native pipeline on three test-date inputs per asset; all stored finite forecasts verified')
    E.save(artifact,info)
    return out,stats,info


def generate(role,row,p,config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from src.analysis.e218_ktz_report import metrics
    root=ROOT/role
    frame,stats,info=reconstruct(role,row,p,config)
    frame['date']=pd.to_datetime(frame.date);stats['asset']=stats.asset.astype(str)
    # Confirm surprising training errors independently of the batched projection.
    check_path=root/'native_training_checks.json'
    if not check_path.exists():
        phi=np.load(info['input_matrix'],mmap_mode='r');checks=[]
        ordered=stats.sort_values('train_mse')
        for k in [0,len(ordered)//2,len(ordered)-1]:
            asset=ordered.iloc[k].asset
            record=json.loads((SOURCE/'fits'/row.tag/'assets'/f'{asset}.json').read_text())
            ids=np.asarray(record['final_rows'],int)[np.linspace(0,len(record['final_rows'])-1,12,dtype=int)]
            state=joblib.load(SOURCE_SCR/'models'/row.tag/f'asset_{asset}.joblib')
            query=np.asarray(phi[p.loc[ids,'step'].to_numpy()],float)[:,state['columns']]
            native=state['estimator'].predict(query)
            projected=frame.set_index('row').loc[ids,'prediction'].to_numpy()
            np.testing.assert_allclose(native,projected,rtol=1e-7,atol=1e-7)
            checks.append(dict(asset=asset,rows=ids.tolist(),max_error=float(np.max(np.abs(native-projected)))))
        E.save(check_path,dict(assets=checks,selection='Low/median/high training-MSE assets; 12 training rows each'))
    train=frame[frame['sample'].eq('final-fit training')];test=frame[frame['sample'].eq('common test')]
    daily=[];scored=[]
    for date,g in test.groupby('date',sort=True):
        c,m=E.matrix_scores(g.prediction.to_numpy()[:,None],g[E.TARGET].to_numpy(),g.meta_model.to_numpy())
        s=prediction_stats(g[E.TARGET],g.prediction);s.update(date=date,corr=c[0],mmc=m[0],payout=.1*c[0]+m[0]);daily.append(s);scored.append([c[0],m[0]])
    daily=pd.DataFrame(daily).set_index('date');assert len(daily)==297
    actual=metrics(np.array(scored)[:,None,:])
    for name in ['corr','mmc','payout','sharpe.p','maxdd.p']:np.testing.assert_allclose(actual[name][0],row[name],rtol=1e-6,atol=1e-8)
    daily.to_csv(root/'daily_test_diagnostics.csv')
    train_summary=prediction_stats(train[E.TARGET],train.prediction);test_summary=prediction_stats(test[E.TARGET],test.prediction)
    choices=pd.read_csv(root/'candidate_validation.csv');context=pd.read_csv(root/'context_weight_energy.csv')
    ridge=pd.read_csv(RESULTS/'daily_payout.csv',parse_dates=['date']).set_index('date')[config['id']+'_ridge'].reindex(daily.index)
    target_labels=['final-fit training','common test'];colors=['#2878c7','#ec6b38']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'figure.facecolor':'white','axes.facecolor':'white'})
    title=f'E237 — {role.upper()} E236 MLP: {row.foundation} / {row.standardization} / C'
    file=root/f'E237_{role}_MLP_{row.foundation}_{row.standardization}_C.pdf'
    def heading(fig,subtitle):
        fig.suptitle(title,fontsize=16,x=.055,ha='left',y=.985)
        fig.text(.055,.948,subtitle,fontsize=10,color='#555')
    def footer(fig,text):fig.text(.055,.018,text,fontsize=8,color='#555')
    def save(fig,pdf,name):
        fig.savefig(root/(name+'.png'),dpi=110,bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    def scat(ax,data,color,label,seed=237):
        sample=data.sample(min(10000,len(data)),random_state=seed)
        ax.scatter(sample[E.TARGET],sample.prediction,s=3,alpha=.18,color=color,rasterized=True)
        ax.plot([0,1],[0,1],color='black',lw=1,label='Identity reference')
        ax.set(xlabel='Stored target (five bins)',ylabel='Raw prediction',title=label,yscale='symlog');ax.set_xlim(-.05,1.05)
    with PdfPages(file) as pdf:
        fig=plt.figure(figsize=(16.5,11.7));heading(fig,'180 independent per-asset identity MLPs; 297 common test dates; best/worst defined by E236 mean payout.')
        text=(f'E236: CORR {row["corr"]:.6f} | MMC {row.mmc:.6f} | payout {row.payout:.6f} | sharpe.p {row["sharpe.p"]:.6f} | maxdd.p {row["maxdd.p"]:.6f}\n'
          f'Inputs: {info["width"]:,} flattened H coordinates before per-asset constant removal. Median factorized parameters: {stats.trainable_parameters.median():,.0f}.\n'
          f'Final-fit training rows: {len(train):,}; common test rows: {len(test):,}. Final-fit training includes the former validation period.\n'
          'Recorded: candidate validation MSE, chosen hyperparameters, fitted scalers and exact final effective affine weights.\n'
          'Not recorded: epoch losses, gradient norms, hidden-layer weights, optimizer state, actual stopping epoch or intermediate snapshots.\n'
          'These are post-hoc final-model diagnostics. Calendar curves below are not learning curves, and training results are in-sample.\n'
          'Identity activations make the final map affine; factorized optimization and regularization differ from ridge. No GRU gates or clipping applied.')
        fig.text(.055,.865,text,va='top',linespacing=1.6,fontsize=10)
        gs=fig.add_gridspec(2,2,left=.07,right=.96,top=.62,bottom=.09,hspace=.4,wspace=.25)
        ax=fig.add_subplot(gs[0,0]);ax.boxplot([stats.train_mse,stats.test_mse],tick_labels=['Final-fit training','Common test'],showfliers=True);ax.set(yscale='log',ylabel='Per-asset data MSE',title='1 · Data error across all 180 models (not optimizer loss)')
        ax=fig.add_subplot(gs[0,1]);ax.scatter(stats.train_pearson,stats.test_pearson,s=16,alpha=.6);ax.plot([-1,1],[-1,1],c='gray',ls='--');ax.set(xlabel='Training Pearson r',ylabel='Test Pearson r',title='2 · Same-asset target agreement')
        ax=fig.add_subplot(gs[1,0]);ax.plot(daily.index,daily['corr'].rolling(30,min_periods=10).mean(),label='MLP Numerai CORR');ax.plot(daily.index,daily.pearson.rolling(30,min_periods=10).mean(),label='MLP raw Pearson');ax.axhline(0,c='gray',lw=.8);ax.legend(fontsize=8);ax.set(title='3 · Test correlation — trailing 30 score dates',ylabel='Correlation')
        ax=fig.add_subplot(gs[1,1]);ax.plot(daily.index,daily.payout.cumsum(),label='MLP');ax.plot(daily.index,ridge.cumsum(),label='Matching ridge',ls='--');ax.legend();ax.set(title='4 · Same-sample cumulative payout',ylabel='Cumulative payout score')
        footer(fig,'Historical source-vintage/pretraining limits remain. Payout is 0.1 Numerai CORR + historical-meta proxy MMC; these are not price returns.')
        save(fig,pdf,'01_overview')

        fig,axes=plt.subplots(2,3,figsize=(16.5,11.7));heading(fig,'Prediction range, calibration and residuals — original unbounded outputs, no clipping or target rescaling.')
        fig.subplots_adjust(top=.88,bottom=.09,hspace=.36,wspace=.3)
        scat(axes[0,0],train,colors[0],'Final-fit training: fixed sample ≤10,000 rows')
        scat(axes[0,1],test,colors[1],'Common test: fixed sample ≤10,000 rows')
        scatter_limit=max(1,float(frame.prediction.abs().max()))*1.05
        for axis in axes[0,:2]:axis.set_ylim(-scatter_limit,scatter_limit)
        for data,color,label in zip([train,test],colors,target_labels):
            g=data.groupby(E.TARGET).prediction
            summary=g.quantile([.1,.5,.9]).unstack()
            axes[0,2].plot(summary.index,summary[.5],marker='o',color=color,label=label)
            axes[0,2].fill_between(summary.index,summary[.1],summary[.9],color=color,alpha=.15)
        axes[0,2].plot([0,1],[0,1],c='black',ls='--');axes[0,2].set(title='Calibration: median and 10–90% range',xlabel='Target bin',ylabel='Raw prediction',yscale='symlog');axes[0,2].legend(fontsize=8)
        bins=np.r_[-np.geomspace(100000,.01,100),0,np.geomspace(.01,100000,100)]
        for data,color,label in zip([train,test],colors,target_labels):
            residual=data.prediction.to_numpy()-data[E.TARGET].to_numpy()
            # Data-driven symmetric bins retain every observed tail.
            maximum=max(1,float(np.max(np.abs(frame.prediction-frame[E.TARGET]))))
            b=np.r_[-np.geomspace(maximum,.001,90),0,np.geomspace(.001,maximum,90)]
            axes[1,0].hist(residual,bins=b,histtype='step',density=False,weights=np.ones(len(residual))/len(residual),color=color,label=label)
        axes[1,0].set(xscale='symlog',yscale='log',title='Residual tails — fraction per bin',xlabel='Prediction − target');axes[1,0].legend(fontsize=8)
        axes[1,1].plot(daily.index,daily.prediction_std,label='Prediction std');axes[1,1].plot(daily.index,daily.target_std,label='Target std',ls='--');axes[1,1].set(yscale='log',title='Test prediction spread by date',ylabel='Standard deviation');axes[1,1].legend()
        axes[1,2].plot(daily.index,100*daily.outside_target_range);axes[1,2].set(title='Test predictions outside target range [0,1]',ylabel='Percent of covered assets',ylim=(0,100))
        footer(fig,f'Pooled training data MSE={train_summary["mse"]:.6g}; pooled test data MSE={test_summary["mse"]:.6g}. Pooled row weights differ from E236 equal-date MSE={row.mse:.6g}.')
        save(fig,pdf,'02_prediction_diagnostics')

        fig=plt.figure(figsize=(18,11.7));heading(fig,'Fixed model, changing calendar inputs — adaptations of the supplied snapshot/spread/agreement/movement panels.')
        gs=fig.add_gridspec(2,5,left=.055,right=.97,top=.87,bottom=.1,hspace=.45,wspace=.3)
        snapshots=daily.index[np.linspace(0,len(daily)-1,5,dtype=int)]
        cohort=set.intersection(*[set(test.loc[test.date.eq(d),'ucid'].astype(str)) for d in snapshots])
        snapshot_limit=max(1,float(test.loc[test.date.isin(snapshots)&test.ucid.astype(str).isin(cohort),'prediction'].abs().max()))*1.05
        for j,d in enumerate(snapshots):
            g=test[test.date.eq(d)&test.ucid.astype(str).isin(cohort)]
            ax=fig.add_subplot(gs[0,j]);scat(ax,g,colors[1],str(d.date())+f'\nr={pearson(g[E.TARGET],g.prediction):.3f}')
            ax.set_ylim(-snapshot_limit,snapshot_limit)
            if j:ax.set_ylabel('')
        pivot=test.pivot(index='date',columns='ucid',values='prediction').dropna(axis=1)
        assert pivot.shape[1]>=10
        movement=np.sqrt(np.mean(np.diff(pivot.to_numpy(),axis=0)**2,axis=1))/np.maximum(pivot.iloc[:-1].std(axis=1,ddof=0).to_numpy(),1e-12)
        a=fig.add_subplot(gs[1,:2]);a.plot(daily.index,daily.prediction_std/daily.target_std);a.set(yscale='log',title='Prediction spread ÷ target spread',ylabel='Test per-date ratio')
        a=fig.add_subplot(gs[1,2:4]);a.plot(daily.index,daily.pearson);a.axhline(0,c='gray',lw=.7);a.set(title='Agreement on all common test rows',ylabel='Raw Pearson r')
        a=fig.add_subplot(gs[1,4]);a.plot(pivot.index[1:],movement);a.set(yscale='symlog',title='Calendar movement\nfixed-cohort predictions',ylabel='RMS change ÷ prior spread')
        from matplotlib.dates import AutoDateLocator,DateFormatter
        a.xaxis.set_major_locator(AutoDateLocator(minticks=2,maxticks=3));a.xaxis.set_major_formatter(DateFormatter('%b\n%Y'))
        footer(fig,f'Snapshot panels use shared y limits and the same {len(cohort)} assets on all five dates. Movement uses {pivot.shape[1]} assets present on every test date.\nChanges reflect new inputs to a fixed final model, not optimizer updates or training instability. Target20 is the only output; dates are not epochs.')
        save(fig,pdf,'03_calendar_snapshots')

        fig,axes=plt.subplots(2,3,figsize=(16.5,11.7));heading(fig,'Saved selection evidence and effective affine weights — layerwise gradients/singular values cannot be recovered.')
        fig.subplots_adjust(top=.87,bottom=.11,hspace=.38,wspace=.35)
        groups=[choices.loc[choices.candidate.eq(k),'validation_mse'].dropna() for k in range(1,5)]
        axes[0,0].boxplot(groups,tick_labels=['1','2','3','4'],showfliers=True);axes[0,0].set(yscale='log',title='Four original candidates: validation data MSE',xlabel='Frozen candidate ID (same for all assets)')
        selected=choices.loc[choices.selected].groupby('candidate').size();axes[0,1].bar(selected.index,selected.values);axes[0,1].set(title='Candidate selected per asset',xlabel='Candidate ID',ylabel='Asset count',xticks=[1,2,3,4])
        axes[0,2].scatter(stats.n_final,stats.trainable_parameters,s=14,alpha=.6);axes[0,2].set(yscale='log',title='Factorized parameter count versus training rows',xlabel='Final-fit training observations',ylabel='Trainable parameters including biases')
        axes[1,0].scatter(stats.standardized_effective_norm,stats.test_mse,s=14,alpha=.6);axes[1,0].set(xscale='log',yscale='log',title='Effective coefficient norm versus test MSE',xlabel='L2 norm in native scaled feature space',ylabel='Per-asset test data MSE')
        top=context.nlargest(10,'mean_standardized_weight_energy').iloc[::-1]
        axes[1,1].barh(top.context_asset.astype(str),100*top.mean_standardized_weight_energy);axes[1,1].set(title='Top context assets by effective weight energy',xlabel='Mean percentage across 180 models',ylabel='Context UCID')
        axes[1,2].hist(100*stats.own_context_energy,bins=20);axes[1,2].set(title='Predicted asset’s own context weight share',xlabel='Percent of standardized coefficient energy',ylabel='Asset count')
        footer(fig,'Validation losses describe the original selection-stage fits, not the later final refit. Coefficient energy is descriptive, not causal importance.\nThe optimizer’s original hidden-factor penalty, gradient norms, clipping frequency, stopping epoch and spectral layer norms were not retained.')
        save(fig,pdf,'04_selection_and_weights')

        fig,ax=plt.subplots(figsize=(16.5,11.7));heading(fig,'Measured summary and interpretation limits — all 180 asset models are included.')
        ax.axis('off')
        rows=[]
        for key,label in [('n','Observations'),('mse','Pooled data MSE'),('mae','Pooled absolute error'),('r2','Pooled R²'),('pearson','Pooled raw Pearson'),('prediction_std','Prediction standard deviation'),('target_std','Target standard deviation'),('outside_target_range','Fraction predictions outside [0,1]'),('max_abs_prediction','Largest absolute prediction')]:
            rows.append([label,f'{train_summary[key]:,.6g}',f'{test_summary[key]:,.6g}'])
        t=ax.table(cellText=rows,colLabels=['Diagnostic','Final-fit training (in-sample)','Original common test'],loc='upper center',bbox=[.03,.52,.94,.36],cellLoc='right');t.auto_set_font_size(False);t.set_fontsize(10)
        text=(f'Selected learning rates: '+', '.join(f'{v:g} ({n} assets)' for v,n in stats.learning_rate.value_counts().items())+'\n'
          +'Selected hidden widths: '+', '.join(f'{v} ({n} assets)' for v,n in stats.architecture.value_counts().items())+'\n'
          +f'Effective final batch sizes: {int(stats.effective_final_batch.min())}–{int(stats.effective_final_batch.max())}; median parameters/row: {stats.parameters_per_training_row.median():,.0f}.\n'
          +'Original sklearn settings: Adam, identity activations, max_iter=200, seed=0; actual epoch count was not recorded.\n'
          +f'Native pipeline/affine reconstruction verified; maximum source forecast discrepancy {info["max_prediction_replay_error"]:.3g}.\n\n'
          +f'Measured training MSE={train_summary["mse"]:.4g}; target variance={train_summary["target_std"]**2:.4g}: errors are large even on training data.\n'
          +'Rank-based payout and raw prediction calibration measure different properties; positive payout does not imply low MSE.\n'
          +'Large errors or output ranges alone cannot establish gradient explosions, overfitting onset, or inadequate epochs.\n'
          +'Original epoch loss/gradient traces would require a separately labelled instrumented training replay.\n'
          +'Selection-stage validation includes a different fit than the final model; final-fit validation-period outputs are in-sample.\n'
          +'Best/worst were chosen after viewing the same historical E236 sample; labels do not imply future performance.\n'
          +'Inherited source-vintage/pretraining limitations remain; no production or native-feature marginal claim is made.')
        ax.text(.04,.46,text,transform=ax.transAxes,va='top',fontsize=10,linespacing=1.7)
        footer(fig,'Source: E218 saved per-asset checkpoints and row IDs; E236 exact common sample and historical results. Diagnostic artifacts contain provenance and full per-asset tables.')
        save(fig,pdf,'05_summary')
    E.save(root/'summary.json',dict(tag=row.tag,role=role,train=train_summary,test=test_summary,e236=row.to_dict(),pdf=str(file),fixed_calendar_cohort=pivot.shape[1],snapshot_cohort=len(cohort)))
    E.save(root/'audit.json',dict(outcome='PASS WITH CONDITIONS',source_forecast_parity=True,e236_metrics_parity=True,heads=180,gradient_epoch_data_available=False,conditions=['Final-fit training metrics are in-sample, including former validation','No conclusions about epoch trajectories, gradients or optimizer stability','Inherited source-vintage/pretraining limits and post-hoc best/worst selection']))
    E.save(ROOT/'fits'/role/'COMPLETE.json',dict(task=dict(tag=role,model='mlp_ktz'),reference_only=True,pdf=str(file)))
    print(role,file,train_summary,test_summary,flush=True)


def main():
    ROOT.mkdir(parents=True,exist_ok=True);SCR.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(RESULTS/'all_model_window_rows.csv');mlp=table[table.learner.eq('mlp_ktz')].sort_values('payout',ascending=False)
    p=pd.read_parquet(SOURCE/'panel.parquet');assert np.array_equal(p.row,np.arange(len(p)))
    configs={c['id']:c for c in json.loads((SOURCE/'plan.json').read_text())}
    E.save(ROOT/'run.json',dict(host=socket.gethostname(),source_results_hash=E.sha(RESULTS/'all_model_window_rows.csv'),roles={'best':mlp.iloc[0].tag,'worst':mlp.iloc[-1].tag},training_replayed=False))
    for role,row in [('best',mlp.iloc[0]),('worst',mlp.iloc[-1])]:generate(role,row,p,configs[row.tag.split('_')[0]])
    selected=pd.DataFrame([mlp.iloc[0],mlp.iloc[-1]]).copy()
    selected['source_tag']=selected.tag;selected['tag']=['best','worst'];selected['n_dates']=selected.score_dates
    selected.to_csv(ROOT/'all_model_window_rows.csv',index=False)
    E.save(ROOT/'COMPLETE.json',dict(reports=2,assets_analyzed=360,training_replayed=False,time=time.time()))
    E.save(ROOT/'progress.json',dict(stage='complete',reports=2,time=time.time()))


if __name__=='__main__':main()
