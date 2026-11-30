"""E241 comparison against matched E239, sigmoid MLP, ridge and LightGBM rows."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from experiments import e241_sequence_controls as R
from src.analysis.asset_momentum import route_slots
from src.analysis.e218_ktz_report import metrics
from experiments.e239_report import paired


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    assert R.assemble()==18
    E=R.E;root=R.ROOT;plan=json.loads((root/'plan.json').read_text())
    base=pd.read_parquet(R.M.SOURCE/'momentum_baseline.parquet').sort_values(['date','ucid']).reset_index(drop=True)
    common=pd.read_parquet(root/'common_keys.parquet');mask=base.row.isin(common.row).to_numpy()
    assert mask.sum()==40652 and not base[['ucid','date']].duplicated().any()
    streams=[];cols=[];sources=[]
    for cid in R.IDS:
        config=plan[cid]['config']
        for learner in ['ridge','mlp_sigmoid','lgbm_ktz','lstm','transformer']:
            tag=f'{cid}_{learner}'
            if learner=='ridge':path=R.B.SOURCE/'fits'/config['source']/'predictions.parquet'
            elif learner=='lgbm_ktz':path=R.B.ROOT/'fits'/tag/'predictions.parquet'
            elif learner=='mlp_sigmoid':
                study='e240_remaining_sigmoid_mlp' if cid=='c04' else 'e238_bounded_mlp'
                source_tag='c04_mlp_sigmoid' if cid=='c04' else ('worst_mlp_sigmoid' if cid=='c00' else 'best_mlp_sigmoid')
                path=R.REPO/'results/reports/crypto'/study/'fits'/source_tag/'predictions.parquet'
            else:path=R.M.ROOT/'fits'/tag/'predictions.parquet'
            prediction=pd.read_parquet(path).set_index('row').prediction.reindex(base.row).to_numpy(float)
            cols.append(prediction);sources.append(dict(tag=tag,path=str(path),sha256=E.sha(path)))
            streams.append(dict(tag=tag,config=cid,foundation=config['model'],standardization=config['norm'],design='C',learner=learner,variant='reference'))
        for family in R.FAMILIES:
            for variant in R.VARIANTS:
                tag=f'{cid}_{family}_{variant}';path=root/'fits'/tag/'predictions.parquet'
                cols.append(pd.read_parquet(path).set_index('row').prediction.reindex(base.row).to_numpy(float))
                streams.append(dict(tag=tag,config=cid,foundation=config['model'],standardization=config['norm'],design='C',learner=family,variant=variant))
                sources.append(dict(tag=tag,path=str(path),sha256=E.sha(path)))
    raw=np.column_stack(cols);assert raw.shape[1]==33 and np.isfinite(raw[mask]).all()
    dates=[];daily=[];mse=[];ic=[];n=[];routed=np.empty_like(raw)
    for date,idx in base.groupby('date',sort=True).indices.items():
        for j in range(len(streams)):routed[idx,j]=route_slots(base.baseline_rank.to_numpy()[idx],raw[idx,j])
        rows=idx[mask[idx]]
        if not len(rows):continue
        y=base.loc[rows,E.TARGET].to_numpy();meta=base.loc[rows,'meta_model'].to_numpy()
        corr,mmc=E.matrix_scores(raw[rows],y,meta);daily.append(np.column_stack([corr,mmc]))
        ry=rankdata(y).astype(float);ry-=ry.mean();rx=rankdata(raw[rows],axis=0).astype(float);rx-=rx.mean(0)
        denom=np.sqrt((ry@ry)*np.sum(rx*rx,axis=0))
        ic.append(np.divide(ry@rx,denom,out=np.full(len(streams),np.nan),where=denom>0))
        mse.append(np.mean((raw[rows]-y[:,None])**2,axis=0));dates.append(date);n.append(len(rows))
    scores=np.stack(daily);assert len(dates)==297 and np.isfinite(scores).all() and np.isfinite(routed).all()
    table=pd.DataFrame(streams).assign(n_dates=297,mean_coverage=np.mean(n),rank_ic=np.mean(ic,axis=0),mse=np.mean(mse,axis=0),**metrics(scores))
    references=pd.concat([pd.read_csv(R.M.E236/'all_model_window_rows.csv'),pd.read_csv(R.M.ROOT/'all_rows.csv')]).drop_duplicates('tag').set_index('tag')
    replay=0.
    for row in table[table.variant.eq('reference')].itertuples():
        for field in ['corr','mmc','payout','sharpe.p','maxdd.p','mse']:
            a=table.set_index('tag').loc[row.tag,field]
            b=references.loc[row.tag,field];np.testing.assert_allclose(a,b,rtol=0,atol=1e-9);replay=max(replay,abs(a-b))
    pay=.1*scores[:,:,0]+scores[:,:,1];tags=[s['tag'] for s in streams]
    for reference in ['old_sequence','mlp_sigmoid']:
        ds={};ts={}
        for s in streams:
            if s['variant']=='reference':continue
            other=f'{s["config"]}_{s["learner"] if reference=="old_sequence" else "mlp_sigmoid"}'
            ds[s['tag']],ts[s['tag']]=paired(pay[:,tags.index(s['tag'])],pay[:,tags.index(other)])
        table['dpay_vs_'+reference]=table.tag.map(ds);table['t_vs_'+reference]=table.tag.map(ts)
    table=table.sort_values(['payout','tag'],ascending=[False,True]);table.to_csv(root/'all_model_window_rows.csv',index=False)
    np.savez_compressed(root/'daily_scores.npz',dates=np.asarray(dates,dtype='datetime64[ns]'),scores=scores,payout=pay,tags=np.asarray(tags),n=np.asarray(n))
    np.savez_compressed(R.SCR/'forecasts.npz',row=base.row.to_numpy(),raw=raw,routed=routed,common=mask)
    payout=pd.DataFrame(pay,index=pd.DatetimeIndex(dates,name='date'),columns=tags);payout.to_csv(root/'daily_payout.csv')
    payout.corr().to_csv(root/'daily_payout_correlation.csv')
    diag=[]
    for s in streams:
        if s['variant']=='reference':continue
        rs=[json.loads(p.read_text()) for p in (root/'fits'/s['tag']/'assets').glob('*.json')]
        diag.append(dict(tag=s['tag'],assets=len(rs),fp32_recovery_assets=sum(r.get('recovery_study') in ('E243','E244','E244_auto') for r in rs),median_refit_epochs=np.median([r['refit_epochs'] for r in rs]),
            zero_correction_share=np.mean([r['refit_epochs']==0 for r in rs]),median_optimizer_updates=np.median([r['refit_optimizer_updates'] for r in rs]),
            median_train_mse=np.median([r['final_fit_mse'] for r in rs]),median_test_pred_std=np.median([r['test_pred_std'] for r in rs])))
    training=pd.DataFrame(diag)
    training.to_csv(root/'training_summary.csv',index=False)
    pretty={'ridge':'Ridge','lgbm_ktz':'LightGBM','mlp_sigmoid':'MLP sigmoid','lstm':'LSTM','transformer':'Transformer'}
    variant_names={'reference':'original','scaled_seq':'scaled sequence','scaled_l1':'scaled L=1','mlp_residual':'MLP + temporal correction'}
    def label(s):return pretty[s['learner']]+' / '+variant_names[s['variant']]
    labels=[f'{s["foundation"]}/{s["standardization"]}: '+label(s) for s in streams]
    footer='Same 40,652 keys / 297 dates; target20; existing H standardizations and design C. Payout = 0.1 CORR + historical-meta proxy MMC.\nsharpe.p: daily payout mean/std; maxdd.p: additive payout drawdown. Historical post-hoc comparison; inherited data-vintage/pretraining limitations.\nExtra scalers use eligible fitting rows only. Temporal correction starts at zero; validation may retain the frozen sigmoid MLP. No query-label selection.'
    pdfpath=root/'E241_sequence_controls_comparison.pdf'
    with PdfPages(pdfpath) as pdf:
        def page(frame,title):
            fig,ax=plt.subplots(figsize=(16.5,11.7));ax.axis('off');ax.set_title(title,fontsize=14,pad=16)
            columns=['model','TSFM','std','corr','mmc','payout','sharpe.p','maxdd.p','mse']
            cells=[[label(r),r['foundation'],r['standardization']]+[f'{r[k]:.6f}' for k in columns[3:]] for _,r in frame.iterrows()]
            t=ax.table(cellText=cells,colLabels=columns,loc='center',cellLoc='right',colWidths=[.27,.09,.12]+[.087]*6)
            t.auto_set_font_size(False);t.set_fontsize(8);t.scale(1,1.3 if len(frame)>25 else 1.7)
            for (row,col),cell in t.get_celld().items():
                if row==0:cell.set_facecolor('#dce7f0');cell.set_text_props(weight='bold')
            fig.text(.04,.045,footer,fontsize=8);pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        page(table,'E241 — matched-input sequence controls; descending payout')
        for cid in R.IDS:page(table[table.config.eq(cid)],cid+' — all matched alternatives; descending payout')
        new=table[table.variant.ne('reference')].sort_values('payout',ascending=False)
        page(new,'E241 — new models only; descending payout')
        fig,ax=plt.subplots(figsize=(16,10));ax.axis('off');ax.set_title('Training and stopping summary — medians over assets')
        cols=['tag','assets','fp32_recovery_assets','median_refit_epochs','zero_correction_share','median_optimizer_updates','median_train_mse','median_test_pred_std']
        text=[[str(r['tag'])]+[f'{r[k]:.5g}' for k in cols[1:]] for _,r in training.iterrows()]
        t=ax.table(cellText=text,colLabels=cols,loc='center');t.auto_set_font_size(False);t.set_fontsize(7.5);t.scale(1,1.8)
        fig.text(.04,.06,'Zero epochs are valid only for the residual variant: the existing sigmoid MLP is retained exactly. Training MSE is in-sample.\nEpochs and optimizer updates describe different compute quantities; query labels do not select either.',fontsize=9)
        pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        for cid in R.IDS:
            fig,ax=plt.subplots(figsize=(16,10))
            for j,s in enumerate(streams):
                if s['config']==cid:ax.plot(dates,pay[:,j].cumsum(),label=label(s))
            ax.set(title=cid+' — cumulative payout',ylabel='Cumulative payout score',xlabel='Score date');ax.grid(alpha=.2);ax.legend(fontsize=9,ncol=2)
            fig.savefig(root/f'{cid}_cumulative_payout.png',dpi=130,bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        fig,ax=plt.subplots(figsize=(17,15));im=ax.imshow(payout.corr(),vmin=-1,vmax=1,cmap='RdBu_r')
        ax.set_xticks(range(len(tags)),labels,rotation=90,fontsize=6);ax.set_yticks(range(len(tags)),labels,fontsize=6)
        ax.set_title('Correlation of daily payouts (not cumulative)');fig.colorbar(im,ax=ax,shrink=.7)
        pdf.savefig(fig,bbox_inches='tight');fig.savefig(root/'daily_payout_correlation.png',dpi=130,bbox_inches='tight');plt.close(fig)
        frame=new[['tag','dpay_vs_old_sequence','t_vs_old_sequence','dpay_vs_mlp_sigmoid','t_vs_mlp_sigmoid']]
        fig,ax=plt.subplots(figsize=(16,10));ax.axis('off');ax.set_title('Paired daily payout differences — Newey–West lag20')
        cells=[[r.tag]+[f'{r[k]:.6f}' for k in frame.columns[1:]] for _,r in frame.iterrows()]
        t=ax.table(cellText=cells,colLabels=list(frame.columns),loc='center');t.auto_set_font_size(False);t.set_fontsize(8);t.scale(1,1.7)
        fig.text(.04,.08,'Positive deltas favor the new model. Descriptive paired comparisons on an already examined sample; no new-holdout claim.',fontsize=10)
        pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    E.save(root/'audit.json',dict(outcome='PASS WITH CONDITIONS',source_predictions=sources,source_plan_sha256=E.sha(root/'plan.json'),
        rows=40652,dates=297,reference_metric_replay_max_error=replay,routing='finite full panel; uncovered ranks and covered rank-slot set preserved',
        conditions=['Historical post-hoc learner comparison on existing holdout','Inherited source-vintage/pretraining limitations','Input scaling and column filtering are a joint treatment','Residual selection baseline fitted on train only; final source baseline frozen','Numerically failed FP16 fits recovered in FP32 under E243/E244; counts retained per portfolio']))
    E.save(root/'status.json',dict(stage='complete',completed_portfolios=18,completed_asset_fits=3240,time=time.time()))
    E.save(root/'COMPLETE.json',dict(experiment='E241',models=18,reference_models=15,rows=40652,dates=297,report=str(pdfpath),time=time.time()))
