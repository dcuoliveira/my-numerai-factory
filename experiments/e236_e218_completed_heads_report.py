"""E236: compare E218 MLP/LGB, seven E206 ridges and E238/E240 sigmoid MLPs."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO),str(REPO/'experiments')]
from experiments import e206_momentum3_tsfm as E
from src.analysis.asset_momentum import route_slots
from src.analysis.e218_ktz_report import metrics

ROOT=REPO/'results/reports/crypto/e236_e218_completed_heads'
SOURCE=REPO/'results/reports/crypto/e206_momentum3_tsfm'
HEADS=REPO/'results/reports/crypto/e218_asset_ktz_states'
SCR=Path('/scratch/danielco/e236_e218_completed_heads')
FAMILIES=['ridge','mlp_ktz','lgbm_ktz']
SIGMOID=REPO/'results/reports/crypto/e238_bounded_mlp'
REPORT_FAMILIES=FAMILIES+['mlp_sigmoid']
ARCHIVE=ROOT/'archive/pre_sigmoid_20261129'


def main(additional_sigmoid=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    ROOT.mkdir(parents=True,exist_ok=True);SCR.mkdir(parents=True,exist_ok=True)
    # Keep the original report and score arrays for exact replay and review.
    if not ARCHIVE.exists():
        ARCHIVE.mkdir(parents=True)
        for path in ROOT.iterdir():
            if path.is_file():shutil.copy2(path,ARCHIVE/path.name)
        shutil.copy2(SCR/'forecasts.npz',ARCHIVE/'forecasts.npz')
    previous=np.load(ARCHIVE/'daily_scores.npz')
    previous_forecasts=np.load(ARCHIVE/'forecasts.npz')
    configs=json.loads((HEADS/'plan.json').read_text())
    base=pd.read_parquet(SOURCE/'momentum_baseline.parquet').sort_values(['date','ucid']).reset_index(drop=True)
    assert base.row.is_unique and not base[['ucid','date']].duplicated().any()
    streams=[];columns=[];provenance=[]
    for c in configs:
        for family in FAMILIES:
            tag=c['id']+'_'+family
            directory=SOURCE/'fits'/c['source'] if family=='ridge' else HEADS/'fits'/tag
            assert (directory/'COMPLETE.json').exists(),directory
            path=directory/'predictions.parquet';frame=pd.read_parquet(path)
            assert frame.row.is_unique and set(frame.row)<=set(base.row)
            columns.append(frame.set_index('row').prediction.reindex(base.row).to_numpy(float))
            streams.append(dict(tag=tag,learner=family,foundation=c['model'],standardization=c['norm'],design='C'))
            provenance.append(dict(tag=tag,source=str(path),sha256=E.sha(path)))
    # Append only; E239 consumes the original 21 forecast columns in this order.
    sigmoid_plan=json.loads((SIGMOID/'plan.json').read_text())
    sigmoid_tags={}
    sigmoid_entries=[dict(root=str(SIGMOID),config=sigmoid_plan[role]['config'],source_tag=role+'_mlp_sigmoid') for role in ['best','worst']]
    if additional_sigmoid is None:
        extension=REPO/'results/reports/crypto/e240_remaining_sigmoid_mlp'
        additional_sigmoid=[]
        if (extension/'COMPLETE.json').exists():
            extension_plan=json.loads((extension/'plan.json').read_text())
            additional_sigmoid=[dict(root=str(extension),config=item['config'],source_tag=cid+'_mlp_sigmoid') for cid,item in extension_plan.items()]
    sigmoid_entries+=list(additional_sigmoid)
    assert len({entry['config']['id'] for entry in sigmoid_entries})==len(sigmoid_entries)
    for entry in sigmoid_entries:
        c=entry['config'];tag=c['id']+'_mlp_sigmoid'
        source_tag=entry['source_tag'];source_root=Path(entry['root']);directory=source_root/'fits'/source_tag
        assert (directory/'COMPLETE.json').exists(),directory
        path=directory/'predictions.parquet';frame=pd.read_parquet(path)
        assert frame.row.is_unique and set(frame.row)<=set(base.row)
        values=frame.set_index('row').prediction.reindex(base.row).to_numpy(float)
        assert np.all((values[np.isfinite(values)]>=0)&(values[np.isfinite(values)]<=1))
        columns.append(values)
        streams.append(dict(tag=tag,learner='mlp_sigmoid',foundation=c['model'],standardization=c['norm'],design='C'))
        provenance.append(dict(tag=tag,source=str(path),sha256=E.sha(path)))
        sigmoid_tags[tag]=(source_root,source_tag)
    raw=np.column_stack(columns);nmodels=len(streams);assert nmodels==21+len(sigmoid_entries)
    np.testing.assert_array_equal(base.row.to_numpy(),previous_forecasts['row'])
    np.testing.assert_array_equal(raw[:,:21],previous_forecasts['raw'])
    mask_path=Path('/scratch/danielco/e206_momentum3_tsfm/portfolios')/configs[0]['source']/'common'
    old=pd.read_parquet(mask_path,columns=['row','eligible']);assert old.row.is_unique
    selected=base.row.isin(old.loc[old.eligible,'row']).to_numpy()
    np.testing.assert_array_equal(selected,previous_forecasts['common'])
    assert selected.sum()==40652 and np.isfinite(raw[selected]).all()
    assert np.isfinite(base.loc[selected,[E.TARGET,'meta_model']].to_numpy()).all()
    base.loc[selected,['row','ucid','symbol','date',E.TARGET,'meta_model']].to_parquet(ROOT/'common_keys.parquet',index=False)
    coverage=base[['row','ucid','date']].copy();coverage['common']=selected
    for j,s in enumerate(streams):coverage[s['tag']]=np.isfinite(raw[:,j])
    coverage.to_parquet(ROOT/'coverage.parquet',index=False)
    dates=[];scores=[];mse=[];ics=[];counts=[];routed=np.empty_like(raw);full=[]
    replay=0.
    references={c['id']:pd.read_parquet(SOURCE/'scores'/f'{c["source"]}_common.parquet').set_index('date') for c in configs}
    for date,indices in base.groupby('date',sort=True).indices.items():
        for j in range(nmodels):routed[indices,j]=route_slots(base.baseline_rank.to_numpy()[indices],raw[indices,j])
        b=base.iloc[indices];valid=np.isfinite(b[E.TARGET].to_numpy())&np.isfinite(b.meta_model.to_numpy())
        if valid.sum()>=10:
            cc,mm=E.matrix_scores(routed[indices][valid],b.loc[valid,E.TARGET].to_numpy(),b.loc[valid,'meta_model'].to_numpy())
            for j,s in enumerate(streams):full.append(dict(date=date,tag=s['tag'],corr=cc[j],mmc=mm[j],payout=.1*cc[j]+mm[j]))
        rows=indices[selected[indices]]
        if not len(rows):continue
        y=base.loc[rows,E.TARGET].to_numpy();meta=base.loc[rows,'meta_model'].to_numpy()
        c,m=E.matrix_scores(raw[rows],y,meta)
        for j,s in enumerate(streams):
            if s['learner']!='ridge':continue
            ref=references[s['tag'].split('_')[0]].loc[date]
            assert int(ref['n'])==len(rows)
            expected=ref[['corr','mmc']].to_numpy(float)
            np.testing.assert_allclose([c[j],m[j]],expected,rtol=1e-6,atol=1e-8)
            replay=max(replay,float(np.max(np.abs(np.array([c[j],m[j]])-expected))))
        ry=rankdata(y).astype(float);ry-=ry.mean()
        rx=rankdata(raw[rows],axis=0).astype(float);rx-=rx.mean(0)
        denominator=np.sqrt((ry@ry)*np.sum(rx*rx,axis=0))
        ic=np.divide(ry@rx,denominator,out=np.full(nmodels,np.nan),where=denominator>0)
        dates.append(date);scores.append(np.column_stack([c,m]));mse.append(np.mean((raw[rows]-y[:,None])**2,axis=0));ics.append(ic);counts.append(len(rows))
    assert len(dates)==297 and np.isfinite(routed).all()
    scores=np.stack(scores);assert np.isfinite(scores).all()
    previous_dates=pd.to_datetime(pd.read_csv(ARCHIVE/'daily_payout.csv')['date'])
    np.testing.assert_array_equal(pd.to_datetime(dates).to_numpy(),previous_dates.to_numpy())
    np.testing.assert_allclose(scores[:,:21],previous['scores'],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(routed[:,:21],previous_forecasts['routed'])
    np.savez_compressed(SCR/'forecasts.npz',row=base.row.to_numpy(),raw=raw,routed=routed,common=selected)
    pd.DataFrame(full).to_parquet(ROOT/'full_panel_routed_daily_scores.parquet',index=False)
    table=pd.DataFrame(streams).assign(score_dates=len(dates),mean_coverage=np.mean(counts),rank_ic=np.mean(ics,axis=0),mse=np.mean(mse,axis=0),**metrics(scores))
    table=table.sort_values(['payout','tag'],ascending=[False,True]).reset_index(drop=True)
    sigmoid_replay=0.
    for tag,(source_root,source_tag) in sigmoid_tags.items():
        sigmoid_reference=pd.read_csv(source_root/'all_model_window_rows.csv').set_index('tag')
        fields=['corr','mmc','payout','sharpe.p','maxdd.p','mse']
        actual=table.set_index('tag').loc[tag,fields].to_numpy(float)
        expected=sigmoid_reference.loc[source_tag,fields].to_numpy(float)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-8)
        sigmoid_replay=max(sigmoid_replay,float(np.max(np.abs(actual-expected))))
    table.to_csv(ROOT/'all_model_window_rows.csv',index=False)
    pay=.1*scores[:,:,0]+scores[:,:,1]
    labels=[f'{s["learner"]} | {s["foundation"]}/{s["standardization"]}' for s in streams]
    daily=pd.DataFrame(pay,index=pd.DatetimeIndex(dates,name='date'),columns=[s['tag'] for s in streams])
    daily.to_csv(ROOT/'daily_payout.csv');daily.corr().to_csv(ROOT/'daily_payout_correlation.csv')
    np.savez_compressed(ROOT/'daily_scores.npz',dates=np.asarray(dates),scores=scores,payout=pay,n=np.asarray(counts))
    pretty={'ridge':'Ridge','mlp_ktz':'MLP KTZ (sklearn init)','lgbm_ktz':'LightGBM KTZ','mlp_sigmoid':'MLP KTZ (sigmoid)'}
    display=['learner','foundation','standardization','corr','mmc','payout','sharpe.p','maxdd.p']
    with PdfPages(ROOT/'E236_E218_MLP_LightGBM_Ridge.pdf') as pdf:
        def table_page(frame,title):
            fig,ax=plt.subplots(figsize=(16.5,11.7));ax.axis('off');ax.set_title(title,fontsize=15,pad=15)
            text=[]
            for _,r in frame.iterrows():text.append([pretty[r.learner],r.foundation,r.standardization]+[f'{r[k]:.6f}' for k in display[3:]])
            t=ax.table(cellText=text,colLabels=display,loc='center',cellLoc='right',colWidths=[.20,.12,.14,.10,.10,.10,.10,.10])
            t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.7)
            for (row,col),cell in t.get_celld().items():
                if row==0:cell.set_facecolor('#dce7f0');cell.set_text_props(weight='bold')
            fig.text(.07,.07,'Same 40,652 asset/date keys; 297 score dates; mean coverage 136.875 assets/date; all inputs use design C.\nH-only downstream inputs derived from momentum3, without raw momentum appended. Target: 20-day binned return.\nPayout = 0.1 CORR + historical-meta proxy MMC. sharpe.p = mean/std daily payout (unannualized); maxdd.p = additive payout drawdown.\nSigmoid heads use fixed original hyperparameters and sklearn-initialized hidden layers; no additional tuning.\nHistorical comparison; inherited data-vintage/pretraining limits and differing original tuning budgets. No production or native-feature marginal claim.',fontsize=9)
            pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        table_page(table,'E236 — MLP / LightGBM, ridge and sigmoid MLP; descending payout')
        for family in REPORT_FAMILIES:
            subset=table[table.learner.eq(family)]
            table_page(subset,pretty[family]+f' — {len(subset)} H configurations, descending payout')
        fig,ax=plt.subplots(figsize=(16,11))
        for j,label in enumerate(labels):ax.plot(dates,pay[:,j].cumsum(),label=label,lw=1.2)
        ax.set(title=f'All {nmodels} standalone models — individual colors',ylabel='Cumulative payout score',xlabel='Score date');ax.grid(alpha=.2)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=3,fontsize=8)
        fig.savefig(ROOT/'cumulative_payout.png',dpi=150,bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        fig,ax=plt.subplots(figsize=(16,11));colors={'ridge':'#1773af','mlp_ktz':'#d57800','lgbm_ktz':'#23833c','mlp_sigmoid':'#8b45b5'};styles=['-','--',':','-.',(0,(4,1,1,1)),(0,(6,2)),(0,(1,1))]
        styles_by_config={c['id']:styles[i] for i,c in enumerate(configs)}
        for j,s in enumerate(streams):ax.plot(dates,pay[:,j].cumsum(),label=labels[j],color=colors[s['learner']],linestyle=styles_by_config[s['tag'].split('_')[0]],lw=1.3)
        ax.set(title=f'All {nmodels} models — color by learner; line style by H configuration',ylabel='Cumulative payout score',xlabel='Score date');ax.grid(alpha=.2)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=3,fontsize=8)
        fig.savefig(ROOT/'cumulative_payout_by_learner.png',dpi=150,bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        fig,ax=plt.subplots(figsize=(16,14));im=ax.imshow(daily.corr().to_numpy(),vmin=-1,vmax=1,cmap='RdBu_r')
        ax.set_xticks(range(nmodels),labels,rotation=90,fontsize=8);ax.set_yticks(range(nmodels),labels,fontsize=8);ax.set_title('Correlation of daily payouts (not cumulative)');fig.colorbar(im,ax=ax,shrink=.7)
        fig.savefig(ROOT/'daily_payout_correlation.png',dpi=130,bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    E.save(ROOT/'audit.json',dict(outcome='PASS WITH CONDITIONS',source_predictions=provenance,source_plan_sha256=E.sha(HEADS/'plan.json'),source_mask=str(mask_path),source_ridge_replay_max_error=replay,original_21_scores_unchanged_atol=1e-12,original_forecasts_and_routing_unchanged=True,sigmoid_metric_replay_max_error=sigmoid_replay,previous_report_archive=str(ARCHIVE),sigmoid_source_audit_sha256=E.sha(SIGMOID/'audit.json'),common_keys_sha256=E.sha(ROOT/'common_keys.parquet'),same_original_common_keys=True,rows=int(selected.sum()),dates=len(dates),routing='finite full-panel forecasts; uncovered baseline ranks and covered rank sets preserved',conditions=['Historical learner comparison on momentum-derived H, no live/marginal feature claim','Original source-vintage and pretrained-model chronology limits remain','Original learner-specific tuning budgets differ']))
    for row in table.itertuples():E.save(ROOT/'fits'/row.tag/'COMPLETE.json',dict(task=dict(tag=row.tag,model=row.learner),reference_only=True))
    E.save(ROOT/'COMPLETE.json',dict(experiment='E236',models=nmodels,dates=len(dates),rows=int(selected.sum()),report=str(ROOT/'E236_E218_MLP_LightGBM_Ridge.pdf')))
    print(table[['learner','foundation','standardization','corr','mmc','payout','sharpe.p','maxdd.p']].to_string(index=False))


if __name__=='__main__':main()
