"""CARE-Net: regularized additive residual network; exploratory matched-fold evaluation.
Run: python yellow_river_carenet.py --input <preprocessed-dir> --baseline <baseline-results-dir> --output <results-dir>
Kaggle: attach inputs and previous baseline outputs, then run the notebook cell.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import argparse, json, hashlib, platform, math
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, xgboost
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SEED=42
CROPS=['grain','wheat','maize']
CLIMATE=['terraclimate_'+s for s in ['aet_mm','def_mm','pet_mm','soil_mm','vpd_kpa']]+['temperature_annual_mean']+[f'temperature_q{q}_mean' for q in range(1,5)]
for s in ['spei3','spei6']: CLIMATE += [f'{s}_annual_mean',f'{s}_annual_dry_months_le_minus1']+[f'{s}_q{q}_mean' for q in range(1,5)]
VEG=['tci_annual','tvdi_annual','vci_annual','vhi_annual'];IRR=['cdia_irrigated_area_ha','cirrmap250_irrigated_area_ha'];ENV=CLIMATE+VEG+IRR
DROUGHT=['spei3_annual_mean','spei6_annual_mean','terraclimate_def_mm','terraclimate_vpd_kpa']
ALPHAS=[1.,10.,50.,200.,1000.];SHRINK=[0.,.25,.5,.75,1.]
VARIANTS=['CARE-Net','Context only','No drought-irrigation interactions','No adaptive gating','Linear additive residual','Direct additive']
BRANCHES=['context','climate','vegetation_irrigation','drought_irrigation','intercept'];KEY=['county_code','year'];GROUP=['mode','crop','protocol']
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def metrics(y,p):
    e=np.asarray(p)-np.asarray(y);return dict(n=len(e),mae=float(np.abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),r2=float(r2_score(y,p)) if len(e)>1 else np.nan,bias=float(e.mean()))
def find_root(arg,filename,folder):
    if arg is not None:return arg
    if (Path(folder)/filename).exists():return Path(folder)
    files=list(Path('/kaggle/input').rglob(filename)) if Path('/kaggle/input').exists() else []
    if len(files)==1:return files[0].parent
    raise ValueError(f'Provide explicit directory for {filename}; found {len(files)} Kaggle copies.')
def boosted(x,y):
    return XGBRegressor(max_depth=3,n_estimators=100,learning_rate=.07,subsample=.85,colsample_bytree=.85,reg_lambda=5,objective='reg:squarederror',tree_method='hist',random_state=SEED,n_jobs=1).fit(x,y)
class Task:
    def __init__(self,d,mode,crop,protocol):
        self.d=d;self.mode=mode;self.crop=crop;self.protocol=protocol;self.target=crop+'_yield_t_ha';self.y=d[self.target].to_numpy(float);self.year=d.year.to_numpy();self.county=d.county_code.to_numpy();self.lag=d[self.target+'_lag1'].to_numpy(float) if mode=='lagged' and protocol=='temporal' else np.full(len(d),np.nan)
        suffix='_lag1' if mode=='lagged' else '';self.x=d[[c+suffix for c in ENV]].copy();self.x.columns=ENV;self.x=self.x.astype(float).replace([np.inf,-np.inf],np.nan)
        for c in IRR:self.x[c]=np.log1p(self.x[c].where(self.x[c]>=0))
        self.bx=self.x.assign(year=self.year).to_numpy(float)
    def history(self,train,query):
        tr=self.d.iloc[train];gm=self.y[train].mean() if len(train) else np.nan;gy=self.year[train].mean() if len(train) else np.nan
        a=tr.groupby('county_code').agg(mean=(self.target,'mean'),mean_year=('year','mean'),n=('year','size')).reindex(self.county[query]);base=a['mean'].fillna(gm).to_numpy();age=self.year[query]-a.mean_year.fillna(gy).to_numpy();count=a.n.fillna(0).to_numpy();has=np.isfinite(self.lag[query]);base=np.where(has,self.lag[query],base);age=np.where(has,1.,age)
        return pd.DataFrame({'baseline':base,'year':self.year[query],'history_age':age,'history_count':np.log1p(count),'lag_observed':has.astype(float),'county_history_available':(count>0).astype(float)},index=query)
    def anchors(self,fit,query):
        if self.protocol=='temporal':
            tr=pd.concat([self.history(fit[self.year[fit]<yr],fit[self.year[fit]==yr]) for yr in np.unique(self.year[fit])]).reindex(fit);tr=tr[tr.baseline.notna()];return tr,self.history(fit,query)
        b=np.full(len(fit),np.nan)
        for a,v in GroupKFold(n_splits=4).split(fit,groups=self.county[fit]):
            assert not set(self.county[fit[a]])&set(self.county[fit[v]]);b[v]=boosted(self.bx[fit[a]],self.y[fit[a]]).predict(self.bx[fit[v]])
        assert np.isfinite(b).all();p=boosted(self.bx[fit],self.y[fit]).predict(self.bx[query]);return pd.DataFrame({'baseline':b,'year':self.year[fit]},index=fit),pd.DataFrame({'baseline':p,'year':self.year[query]},index=query)
class Basis:
    def __init__(self,variant):self.variant=variant
    def raw(self,t,c):return pd.concat([c,t.x.loc[c.index]],axis=1).to_numpy(float)
    def fit(self,t,c):
        self.ctx=list(c.columns);self.cols=self.ctx+ENV;r=self.raw(t,c);self.med=np.array([np.nanmedian(v) if np.isfinite(v).any() else 0. for v in r.T]);a=np.where(np.isfinite(r),r,self.med);self.lo,self.hi=np.quantile(a,[.01,.99],axis=0);a=np.clip(a,self.lo,self.hi);self.mu=a.mean(0);self.sd=a.std(0);self.sd[self.sd<1e-8]=1.;self.knots=np.quantile((a-self.mu)/self.sd,[.33,.67],axis=0);b,self.groups,self.names=self.build(t,c);self.groups=np.array(self.groups);self.center=b.mean(0);self.scale=b.std(0);self.scale[self.scale<1e-8]=1.;return self
    def build(self,t,c):
        r=self.raw(t,c);missing=~np.isfinite(r);z=(np.clip(np.where(missing,self.med,r),self.lo,self.hi)-self.mu)/self.sd;gate=1-missing[:,len(self.ctx):].mean(1) if self.variant!='No adaptive gating' else np.ones(len(c));a=[];g=[];n=[]
        def add(v,group,name):a.append(v);g.append(group);n.append(name)
        for j,k in enumerate(self.cols):
            group='context' if k in self.ctx else ('climate' if k in CLIMATE else 'vegetation_irrigation')
            if self.variant=='Context only' and group!='context':continue
            s=1 if group=='context' else gate;add(z[:,j]*s,group,k+'__linear')
            if self.variant!='Linear additive residual' and k not in ['lag_observed','county_history_available']:
                for i,knot in enumerate(self.knots[:,j]):add(np.maximum(z[:,j]-knot,0)*s,group,k+f'__hinge{i+1}')
            add(missing[:,j].astype(float),group,k+'__missing')
        if self.variant not in ['Context only','No drought-irrigation interactions','Linear additive residual']:
            for d in DROUGHT:
                for i in IRR:
                    j,k=self.cols.index(d),self.cols.index(i);add(z[:,j]*z[:,k]*(~missing[:,j])*(~missing[:,k])*gate,'drought_irrigation',d+'__x__'+i)
        return np.column_stack(a),g,n
    def transform(self,t,c):return (self.build(t,c)[0]-self.center)/self.scale

def tune(t,fit,val,variants=VARIANTS):
    tr,va=t.anchors(fit,val);out={};audit=[]
    for variant in variants:
        basis=Basis(variant).fit(t,tr);x=basis.transform(t,tr);vx=basis.transform(t,va);direct=variant=='Direct additive';trainbase=0 if direct else tr.baseline.to_numpy();valbase=0 if direct else va.baseline.to_numpy();best=None
        for alpha in ALPHAS:
            p=Ridge(alpha=alpha).fit(x,t.y[tr.index]-trainbase).predict(vx)
            for s in ([1.] if direct else SHRINK):
                rmse=metrics(t.y[val],valbase+s*p)['rmse'];audit.append(dict(variant=variant,alpha=alpha,shrinkage=s,validation_rmse=rmse));cand=(rmse,s,-alpha)
                if best is None or cand<best[0]:best=(cand,(alpha,s))
        out[variant]=best[1]
    return out,audit

def fit_predict(t,fit,query,cfg):
    tr,te=t.anchors(fit,query);pred={'Anchor only':te.baseline.to_numpy()};parts=None;coeff=[]
    for variant,(alpha,s) in cfg.items():
        basis=Basis(variant).fit(t,tr);x=basis.transform(t,tr);tx=basis.transform(t,te);direct=variant=='Direct additive';tb=0 if direct else tr.baseline.to_numpy();base=np.zeros(len(te)) if direct else te.baseline.to_numpy();reg=Ridge(alpha=alpha).fit(x,t.y[tr.index]-tb);p=base+s*reg.predict(tx);assert np.isfinite(p).all();pred[variant]=p
        if variant=='CARE-Net':
            parts=pd.DataFrame({'anchor':base},index=query)
            for br in BRANCHES[:-1]:
                mask=basis.groups==br;parts[br]=s*(tx[:,mask]@reg.coef_[mask]) if mask.any() else 0.
            parts['intercept']=s*reg.intercept_;assert np.allclose(p,parts.sum(axis=1));coeff=[dict(term=n,branch=b,standardized_effect=s*w) for n,b,w in zip(basis.names,basis.groups,reg.coef_)]
    return pred,parts,coeff

def splits(t):
    if t.protocol=='temporal':yield 1,np.where(t.year<=2014)[0],np.where((t.year>=2015)&(t.year<=2017))[0],np.where((t.year>=2018)&(t.year<=2020))[0]
    else:
        for f,(dev,test) in enumerate(GroupKFold(n_splits=5).split(t.d,groups=t.county),1):
            a,v=next(GroupShuffleSplit(n_splits=1,test_size=.22,random_state=SEED+f).split(dev,groups=t.county[dev]));yield f,dev[a],dev[v],test

def run_task(t,old,manifest,store):
    common=dict(mode=t.mode,crop=t.crop,protocol=t.protocol);prev=old[(old['mode']==t.mode)&(old.crop==t.crop)&(old.protocol==t.protocol)];man=manifest[(manifest['mode']==t.mode)&(manifest.crop==t.crop)&(manifest.protocol==t.protocol)]
    for f,fit,val,test in splits(t):
        b=common|dict(fold=f);dev=np.r_[fit,val];assert not set(dev)&set(test)
        if t.protocol=='temporal':assert t.year[fit].max()<t.year[val].min() and t.year[val].max()<t.year[test].min()
        else:assert not set(t.county[dev])&set(t.county[test]);assert not set(t.county[fit])&set(t.county[val])
        for sp,ids in [('inner_fit',fit),('inner_validation',val),('outer_test',test)]:
            g=man[(man.fold==f)&(man.split==sp)];assert set(map(tuple,g[KEY].to_numpy()))==set(map(tuple,t.d.iloc[ids][KEY].to_numpy()))
        cfg,audit=tune(t,fit,val);store['tuning'].extend(b|r for r in audit);store['selected'].extend(b|dict(variant=k,alpha=v[0],shrinkage=v[1]) for k,v in cfg.items());p,parts,coef=fit_predict(t,dev,test,cfg);rows=t.d.iloc[test][KEY+['province_en','prefecture_en']].reset_index(drop=True).assign(observed=t.y[test],**b)
        for name,z in p.items():store['predictions'].append(rows.assign(model=name,predicted=z))
        oldf=prev[prev.fold==f]
        for name,g in oldf.groupby('model'):
            h=rows.merge(g[KEY+['observed','predicted']],on=KEY,validate='one_to_one',suffixes=('','_prior'));assert len(h)==len(rows);assert np.allclose(h.observed,h.observed_prior);store['predictions'].append(h.drop(columns='observed_prior').assign(model=name))
        if t.protocol=='temporal':
            ref='Persistence' if t.mode=='lagged' else 'CountyMean';h=rows.merge(oldf[oldf.model==ref][KEY+['predicted']],on=KEY,validate='one_to_one');assert np.allclose(h.predicted,p['Anchor only'])
        store['attributions'].append(pd.concat([rows,parts.reset_index(drop=True)],axis=1).assign(predicted=p['CARE-Net'],environment_observed_fraction=t.x.iloc[test].notna().mean(axis=1).to_numpy(),lag_yield_observed=np.isfinite(t.lag[test])))
        store['coefficients'].extend(b|z for z in coef)
        if t.protocol=='temporal':tv=val[t.year[val]<=2016];cal=val[t.year[val]==2017];assert t.year[tv].max()<t.year[cal].min()<t.year[test].min()
        else:
            a,c=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED+100+f).split(val,groups=t.county[val]));tv,cal=val[a],val[c];assert not set(t.county[cal])&set(t.county[np.r_[fit,tv,test]])
        ccfg,_=tune(t,fit,tv,['CARE-Net']);cf=np.r_[fit,tv];pcal,_,_=fit_predict(t,cf,np.r_[cal,test],ccfg);point=pcal['CARE-Net'];n=len(cal);err=np.sort(np.abs(t.y[cal]-point[:n]));rank=math.ceil((n+1)*.9);q=float(err[rank-1]) if rank<=n else np.inf;center=point[n:];lo=center-q;hi=center+q
        store['intervals'].append(rows.assign(calibration_n=n,calibration_quantile=q,interval_center=center,lower=lo,upper=hi,covered=(t.y[test]>=lo)&(t.y[test]<=hi)));store['calibration'].append(b|dict(n_fit=len(cf),n_calibration=n,calibration_counties=len(np.unique(t.county[cal])),alpha=ccfg['CARE-Net'][0],shrinkage=ccfg['CARE-Net'][1],quantile=q))
        print(t.mode,t.crop,t.protocol,f,'n_test',len(test),'CARE-Net RMSE',round(metrics(t.y[test],p['CARE-Net'])['rmse'],4),'alpha/shrink',cfg['CARE-Net'],flush=True)

def summarize(dest,store):
    for name in ['predictions','attributions','intervals']:store[name]=pd.concat(store[name],ignore_index=True)
    for name in ['tuning','selected','coefficients','calibration']:store[name]=pd.DataFrame(store[name])
    for name,g in store.items():g.to_csv(dest/(name+'.csv'),index=False)
    p=store['predictions'];keys=GROUP+['model'];m=[];fm=[];region=[]
    for k,g in p.groupby(keys):
        assert not g.duplicated(KEY).any();b=dict(zip(keys,k));m.append(b|metrics(g.observed,g.predicted)|dict(counties=g.county_code.nunique()))
        for f,h in g.groupby('fold'):fm.append(b|dict(fold=f)|metrics(h.observed,h.predicted))
        for r,h in g.groupby('province_en'):region.append(b|dict(province=r)|metrics(h.observed,h.predicted))
    m=pd.DataFrame(m);m.to_csv(dest/'benchmark_metrics.csv',index=False);pd.DataFrame(fm).to_csv(dest/'fold_metrics.csv',index=False);pd.DataFrame(region).to_csv(dest/'province_metrics.csv',index=False);m[m.model.isin(VARIANTS+['Anchor only'])].to_csv(dest/'ablation_metrics.csv',index=False)
    rng=np.random.default_rng(SEED);boot=[]
    for k,g in p.groupby(GROUP):
        a=g[g.model=='CARE-Net']
        for ref in ['Anchor only','Persistence','CountyMean','Ridge','XGBoost','LightGBM','CatBoost','Context only','No drought-irrigation interactions']:
            z=g[g.model==ref]
            if z.empty:continue
            j=a.merge(z,on=KEY,validate='one_to_one',suffixes=('_a','_b'));assert len(j)==len(a);s=pd.DataFrame({'county':j.county_code,'a':(j.observed_a-j.predicted_a)**2,'b':(j.observed_b-j.predicted_b)**2,'n':1}).groupby('county').sum().to_numpy();draw=s[rng.integers(len(s),size=(2000,len(s)))].sum(1);delta=np.sqrt(draw[:,0]/draw[:,2])-np.sqrt(draw[:,1]/draw[:,2]);lo,hi=np.quantile(delta,[.025,.975]);point=np.sqrt(s[:,0].sum()/s[:,2].sum())-np.sqrt(s[:,1].sum()/s[:,2].sum());boot.append(dict(zip(GROUP,k))|dict(reference=ref,delta_rmse=point,ci95_lower=lo,ci95_upper=hi,county_clusters=len(s),replicates=2000))
    pd.DataFrame(boot).to_csv(dest/'paired_bootstrap.csv',index=False);att=store['attributions'];summ=[];strat=[]
    for k,g in att.groupby(GROUP):
        for br in BRANCHES+['anchor']:summ.append(dict(zip(GROUP,k))|dict(branch=br,mean_signed_contribution=g[br].mean(),mean_absolute_contribution=g[br].abs().mean()))
        if k[0]=='lagged' and k[2]=='temporal':
            for v,h in g.groupby('lag_yield_observed'):
                for c in ['predicted','anchor']:strat.append(dict(zip(GROUP,k))|dict(lag_yield_observed=v,model='CARE-Net' if c=='predicted' else 'Anchor only')|metrics(h.observed,h[c]))
    pd.DataFrame(summ).to_csv(dest/'branch_contributions.csv',index=False);pd.DataFrame(strat).to_csv(dest/'lag_availability_metrics.csv',index=False);q=[]
    for k,g in store['intervals'].groupby(GROUP):q.append(dict(zip(GROUP,k))|dict(n=len(g),nominal_coverage=.9,empirical_coverage=g.covered.mean(),mean_width=(g.upper-g.lower).mean(),interval_center_rmse=metrics(g.observed,g.interval_center)['rmse'],calibration_n_min=g.calibration_n.min(),calibration_n_max=g.calibration_n.max()))
    pd.DataFrame(q).to_csv(dest/'interval_metrics.csv',index=False);sens=[]
    for k,g in p[p.crop=='wheat'].groupby(keys):
        h=g[g.observed<=10];sens.append(dict(zip(keys,k))|dict(n_full=len(g),n_without_flagged=len(h),rmse_full=metrics(g.observed,g.predicted)['rmse'],rmse_without_flagged=metrics(h.observed,h.predicted)['rmse']))
    pd.DataFrame(sens).to_csv(dest/'wheat_sensitivity.csv',index=False);return m

def figures(dest,m,store):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    models=['Anchor only','Context only','Ridge','XGBoost','LightGBM','CatBoost','CARE-Net']
    for mode in ['lagged','retrospective']:
        fig,axs=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
        for ax,pr in zip(axs,['temporal','county_held_out']):
            q=m[(m['mode']==mode)&(m.protocol==pr)&m.model.isin(models)].pivot(index='crop',columns='model',values='rmse').reindex(CROPS)[models];q.plot.bar(ax=ax,rot=0,legend=False);ax.set_title(pr.replace('_',' ').capitalize());ax.set_xlabel('Crop');ax.set_ylabel('RMSE (t/ha)')
        handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='upper center',frameon=False,bbox_to_anchor=(.5,1.0),fontsize=8);fig.tight_layout(rect=(0,0,1,.85));fig.savefig(dest/f'figure_{mode}_comparison.png',dpi=600);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.6));q=m[(m['mode']=='lagged')&(m.protocol=='temporal')&m.model.isin(VARIANTS+['Anchor only'])].pivot(index='crop',columns='model',values='rmse').reindex(CROPS)[['Anchor only']+VARIANTS];q.plot.bar(ax=ax,rot=0);ax.set_ylabel('RMSE (t/ha)');ax.set_xlabel('Crop');ax.legend(fontsize=8,frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.23));fig.tight_layout();fig.savefig(dest/'figure_lagged_ablation.png',dpi=600);plt.close(fig)
    g=store['attributions'];g=g[(g['mode']=='lagged')&(g.protocol=='temporal')&(g.crop=='grain')];fig,ax=plt.subplots(figsize=(7,4.2));g[BRANCHES].abs().mean().sort_values().plot.barh(ax=ax);ax.set_xlabel('Mean absolute contribution (t/ha)');ax.set_title('Grain: additive residual contributions (not causal)');fig.tight_layout();fig.savefig(dest/'figure_grain_contributions.png',dpi=600);plt.close(fig)
    q=pd.read_csv(dest/'interval_metrics.csv');fig,ax=plt.subplots(figsize=(8,4.5));q['setting']=q['mode']+' / '+q.protocol.str.replace('_',' ');q.pivot(index='crop',columns='setting',values='empirical_coverage').reindex(CROPS).plot.bar(ax=ax,rot=0);ax.axhline(.9,ls='--',color='black',lw=1,label='Nominal 90%');ax.set_ylim(0,1.05);ax.set_ylabel('Empirical coverage');ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,1.25),ncol=2,frameon=False);fig.tight_layout();fig.savefig(dest/'figure_interval_coverage.png',dpi=600);plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path);ap.add_argument('--baseline',type=Path);ap.add_argument('--output',type=Path);a,_=ap.parse_known_args();root=find_root(a.input,'retrospective_modeling_dataset.csv','yellow_river_preprocessing');base=find_root(a.baseline,'heldout_predictions.csv','yellow_river_baselines');dest=a.output or Path('/kaggle/working/yellow_river_carenet' if Path('/kaggle/working').exists() else 'yellow_river_carenet');dest.mkdir(parents=True,exist_ok=True)
    files={'retrospective':root/'retrospective_modeling_dataset.csv','lagged':root/'lagged_forecasting_dataset.csv'};old=pd.read_csv(base/'heldout_predictions.csv');old=old[old.feature_set=='expanded'];man=pd.read_csv(base/'split_manifest.csv');man=man[man.feature_set=='expanded'];meta=json.loads((base/'experiment_metadata.json').read_text());assert {k:sha(f) for k,f in files.items()}==meta['source_sha256'],'Input hashes differ from previous cohort.'
    store={k:[] for k in ['predictions','attributions','intervals','tuning','selected','coefficients','calibration']}
    for mode,f in files.items():
        d0=pd.read_csv(f);assert not d0.duplicated(KEY).any()
        for crop in CROPS:
            target=crop+'_yield_t_ha';d=d0[d0.year.between(2003 if mode=='retrospective' else 2004,2020)&d0[target].notna()].sort_values(KEY).reset_index(drop=True);assert d[target].between(0,20).all()
            for proto in ['temporal','county_held_out']:run_task(Task(d,mode,crop,proto),old,man,store)
    m=summarize(dest,store);figures(dest,m,store)
    metadata={'seed':SEED,'input_sha256':{k:sha(f) for k,f in files.items()},'baseline_sha256':{n:sha(base/n) for n in ['heldout_predictions.csv','split_manifest.csv','experiment_metadata.json']},'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'xgboost':xgboost.__version__},'method':'Regularized additive basis network, not deep learning. Historical anchor (lagged persistence or retrospective training county mean, global fallback) for temporal; training anchors use strictly earlier outcomes and available prior observed own yield. Earliest-year records without anchor omitted from residual fit. Spatial anchor fixed XGBoost, county-disjoint OOF anchors in residual training; no own yield history or county ID in spatial predictors.','basis':'Fit-only median fill, winsorize 1/99 percentiles, standardize, 33/67-percentile hinge knots, missingness indicators. Environmental continuous and interaction features multiplied by per-row observed fraction; indicators ungated. Center and scale basis with training stats. Context includes anchor, year, and temporal history availability/age/count. Interactions = standardized drought indicators x log irrigation area, zero when either missing. No causal interpretation.','tuning':{'alpha':ALPHAS,'shrinkage':SHRINK,'selection':'inner validation RMSE; ties prefer smaller correction and stronger regularization. Fit-only transform; final point model refitted on full dev.'},'protocol':'Exactly matched previous benchmark split manifests; copied comparator predictions verified on keys and outcomes. Retrospective full-year features not forecasting. Lagged temporal rolling hindcast, actual preceding-year yield when available; release timing unknown. County holdout includes same years, not spatially buffered.','intervals':'Separate calibration model: inner validation split into tuning and calibration (2015-16 versus 2017, or disjoint county halves). Refit fit+tune, finite-sample 90% absolute residual quantile from calibration. Different point center from full-dev model. Report empirical coverage; dependence and distribution shift invalidate automatic exchangeability guarantees.','bootstrap':'2000 paired county-cluster resamples of fixed predictions; exploratory, no multiple-testing correction, not training uncertainty.','limitations':['Outer tests previously examined during method design: all results exploratory, no independent confirmation.','Provisional yield screening and unverified source/vintage/publication dates inherited.','Irrigation is absolute area, not fraction; interactions are predictive associations.','Static soil excluded to match expanded baseline feature sets.','No geographic adjacency or satellite raw pixels in this model.','No claim of superiority without supporting comparisons and future validation.']}
    (dest/'experiment_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8');print('COMPLETED',flush=True)
if __name__=='__main__':main()
