"""Locked later-year CARE-Net-Lite evaluation. Input: lagged and retrospective preprocessed CSVs.
Run: python yellow_river_carenet_lite.py --input yellow_river_preprocessing --output yellow_river_carenet_lite
Pass --protocol path/to/protocol_lock.json (defaults to output/protocol_lock.json).
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import argparse, hashlib, json, math, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, xgboost, lightgbm, catboost
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore',category=UserWarning,module='sklearn')
CROPS=['grain','wheat','maize']; SEED=42
PARAMS={'Ridge':[dict(alpha=10),dict(alpha=100)],'RandomForest':[dict(max_depth=8,min_samples_leaf=4),dict(max_depth=None,min_samples_leaf=8)],'XGBoost':[dict(max_depth=3,n_estimators=100),dict(max_depth=5,n_estimators=140)],'LightGBM':[dict(num_leaves=15,n_estimators=100),dict(num_leaves=31,n_estimators=140)],'CatBoost':[dict(depth=4,iterations=100),dict(depth=6,iterations=140)]}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def score(y,p):
    y,p=np.array(y),np.array(p); e=p-y
    return dict(n=len(y),mae=float(np.abs(e).mean()),rmse=float(np.sqrt(np.mean(e**2))),r2=float(r2_score(y,p)) if len(y)>1 and np.std(y)>0 else np.nan,bias=float(e.mean()))
def reg(name,params):
    imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    if name=='Ridge':return make_pipeline(imp,StandardScaler(),Ridge(**params))
    if name=='RandomForest':m=RandomForestRegressor(n_estimators=60,random_state=SEED,n_jobs=1,**params)
    elif name=='XGBoost':m=XGBRegressor(learning_rate=.07,subsample=.85,colsample_bytree=.85,reg_lambda=5,objective='reg:squarederror',tree_method='hist',random_state=SEED,n_jobs=1,**params)
    elif name=='LightGBM':m=LGBMRegressor(learning_rate=.07,min_child_samples=15,reg_lambda=5,verbosity=-1,random_state=SEED,n_jobs=1,**params)
    elif name=='CatBoost':m=CatBoostRegressor(learning_rate=.07,l2_leaf_reg=5,random_seed=SEED,thread_count=1,verbose=False,allow_writing_files=False,**params)
    else:raise ValueError(name)
    class Fit:
        def fit(self,X,y):m.fit(imp.fit_transform(X),y);return self
        def predict(self,X):return m.predict(imp.transform(X))
    return Fit()
class Task:
    def __init__(self,d,crop,features,spatial):
        self.d=d; self.crop=crop; self.t=crop+'_yield_t_ha';self.y=d[self.t].to_numpy(float); self.year=d.year.to_numpy();self.county=d.county_code.to_numpy();self.pref=d.prefecture_en.to_numpy();self.spatial=spatial;self.lag=d[self.t+'_lag1'].to_numpy(float) if not spatial else np.full(len(d),np.nan);self.env=d[features].to_numpy(float);self.features=features;self.x=np.column_stack([self.year,self.env]);self.direct=self.x if spatial else np.column_stack([self.x,self.lag]);self.alpha=[10,50,200,1000];self.shrink=[0,.25,.5,.75,1]
    def history(self,fit,q):
        if not len(fit):return pd.DataFrame({'anchor':np.nan,'year':self.year[q],'history_age':np.nan,'history_count':0.,'lag_observed':np.isfinite(self.lag[q]).astype(float),'county_history_available':0.},index=q)
        tr=self.d.iloc[fit];summary=tr.groupby('county_code').agg(mean=(self.t,'mean'),mean_year=('year','mean'),n=('year','size')).reindex(self.county[q]);lag=self.lag[q];has=np.isfinite(lag);a=summary['mean'].fillna(self.y[fit].mean()).to_numpy();age=self.year[q]-summary.mean_year.fillna(self.year[fit].mean()).to_numpy();n=summary.n.fillna(0).to_numpy();return pd.DataFrame({'anchor':np.where(has,lag,a),'year':self.year[q],'history_age':np.where(has,1.,age),'history_count':np.log1p(n),'lag_observed':has.astype(float),'county_history_available':(n>0).astype(float)},index=q)
    def anchors(self,fit,q):
        if not self.spatial:
            h=pd.concat([self.history(fit[self.year[fit]<yr],fit[self.year[fit]==yr]) for yr in sorted(set(self.year[fit]))]);h=h.loc[h.anchor.notna()];assert self.year[fit].max()<self.year[q].min();return h,self.history(fit,q)
        p=np.full(len(fit),np.nan);g=self.pref[fit]
        for a,b in GroupKFold(n_splits=min(4,len(set(g)))).split(fit,groups=g):
            assert not set(g[a])&set(g[b]);p[b]=reg('XGBoost',PARAMS['XGBoost'][0]).fit(self.x[fit[a]],self.y[fit[a]]).predict(self.x[fit[b]])
        assert np.isfinite(p).all();z=reg('XGBoost',PARAMS['XGBoost'][0]).fit(self.x[fit],self.y[fit]).predict(self.x[q]);return pd.DataFrame({'anchor':p,'year':self.year[fit]},index=fit),pd.DataFrame({'anchor':z,'year':self.year[q]},index=q)
    def design(self,c,with_climate):
        a=c.to_numpy(float);return np.column_stack([a,self.env[c.index]]) if with_climate else a
    def strata(self,c):return np.zeros(len(c),dtype=int) if self.spatial else c.lag_observed.to_numpy(int)
    def fitres(self,tr,with_climate,alpha):return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=alpha)).fit(self.design(tr,with_climate),self.y[tr.index]-tr.anchor.to_numpy())
    def tune(self,fit,val):
        tr,va=self.anchors(fit,val);by=self.strata(va);configs={};log=[]
        for name,with_climate in [('Context residual',False),('CARE-Net-Lite',True)]:
            best=None
            for a in self.alpha:
                r=self.fitres(tr,with_climate,a).predict(self.design(va,with_climate));gates={};base=va.anchor.to_numpy();pred=base.copy()
                for g in np.unique(by):
                    mask=by==g;gs=self.shrink if mask.sum()>=10 else [0.];s=min(gs,key=lambda s:(np.mean((base[mask]+s*r[mask]-self.y[val[mask]])**2),s));gates[int(g)]=s;pred[mask]+=s*r[mask]
                gates={0:gates.get(0,0.),1:gates.get(1,0.)};v=score(self.y[val],pred)['rmse'];log.append(dict(model=name,alpha=a,gate_no_lag=gates[0],gate_lag=gates[1],validation_rmse=v));rank=(v,sum(gates.values()),-a)
                if best is None or rank<best[0]:best=(rank,(a,gates))
            configs[name]=best[1]
        return configs,log
    def predict(self,fit,q,configs):
        tr,te=self.anchors(fit,q);base=te.anchor.to_numpy();by=self.strata(te);pred={'Anchor':base};effects=[]
        for name,(alpha,gates) in configs.items():
            with_climate=name=='CARE-Net-Lite';x=self.design(te,with_climate);m=self.fitres(tr,with_climate,alpha);s=np.array([gates[int(g)] for g in by]);r=m.predict(x);pred[name]=base+s*r
            if with_climate:
                im,sc,rr=m.steps[0][1],m.steps[1][1],m.steps[2][1];z=sc.transform(im.transform(x));nctx=te.shape[1];cl=z[:,nctx:nctx+len(self.features)]@rr.coef_[nctx:nctx+len(self.features)];ctx=r-cl;assert np.allclose(pred[name],base+s*ctx+s*cl);effects=pd.DataFrame({'anchor':base,'context_and_intercept':s*ctx,'climate_linear':s*cl,'gate':s},index=q)
        return pred,effects

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--protocol',type=Path);args,_=ap.parse_known_args();root=args.input
    if root is None:
        f=list(Path('/kaggle/input').rglob('lagged_forecasting_dataset.csv')) if Path('/kaggle/input').exists() else []
        if not f and Path('yellow_river_preprocessing/lagged_forecasting_dataset.csv').exists():f=[Path('yellow_river_preprocessing/lagged_forecasting_dataset.csv')]
        if len(f)!=1:raise ValueError('Provide --input directory with two preprocessed CSVs.')
        root=f[0].parent
    dest=args.output or Path('/kaggle/working/yellow_river_carenet_lite' if Path('/kaggle/working').exists() else 'yellow_river_carenet_lite');dest.mkdir(parents=True,exist_ok=True)
    lock=args.protocol or dest/'protocol_lock.json';protocol=json.loads(lock.read_text());features=protocol['features'];lf=root/'lagged_forecasting_dataset.csv';rf=root/'retrospective_modeling_dataset.csv';d0=pd.read_csv(lf);raw=pd.read_csv(rf)
    assert not d0.duplicated(['county_code','year']).any();assert d0[['county_code','year']].equals(raw[['county_code','year']]);assert d0.loc[d0.year>=2004,features].replace([np.inf,-np.inf],np.nan).notna().all().all() if d0.loc[d0.year>=2004,features].notna().all().all() else True
    for col in features+[c+'_yield_t_ha_lag1' for c in CROPS]:
        orig=raw[['county_code','year',col[:-5]]].copy();orig.year+=1;j=d0[['county_code','year',col]].merge(orig,on=['county_code','year'],how='left',validate='one_to_one');assert np.allclose(j[col],j[col[:-5]],equal_nan=True)
    print('Verified 13 lagged feature/target columns against original-year records',flush=True)
    rows=[];tuning=[];selected=[];manifest=[];intervals=[];effects=[];cohorts=[];coverage=[];rng=np.random.default_rng(SEED)
    for c in CROPS:
        target=c+'_yield_t_ha';d=d0[d0.year.between(2004,2024)&d0[target].notna()].sort_values(['county_code','year']).reset_index(drop=True);assert d[target].between(0,20).all()
        for k,g in d.groupby(['year','province_en','prefecture_en']):cohorts.append(dict(crop=c,year=k[0],province=k[1],prefecture=k[2],n=len(g),lag_present=int(g[target+'_lag1'].notna().sum())))
        for f in features:coverage.append(dict(crop=c,feature=f,n_development=int(d.loc[d.year<=2020,f].notna().sum()),development_total=int((d.year<=2020).sum()),n_test=int(d.loc[d.year>=2021,f].notna().sum()),test_total=int((d.year>=2021).sum())))
        for spatial in [False,True]:
            t=Task(d,c,features,spatial);groups=['all'] if not spatial else sorted(set(t.pref[t.year>=2021]));proto='prefecture_future' if spatial else 'rolling_temporal'
            for fold,held in enumerate(groups,1):
                b=dict(crop=c,protocol=proto,fold=fold,heldout_prefecture=held)
                if not spatial:
                    fit=np.where(t.year<=2017)[0];val=np.where((t.year>=2018)&(t.year<=2019))[0];dev=np.where(t.year<=2020)[0];test=np.where(t.year>=2021)[0]
                else:
                    dev=np.where((t.year<=2020)&(t.pref!=held))[0];test=np.where((t.year>=2021)&(t.pref==held))[0];avail=sorted(set(t.pref[dev[(t.year[dev]>=2018)]]));r=np.random.default_rng(SEED+fold);valprefs=set(r.choice(avail,size=2,replace=False));fit=dev[(t.year[dev]<=2017)&~np.isin(t.pref[dev],list(valprefs))];val=dev[(t.year[dev]>=2018)&np.isin(t.pref[dev],list(valprefs))];assert not set(t.pref[dev])&set(t.pref[test]);assert not set(t.pref[fit])&set(t.pref[val])
                assert len(fit)>0 and len(val)>0 and len(test)>0;assert t.year[fit].max()<t.year[val].min() and t.year[dev].max()<t.year[test].min();assert not set(dev)&set(test)
                for sp,ids in [('fit',fit),('validation',val),('refit',dev),('test',test)]:manifest.extend(b|dict(split=sp,county_code=int(t.county[i]),year=int(t.year[i]),prefecture=t.pref[i]) for i in ids)
                cfg,logs=t.tune(fit,val);tuning.extend(b|v for v in logs);selected.extend(b|dict(model=k,alpha=v[0],gate_no_lag=v[1][0],gate_lag=v[1][1]) for k,v in cfg.items());p,eff=t.predict(dev,test,cfg);p['Training mean']=np.repeat(t.y[dev].mean(),len(test));p['Year trend']=LinearRegression().fit(t.year[dev,None],t.y[dev]).predict(t.year[test,None]);
                if not spatial:
                    means=d.iloc[dev].groupby('county_code')[target].mean();p['County mean']=d.iloc[test].county_code.map(means).fillna(t.y[dev].mean()).to_numpy();p['Persistence']=p['Anchor'].copy()
                for name,options in PARAMS.items():
                    cand=[]
                    for opt in options:
                        m=reg(name,opt).fit(t.direct[fit],t.y[fit]);v=score(t.y[val],m.predict(t.direct[val]))['rmse'];cand.append((v,opt));tuning.append(b|dict(model=name,parameters=json.dumps(opt),validation_rmse=v))
                    opt=min(cand,key=lambda q:q[0])[1];selected.append(b|dict(model=name,parameters=json.dumps(opt)));p[name]=reg(name,opt).fit(t.direct[dev],t.y[dev]).predict(t.direct[test])
                for name,z in p.items():
                    assert np.isfinite(z).all();rows.extend(b|dict(model=name,county_code=int(t.county[i]),year=int(t.year[i]),province=d.iloc[i].province_en,prefecture=t.pref[i],lag_available=int(np.isfinite(t.lag[i])),observed=float(t.y[i]),predicted=float(v)) for i,v in zip(test,z))
                effects.extend(b|dict(county_code=int(t.county[i]),year=int(t.year[i]))|{k:float(v) for k,v in rr.items()} for i,rr in eff.iterrows())
                if not spatial:
                    calfit=np.where(t.year<=2019)[0];cal=np.where(t.year==2020)[0];q=np.r_[cal,test];z,_=t.predict(calfit,q,cfg);zp=z['CARE-Net-Lite'];err=np.abs(t.y[cal]-zp[:len(cal)]);rank=math.ceil((len(err)+1)*.9);width=np.sort(err)[rank-1] if rank<=len(err) else np.inf;assert np.isfinite(width)
                    for i,pred in zip(test,zp[len(cal):]):intervals.append(b|dict(county_code=int(t.county[i]),year=int(t.year[i]),observed=float(t.y[i]),center=float(pred),lower=float(pred-width),upper=float(pred+width),calibration_n=len(cal),half_width=float(width)))
                print(c,proto,held,'fit/val/dev/test',len(fit),len(val),len(dev),len(test),flush=True)
    pred=pd.DataFrame(rows);assert not pred.duplicated(['crop','protocol','model','county_code','year']).any();results=[];sub=[];regional=[];yearly=[];boot=[];keys=['crop','protocol','model']
    for key,g in pred.groupby(keys):
        b=dict(zip(keys,key));results.append(b|score(g.observed,g.predicted));
        if b['protocol']=='rolling_temporal':
            for lg,h in g.groupby('lag_available'):sub.append(b|dict(lag_available=lg)|score(h.observed,h.predicted))
        for rg,h in g.groupby('province'):regional.append(b|dict(province=rg)|score(h.observed,h.predicted))
        for yr,h in g.groupby('year'):yearly.append(b|dict(year=yr)|score(h.observed,h.predicted))
    for (c,p),g in pred.groupby(['crop','protocol']):
        a=g[g.model=='CARE-Net-Lite'];ref='Persistence' if p=='rolling_temporal' else 'Anchor'
        for name,h in g.groupby('model'):
            if name=='CARE-Net-Lite':continue
            j=a.merge(h,on=['county_code','year','observed'],validate='one_to_one',suffixes=('_lite','_ref'));assert len(j)==len(a)==len(h);j['e1']=(j.predicted_lite-j.observed)**2;j['e0']=(j.predicted_ref-j.observed)**2;j['n']=1;s=j.groupby('county_code')[['e1','e0','n']].sum().to_numpy();v=s[rng.integers(len(s),size=(5000,len(s)))].sum(1);delta=np.sqrt(v[:,0]/v[:,2])-np.sqrt(v[:,1]/v[:,2]);lo,hi=np.quantile(delta,[.025,.975]);boot.append(dict(crop=c,protocol=p,reference=name,primary=int(c=='grain' and p=='rolling_temporal' and name==ref),n=len(j),counties=len(s),delta_rmse=float(np.sqrt(j.e1.mean())-np.sqrt(j.e0.mean())),ci95_lower=float(lo),ci95_upper=float(hi)))
    ints=pd.DataFrame(intervals);ints['covered']=ints.observed.between(ints.lower,ints.upper);ints['width']=ints.upper-ints.lower;im=ints.groupby('crop').agg(n=('covered','size'),coverage=('covered','mean'),mean_width=('width','mean'),calibration_n=('calibration_n','first')).reset_index()
    met=pd.DataFrame(results).sort_values(['protocol','crop','rmse']);
    for name,obj in [('predictions',pred),('metrics',met),('lag_availability_metrics',sub),('province_metrics',regional),('year_metrics',yearly),('paired_bootstrap',boot),('split_manifest',manifest),('tuning',tuning),('selected',selected),('attributions',effects),('interval_predictions',ints),('interval_metrics',im),('cohort_coverage',cohorts),('feature_coverage',coverage)]:pd.DataFrame(obj).to_csv(dest/(name+'.csv'),index=False)
    for p in ['rolling_temporal','prefecture_future']:
        z=met[(met.protocol==p)&met.model.isin(['CARE-Net-Lite','Context residual','Anchor','Ridge','XGBoost','LightGBM','CatBoost','RandomForest'])].pivot(index='crop',columns='model',values='rmse').reindex(CROPS);fig,ax=plt.subplots(figsize=(9,4.7));z.plot.bar(ax=ax,rot=0);ax.set_ylabel('RMSE (t/ha)');ax.set_xlabel('Crop');ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.25),ncol=4,frameon=False);fig.tight_layout();fig.savefig(dest/f'figure_{p}.png',dpi=600,facecolor='white');plt.close(fig)
    summary={'protocol_sha256':sha(lock),'input_sha256':{lf.name:sha(lf),rf.name:sha(rf)},'versions':dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,lightgbm=lightgbm.__version__,catboost=catboost.__version__),'test_rows_per_protocol_crop':pred[pred.model=='CARE-Net-Lite'].groupby(['protocol','crop']).size().to_dict().__str__(),'limitations':['Same audited database, later-year internal extension, not independent external validation. Prior exploratory outcomes informed the locked design.','Test labels heavily concentrated in Shaanxi and Henan; 2024 very sparse.','Historical vintage/publication dates and source units not independently verified. Prior actual observed yields used in rolling temporal hindcast, not fixed-origin forecast.','No irrigation effect assessment in later-year model; source products end early.','County bootstrap on fixed predictions, not training uncertainty or exchangeability guarantee.','Prefecture-held-out is not geographically buffered, and regional transfer estimates may be unstable.']};(dest/'metadata.json').write_text(json.dumps(summary,indent=2));print('COMPLETED',flush=True)
if __name__=='__main__':main()
