"""Reproducible Yellow River Basin baseline experiments, CPU-compatible.
Run: python yellow_river_baselines.py --input yellow_river_preprocessing --output yellow_river_baselines
Kaggle: attach the two preprocessed CSVs, then run this script in one notebook cell.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='2'
import argparse, json, hashlib, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, xgboost, lightgbm, catboost
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore',category=UserWarning,module='sklearn')
SEED=42
CROPS=['grain','wheat','maize']
CLIMATE=['terraclimate_'+s for s in ['aet_mm','def_mm','pet_mm','soil_mm','vpd_kpa']]+['temperature_annual_mean']+[f'temperature_q{q}_mean' for q in range(1,5)]
for s in ['spei3','spei6']: CLIMATE += [f'{s}_annual_mean',f'{s}_annual_dry_months_le_minus1']+[f'{s}_q{q}_mean' for q in range(1,5)]
VEG=['tci_annual','tvdi_annual','vci_annual','vhi_annual']
IRR=['cdia_irrigated_area_ha','cirrmap250_irrigated_area_ha']
PARAMS={'Ridge':[{'alpha':1},{'alpha':20},{'alpha':100}], 'RandomForest':[{'max_depth':8,'min_samples_leaf':4},{'max_depth':None,'min_samples_leaf':8}], 'XGBoost':[{'max_depth':3,'n_estimators':100},{'max_depth':5,'n_estimators':140}], 'LightGBM':[{'num_leaves':15,'n_estimators':100},{'num_leaves':31,'n_estimators':140}], 'CatBoost':[{'depth':4,'iterations':100},{'depth':6,'iterations':140}]}
def model(name,p):
    imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    if name=='Ridge':return Pipeline([('impute',imputer),('scale',StandardScaler()),('reg',Ridge(**p))])
    if name=='RandomForest': r=RandomForestRegressor(n_estimators=60,random_state=SEED,n_jobs=2,**p)
    elif name=='XGBoost': r=XGBRegressor(learning_rate=.07,subsample=.85,colsample_bytree=.85,reg_lambda=5,objective='reg:squarederror',tree_method='hist',random_state=SEED,n_jobs=2,**p)
    elif name=='LightGBM': r=LGBMRegressor(learning_rate=.07,min_child_samples=15,reg_lambda=5,verbosity=-1,random_state=SEED,n_jobs=2,**p)
    else: r=CatBoostRegressor(learning_rate=.07,l2_leaf_reg=5,random_seed=SEED,thread_count=2,verbose=False,allow_writing_files=False,**p)
    # Explicit transformer wrapper avoids CatBoost/scikit-learn estimator-tag incompatibility.
    class FittedImputedRegressor:
        def fit(self,X,y):
            r.fit(imputer.fit_transform(X),y); return self
        def predict(self,X): return r.predict(imputer.transform(X))
    return FittedImputedRegressor()
def scores(y,p): return dict(n=len(y),mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),r2=float(r2_score(y,p)),bias=float(np.mean(np.asarray(p)-np.asarray(y))))
def splits(d,protocol):
    if protocol=='temporal':yield 1,np.where(d.year<=2014)[0],np.where(d.year.between(2015,2017))[0],np.where(d.year.between(2018,2020))[0]
    else:
        for f,(dev,test) in enumerate(GroupKFold(n_splits=5).split(d,groups=d.county_code),1):
            fi,va=next(GroupShuffleSplit(n_splits=1,test_size=.22,random_state=SEED+f).split(d.iloc[dev],groups=d.iloc[dev].county_code)); yield f,dev[fi],dev[va],test
def design(d,mode,crop,protocol,group):
    c=CLIMATE.copy()
    if group!='climate':c+=VEG+IRR
    if group=='expanded_inputs':c+=['fertilizer_applied_nutrient_quantity','pesticide_use']
    suf='_lag1' if mode=='lagged' else ''
    c=[v+suf for v in c]
    if group=='expanded_static':c += [v for v in d if v.startswith('SoilGrids_')]
    if mode=='lagged' and protocol=='temporal':c += [f'{crop}_yield_t_ha_lag1']
    X=d[['year']+c].astype(float).copy()
    for i in IRR:
        v=i+suf
        if v in X:X[v]=np.log1p(X[v].where(X[v]>=0))
    return X.replace([np.inf,-np.inf],np.nan)
def experiment(d,mode,crop,protocol,group,names,refs,output):
    pred,tune,manifest,coverage=output; target=f'{crop}_yield_t_ha';y=d[target].to_numpy(float); X=design(d,mode,crop,protocol,group)
    base=dict(mode=mode,crop=crop,protocol=protocol,feature_set=group)
    coverage.extend(base|dict(feature=v,nonmissing=int(X[v].notna().sum()),total=len(d)) for v in X)
    for f,fit,val,test in splits(d,protocol):
        dev=np.r_[fit,val]; assert not set(dev)&set(test);assert len(fit)*len(val)*len(test)>0
        if protocol=='temporal': assert d.iloc[fit].year.max()<d.iloc[val].year.min()<=d.iloc[val].year.max()<d.iloc[test].year.min()
        else:
            assert not set(d.iloc[dev].county_code)&set(d.iloc[test].county_code)
            assert not set(d.iloc[fit].county_code)&set(d.iloc[val].county_code)
        for sp,ix in [('inner_fit',fit),('inner_validation',val),('outer_test',test)]:
            manifest.extend(base|dict(fold=f,split=sp,county_code=int(a),year=int(b)) for a,b in d.iloc[ix][['county_code','year']].itertuples(index=False,name=None))
        def save(name,p):
            assert np.isfinite(p).all()
            for i,z in zip(test,p):
                row=d.iloc[i];pred.append(base|dict(fold=f,model=name,county_code=int(row.county_code),year=int(row.year),province=row.province_en,observed=float(y[i]),predicted=float(z)))
        if refs:
            avg=float(y[dev].mean());save('TrainingMean',np.repeat(avg,len(test)))
            trend=LinearRegression().fit(d.iloc[dev][['year']],y[dev]);save('YearTrend',trend.predict(d.iloc[test][['year']]))
            hist=pd.Series(y[dev]).groupby(d.iloc[dev].county_code.to_numpy()).mean();fallback=d.iloc[test].county_code.map(hist).fillna(avg)
            save('CountyMean',fallback.to_numpy())
            if mode=='lagged' and protocol=='temporal':save('Persistence',d.iloc[test][target+'_lag1'].fillna(fallback).to_numpy())
        for name in names:
            candidates=[]
            for p in PARAMS[name]:
                m=model(name,p);m.fit(X.iloc[fit],y[fit]);v=scores(y[val],m.predict(X.iloc[val]));candidates.append((v['rmse'],p));tune.append(base|dict(fold=f,model=name,parameters=json.dumps(p),validation_rmse=v['rmse'],validation_mae=v['mae']))
            best=min(candidates,key=lambda x:x[0])[1];m=model(name,best);m.fit(X.iloc[dev],y[dev]);save(name,m.predict(X.iloc[test]))
        print(mode,crop,protocol,group,'fold',f,'fit/val/test',len(fit),len(val),len(test),flush=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path);parser.add_argument('--output',type=Path);a,_=parser.parse_known_args();root=a.input
    if root is None:
        matches=list(Path('/kaggle/input').rglob('retrospective_modeling_dataset.csv')) if Path('/kaggle/input').exists() else []
        if not matches and Path('yellow_river_preprocessing/retrospective_modeling_dataset.csv').exists():matches=[Path('yellow_river_preprocessing/retrospective_modeling_dataset.csv')]
        if len(matches)!=1:raise ValueError('Attach/extract preprocessing CSVs or specify --input explicitly.')
        root=matches[0].parent
    dest=a.output or Path('/kaggle/working/yellow_river_baselines' if Path('/kaggle/working').exists() else 'yellow_river_baselines');dest.mkdir(parents=True,exist_ok=True)
    files={'retrospective':root/'retrospective_modeling_dataset.csv','lagged':root/'lagged_forecasting_dataset.csv'};data={m:pd.read_csv(f) for m,f in files.items()}
    for d in data.values():assert not d.duplicated(['county_code','year']).any()
    assert data['retrospective'][['county_code','year']].equals(data['lagged'][['county_code','year']])
    for c in CROPS:
        t=f'{c}_yield_t_ha';assert data['retrospective'][t].equals(data['lagged'][t]);tmp=data['retrospective'][['county_code','year',t]].copy();tmp['year']+=1
        chk=data['lagged'][['county_code','year',t+'_lag1']].merge(tmp,on=['county_code','year'],how='left',validate='one_to_one');assert np.allclose(chk[t],chk[t+'_lag1'],equal_nan=True)
    output=([],[],[],[]);cohorts=[]
    for mode,d0 in data.items():
        for crop in CROPS:
            t=f'{crop}_yield_t_ha';d=d0[d0.year.between(2003 if mode=='retrospective' else 2004,2020)&d0[t].notna()].sort_values(['county_code','year']).reset_index(drop=True);assert d[t].between(0,20).all()
            cohorts.append(dict(mode=mode,crop=crop,records=len(d),counties=d.county_code.nunique(),year_start=int(d.year.min()),year_end=int(d.year.max()),lag_yield_available=int(d[t+'_lag1'].notna().sum()) if mode=='lagged' else None))
            for protocol in ['temporal','county_held_out']:
                experiment(d,mode,crop,protocol,'expanded',list(PARAMS),True,output)
                if mode=='retrospective' and crop=='grain':
                    for group in ['climate','expanded_static','expanded_inputs']:experiment(d,mode,crop,protocol,group,['Ridge','LightGBM'],False,output)
    pd.DataFrame(cohorts).to_csv(dest/'cohorts.csv',index=False)
    pred,tune,manifest,cover=map(pd.DataFrame,output);pred['error']=pred.predicted-pred.observed
    for name,d in [('heldout_predictions',pred),('hyperparameter_validation',tune),('split_manifest',manifest),('feature_coverage',cover)]:d.to_csv(dest/(name+'.csv'),index=False)
    keys=['mode','crop','protocol','feature_set','model'];results=[];fold_results=[];regions=[];years=[]
    for k,g in pred.groupby(keys,sort=False):
        assert not g.duplicated(['county_code','year']).any();b=dict(zip(keys,k));results.append(b|scores(g.observed,g.predicted)|dict(counties=g.county_code.nunique(),folds=g.fold.nunique()))
        for f,h in g.groupby('fold'):fold_results.append(b|dict(fold=f)|scores(h.observed,h.predicted))
        for p,h in g.groupby('province'):
            if len(h)>1:regions.append(b|dict(province=p)|scores(h.observed,h.predicted))
        for yr,h in g.groupby('year'):
            if len(h)>1:years.append(b|dict(year=yr)|scores(h.observed,h.predicted))
    res=pd.DataFrame(results).sort_values(keys[:-1]+['rmse']);res.to_csv(dest/'benchmark_metrics.csv',index=False)
    for name,d in [('fold_metrics',fold_results),('province_metrics',regions),('annual_metrics',years)]:pd.DataFrame(d).to_csv(dest/(name+'.csv'),index=False)
    boot=[];rng=np.random.default_rng(SEED)
    for (mode,crop,proto),g in pred[pred.feature_set.eq('expanded')].groupby(['mode','crop','protocol']):
        ref=g[g.model.eq('TrainingMean')][['county_code','year','observed','predicted']].rename(columns={'predicted':'ref'})
        for name,h in g.groupby('model'):
            if name=='TrainingMean':continue
            j=h.merge(ref,on=['county_code','year','observed'],validate='one_to_one');assert len(j)==len(ref);j['a']=(j.predicted-j.observed)**2;j['b']=(j.ref-j.observed)**2;j['n']=1
            sums=j.groupby('county_code')[['a','b','n']].sum().to_numpy();ss=sums[rng.integers(len(sums),size=(2000,len(sums)))].sum(axis=1);delta=np.sqrt(ss[:,0]/ss[:,2])-np.sqrt(ss[:,1]/ss[:,2]);lo,hi=np.quantile(delta,[.025,.975]);boot.append(dict(mode=mode,crop=crop,protocol=proto,model=name,reference='TrainingMean',delta_rmse=float(np.sqrt(j.a.mean())-np.sqrt(j.b.mean())),ci95_lower=float(lo),ci95_upper=float(hi),county_clusters=len(sums),replicates=2000))
    pd.DataFrame(boot).to_csv(dest/'paired_county_bootstrap.csv',index=False)
    # Diagnostic sensitivity: retain all original training sets and predictions, but recompute
    # wheat scores excluding flagged heldout observations >10 t/ha (not retraining).
    sensitivity=[]
    for key,g in pred[(pred.crop=='wheat')&(pred.feature_set=='expanded')].groupby(keys):
        h=g[g.observed<=10]; base=dict(zip(keys,key)); sensitivity.append(base|{'n_full':len(g),'n_without_flagged':len(h),'flagged_test_rows':len(g)-len(h),'rmse_full':scores(g.observed,g.predicted)['rmse'],'rmse_without_flagged':scores(h.observed,h.predicted)['rmse']})
    pd.DataFrame(sensitivity).to_csv(dest/'wheat_test_outlier_sensitivity.csv',index=False)
    tkeys=['mode','crop','protocol','feature_set','fold','model']
    tune.loc[tune.groupby(tkeys).validation_rmse.idxmin()].to_csv(dest/'selected_hyperparameters.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    for mode in data:
        for proto in ['temporal','county_held_out']:
            r=res[(res['mode']==mode)&(res.crop=='grain')&(res.protocol==proto)&(res.feature_set=='expanded')].sort_values('rmse',ascending=False);fig,ax=plt.subplots(figsize=(7,4.2));bars=ax.barh(r.model,r.rmse);ax.bar_label(bars,fmt='%.3f',padding=3);ax.set_xlim(0,r.rmse.max()*1.18);ax.set_xlabel('RMSE (t/ha; lower is better)');ax.set_title(f'Grain yield | {mode} | {proto.replace("_"," ")}');fig.tight_layout();fig.savefig(dest/f'grain_{mode}_{proto}_rmse.png',dpi=600);plt.close(fig)
    r=res[(res.crop=='grain')&(res['mode']=='retrospective')&res.model.isin(['Ridge','LightGBM'])]
    q=r.pivot(index='feature_set',columns=['protocol','model'],values='rmse').reindex(['climate','expanded','expanded_static','expanded_inputs']);q.index=['Climate only','+ Vegetation / irrigation','+ Soil','+ Farm inputs'];q.columns=[('County holdout' if a=='county_held_out' else 'Temporal')+' | '+b for a,b in q.columns]
    fig,ax=plt.subplots(figsize=(8,4.7));q.plot.bar(ax=ax,rot=12);ax.set_ylabel('RMSE (t/ha)');ax.set_xlabel('Matched test cohort / feature group');ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(0.5,1.22),ncol=2,frameon=False);fig.tight_layout();fig.savefig(dest/'grain_feature_group_comparison.png',dpi=600);plt.close(fig)
    metadata={'seed':SEED,'source_sha256':{m:hashlib.sha256(f.read_bytes()).hexdigest() for m,f in files.items()},'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'xgboost':xgboost.__version__,'lightgbm':lightgbm.__version__,'catboost':catboost.__version__,'pandas':pd.__version__,'numpy':np.__version__},'temporal':{'inner_fit_end':2014,'inner_validation':[2015,2017],'final_refit_end':2017,'test':[2018,2020]},'spatial':'Five county-disjoint GroupKFold outer folds, one GroupShuffleSplit inner validation per outer fold (22% development counties); all years represented, not simultaneous unseen-time transfer. Lagged spatial models exclude all target history.','model_selection':'Minimum inner-validation RMSE per candidate; refit all development rows. No test tuning.','features':'22 climate variables, 4 vegetation variables, 2 log1p-transformed irrigation area variables, year. Lagged temporal additionally uses previous-year own yield (rolling evaluation). CountyMean and Persistence reference use training outcomes or prior observed own yield. No current crop yields, production/area or identifiers in ML feature matrices.','missing':'Training-fold median + missingness indicators. No target imputation; no dropping rows for predictor missingness; candidate values not used.','ablation':'Grain-only matched-cohort comparison of climate, expanded, expanded+18 static soil variables, expanded+fertilizer/pesticide; two models. Static vintage and input units remain unverified.','bootstrap':'County-cluster percentile intervals of paired RMSE differences versus TrainingMean, 2000 replicates of fixed heldout predictions; no multiplicity correction or retraining uncertainty.','limitations':['Contemporaneous features are retrospective, not forecasts. Prior-year feature publication dates, product vintages, and calendar timing are not independently verified.','Lagged temporal includes prior-year observed yield where available; rolling hindcast, not fixed-origin multiyear prediction.','County-held-out is not spatially buffered or prefecture-held-out; nearby counties may share climate and data sources.','Irrigation areas are absolute county totals, not irrigated fractions, and cannot identify causal irrigation effects.','Target quality screening 20 t/ha is provisional. Missingness may be nonrandom.','Test results serve as exploratory baseline; a new locked test or nested evaluation is needed for confirmatory claims after method development.'],'cohorts':cohorts}
    (dest/'experiment_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8');print('COMPLETED',flush=True)
if __name__=='__main__':main()
