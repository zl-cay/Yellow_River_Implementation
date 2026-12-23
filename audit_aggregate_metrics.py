import pandas as pd,numpy as np,hashlib,json
from pathlib import Path
r=Path('/kaggle/working/yellow_river_run'); out=r/'yellow_river_submission'; p=r/'yellow_river_carenet_lite'; e=r/'yellow_river_carenet'; b=r/'yellow_river_baselines'; a=r/'yellow_river_preprocessing'
report={}
def metric(g):
 y=g.observed.to_numpy(); f=g.predicted.to_numpy(); err=f-y; ss=((y-y.mean())**2).sum(); return pd.Series(dict(n=len(y),mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),r2=1-(err**2).sum()/ss if ss else np.nan,bias=err.mean()))
def check(pred,metrics,keys,name):
 d=pd.read_csv(pred); m=pd.read_csv(metrics); v=d.groupby(keys,sort=False).apply(metric,include_groups=False).reset_index(); j=m.merge(v,on=keys,suffixes=('_stored','_computed'),validate='one_to_one'); assert len(j)==len(m)==len(v),(name,len(j),len(m),len(v)); maxdiff={}
 for k in ['n','mae','rmse','r2','bias']:
  x=j[k+'_stored']; z=j[k+'_computed']; assert np.allclose(x,z,atol=1e-8,rtol=1e-8,equal_nan=True),(name,k); maxdiff[k]=float(np.nanmax(abs(x-z)))
 report[name]={'prediction_rows':len(d),'metric_groups':len(j),'max_abs_discrepancy':maxdiff}; return d,v
bd,bm=check(b/'heldout_predictions.csv',b/'benchmark_metrics.csv',['mode','crop','protocol','feature_set','model'],'baseline')
ed,em=check(e/'predictions.csv',e/'benchmark_metrics.csv',['mode','crop','protocol','model'],'exploratory')
d,m=check(p/'predictions.csv',p/'metrics.csv',['crop','protocol','model'],'locked')
_,sub=check(p/'predictions.csv',p/'lag_availability_metrics.csv',['crop','protocol','model','lag_available'],'history_strata') if False else (None,None)
sub=d[d.protocol=='rolling_temporal'].groupby(['crop','protocol','model','lag_available']).apply(metric,include_groups=False).reset_index(); actual=pd.read_csv(p/'lag_availability_metrics.csv'); j=actual.merge(sub,on=['crop','protocol','model','lag_available'],suffixes=('_s','_c'),validate='one_to_one'); assert len(j)==len(actual)==len(sub)
for k in ['n','mae','rmse','r2','bias']: assert np.allclose(j[k+'_s'],j[k+'_c'],atol=1e-8,equal_nan=True)
report['history_strata']={'groups':len(j),'matched':True}
interval=pd.read_csv(p/'interval_predictions.csv'); interval['hit']=interval.observed.between(interval.lower,interval.upper); assert (interval.hit==interval.covered).all(); assert np.allclose(interval.upper-interval.lower,interval.width); im=interval.groupby('crop').agg(n=('hit','size'),coverage=('hit','mean'),mean_width=('width','mean'),calibration_n=('calibration_n','first')).reset_index(); j=im.merge(pd.read_csv(p/'interval_metrics.csv'),on='crop',suffixes=('_c','_s'))
for k in ['n','coverage','mean_width','calibration_n']:assert np.allclose(j[k+'_c'],j[k+'_s'])
report['intervals']={'rows':len(interval),'all_matched':True}
# repeat the source bootstrap loop exactly (one shared RNG across comparisons)
print('code bootstrap excerpt:')
print('\n'.join((r/'yellow_river_carenet_lite.py').read_text().splitlines()[121:136]))
meta=json.loads((p/'metadata.json').read_text()); hashes={f:hashlib.sha256((a/f).read_bytes()).hexdigest() for f in meta['input_sha256']}; assert hashes==meta['input_sha256']; assert hashlib.sha256((p/'protocol_lock.json').read_bytes()).hexdigest()==meta['protocol_sha256']; report['input_and_protocol_hashes_match']=True
print('all metrics matched',report)
print('year metrics',pd.read_csv(p/'year_metrics.csv').query("model == 'CARE-Net-Lite' and protocol == 'rolling_temporal'").to_string(index=False))
for c,g in d[(d.model=='CARE-Net-Lite')&(d.protocol=='rolling_temporal')].groupby('crop'):
 err=(g.predicted-g.observed)**2;print(c,'SSE fraction missing-lag',err[g.lag_available==0].sum()/err.sum())
report['notes']='Metrics recomputed from saved predictions, not a new training run.'
(out/'Numerical_audit.json').write_text(json.dumps(report,indent=2)); m.to_csv(out/'S2_Table.csv',index=False); pd.concat([bm.assign(experiment='conventional baseline'),em.assign(experiment='exploratory CARE-Net')],ignore_index=True).to_csv(out/'S1_Table.csv',index=False)
