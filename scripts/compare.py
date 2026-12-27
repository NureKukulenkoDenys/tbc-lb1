"""Post-training analysis. Run after scripts/analyze.py with locally trained models."""
from pathlib import Path
import joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,precision_recall_curve
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
d=pd.read_csv(ROOT/'data/validator_epochs.csv.gz')
raw=pd.read_csv(ROOT/'data/validator_epochs_raw.csv.gz')
df=d[d.epoch>4250].sort_values(['epoch','validator_id']).copy()
y=df.failure_next_epoch.to_numpy()
print('positives',d.failure_next_epoch.sum(),y.sum(),d[d.epoch<=3500].failure_next_epoch.sum(),d[d.epoch.between(3501,4250)].failure_next_epoch.sum())
print('duplicate',raw.duplicated(['validator_id','epoch']).sum(),'missing',raw.latency_ms.isna().sum(),(raw.latency_ms>1500).sum())
print(raw.groupby('behavior_profile').agg({'failure_current':'mean','double_sign':'sum','stake_eth':'mean'}))
fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained')
scores={}
for k,color in zip(['Baseline','Logistic Regression','Random Forest','Histogram Gradient Boosting'],['#897965','#354d87','#008776','#cb5a29']):
 if k=='Baseline': p=df.miss_rate_20.to_numpy();t=.15
 else:
  b=joblib.load(ROOT/'models'/(k.lower().replace('histogram','hist').replace(' ','_')+'.joblib'))
  with threadpool_limits(2): p=b['model'].predict_proba(df[b['features']])[:,1]
  t=b['threshold']
 scores[k]=p
 print(k,confusion_matrix(y,p>=t).ravel())
 pr,re,_=precision_recall_curve(y,p)
 ax.step(re,pr,where='post',label=k,color=color,lw=1.4)
ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Повнота',ylabel='Точність позитивних прогнозів')
ax.legend(fontsize=8);ax.grid(alpha=.17);fig.savefig(ROOT/'figures/precision.png',dpi=175)
s=df.stake_eth.to_numpy().reshape(-1,50)
p=scores[k].reshape(-1,50)
r=np.full(50,9000)
miss=raw[raw.epoch>4251].sort_values(['epoch','validator_id'])
assert np.array_equal(miss.failure_current,y)
obs=miss.missed.to_numpy().reshape(-1,50)
sel=[]
for v in p:
 r=np.clip(r+np.clip(np.rint(10000*(1-v))-r,-500,500),1000,10000)
 sel.append(r.copy())
weights=s*np.array(sel)/10000
out=pd.DataFrame({'epoch':np.arange(4252,5001)})
for label,w in [('stake',s),('reputation',weights)]:
 prob=w/w.sum(axis=1,keepdims=True)
 out[label]=(obs*prob).sum(axis=1)
 print(label,'miss',out[label].mean(),'failure',(y.reshape(-1,50)*prob).sum(1).mean(),'HHI',np.sum(prob**2,axis=1).mean(),'max',prob.max())
out.to_csv(ROOT/'models/selection.csv',index=False)
fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
for key,title,color in [('stake','Лише стейк','#375484'),('reputation','Стейк і репутація','#008776')]:
 ax.plot(out.epoch,100*out[key].rolling(50).mean(),label=title,color=color,lw=1.5)
ax.set(xlabel='Епоха результату',ylabel='Очікувана частка пропусків, %');ax.grid(alpha=.17);ax.legend(ncol=2,fontsize=9);fig.savefig(ROOT/'figures/selection.png',dpi=180)
