from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, roc_auc_score, precision_recall_curve
from threadpoolctl import threadpool_limits
import joblib
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['stake_eth','missed_current','latency_current','miss_rate_20','fail_rate_20','latency_avg_20','double_sign_100']
TARGET='failure_next_epoch'
ORDER=['honest','unreliable','high_latency','malicious']

def split_data(df):
    return df[df.epoch<=3500].copy(),df[df.epoch.between(3501,4250)].copy(),df[df.epoch>4250].copy()

def threshold_for(y,scores):
    p,r,t=precision_recall_curve(y,scores)
    f=np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],out=np.zeros_like(t),where=(p[:-1]+r[:-1])>0)
    return float(t[np.argmax(f)])

def evaluate(y,s,t):
    pred=s>=t
    return dict(precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),pr_auc=float(average_precision_score(y,s)),roc_auc=float(roc_auc_score(y,s)),threshold=float(t))

def train_models(df):
    train,val,test=split_data(df)
    models={
      'Logistic Regression':('logistic_regression',make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=300,random_state=35))),
      'Random Forest':('random_forest',make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=60,max_depth=12,min_samples_leaf=20,random_state=35,n_jobs=2))),
      'Histogram Gradient Boosting':('hist_gradient_boosting',make_pipeline(SimpleImputer(strategy='median'),HistGradientBoostingClassifier(max_iter=100,learning_rate=.08,max_leaf_nodes=23,l2_regularization=1,early_stopping=False,random_state=35)))}
    results={'Baseline':evaluate(test[TARGET],test.miss_rate_20,threshold_for(val[TARGET],val.miss_rate_20))}
    for name,(filename,model) in models.items():
        print('Training:',name,flush=True)
        with threadpool_limits(limits=2):
            model.fit(train[FEATURES],train[TARGET]); v=model.predict_proba(val[FEATURES])[:,1]; s=model.predict_proba(test[FEATURES])[:,1]
        threshold=threshold_for(val[TARGET],v)
        results[name]=evaluate(test[TARGET],s,threshold)
        joblib.dump({'model':model,'features':FEATURES,'threshold':threshold},ROOT/'models'/f'{filename}.joblib',compress=3)
    pd.DataFrame(results).T.to_csv(ROOT/'models'/'metrics.csv',index_label='model')
    return {'records':len(df),'split':dict(train=len(train),validation=len(val),test=len(test)),'test_failure_rate':float(test[TARGET].mean()),'features':FEATURES,'pr_auc_definition':'average_precision_score','models':results}

def plot_all(raw,df):
    out=ROOT/'figures'; out.mkdir(exist_ok=True)
    colors=['#29815a','#d29336','#4985c5','#bd5151']
    def save(fig,n):
        fig.tight_layout(); fig.savefig(out/f'fig_{n:02}.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5)); counts=raw.groupby('behavior_profile').validator_id.nunique().reindex(ORDER); ax.bar(ORDER,counts,color=colors); ax.bar_label(ax.containers[0]); ax.set(title='Validator profiles',ylabel='Validators'); save(fig,1)
    fig,ax=plt.subplots(figsize=(8,4.5)); rates=raw.groupby('behavior_profile').missed.mean().reindex(ORDER)*100; ax.bar(ORDER,rates,color=colors); ax.bar_label(ax.containers[0],fmt='%.2f%%'); ax.set(title='Missed duties by profile',ylabel='Missed duties (%)'); save(fig,2)
    fig,ax=plt.subplots(figsize=(8,4.5)); bins=np.linspace(0,3500,71)
    for p,c in zip(ORDER,colors): ax.hist(raw.loc[raw.behavior_profile==p,'latency_ms'].dropna(),bins=bins,density=True,histtype='step',label=p,color=c,linewidth=1.7)
    ax.set(title='Latency distributions',xlabel='Latency (ms)',ylabel='Density'); ax.legend(); save(fig,3)
    fig,ax=plt.subplots(figsize=(8,4.5)); missing=raw[['stake_eth','missed','double_sign','latency_ms','failure_current']].isna().mean()*100; ax.bar(missing.index,missing,color='#4985c5'); ax.bar_label(ax.containers[0],fmt='%.2f%%'); ax.tick_params(axis='x',rotation=20); ax.set(title='Missing values',ylabel='Missing (%)'); save(fig,4)
    corr=df[FEATURES+[TARGET]].corr(); fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(corr)),corr.columns,rotation=45,ha='right'); ax.set_yticks(range(len(corr)),corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax); ax.set_title('Feature correlations'); save(fig,5)
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.boxplot([raw.loc[raw.behavior_profile==p,'latency_ms'].dropna() for p in ORDER],tick_labels=ORDER,flierprops={'markersize':1,'alpha':.15}); ax.axhline(1500,linestyle='--',color='red',label='1500 ms'); ax.set(title='Latency outliers',ylabel='Latency (ms)'); ax.legend(); save(fig,6)
    fig,ax=plt.subplots(figsize=(9,4.5)); rate=raw.groupby('epoch').failure_current.mean(); ax.plot(rate.index,rate.rolling(50,min_periods=1).mean(),label='50-epoch rolling mean'); ax.set(title='Failure rate over epochs',xlabel='Epoch',ylabel='Failure rate'); ax.legend(); save(fig,7)
    return {'missed_by_profile':(raw.groupby('behavior_profile').missed.mean()*100).to_dict(),'missing_latency_pct':float(raw.latency_ms.isna().mean()*100),'latency_above_1500_pct':float((raw.latency_ms>1500).mean()*100),'target_correlations':corr[TARGET].drop(TARGET).to_dict()}

def main():
    raw=pd.read_csv(ROOT/'data'/'validator_epochs_raw.csv.gz'); df=pd.read_csv(ROOT/'data'/'validator_epochs.csv.gz'); (ROOT/'models').mkdir(exist_ok=True)
    stats=plot_all(raw,df); results=train_models(df); results['eda']=stats
    config=ROOT/'data'/'simulation_config.json'
    if config.exists(): results['seed']=json.loads(config.read_text(encoding='utf-8'))['seed']
    (ROOT/'models'/'analysis_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(pd.DataFrame(results['models']).T.round(4).to_string()); print('Data split:',results['split']); print(f"Test failures: {results['test_failure_rate']:.2%}"); print('Seven figures saved to figures/; models and metrics saved to models/')
if __name__=='__main__': main()
