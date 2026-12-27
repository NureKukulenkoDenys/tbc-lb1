from pathlib import Path
import argparse
import json
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description='Predict next-epoch failure and demonstrate reputation update (off-chain)')
    p.add_argument('--validator',type=int,default=15); p.add_argument('--epoch',type=int,default=4999); p.add_argument('--reputation',type=int,default=9000)
    a=p.parse_args()
    if not 1000<=a.reputation<=10000: p.error('Reputation must be 1000..10000')
    df=pd.read_csv(ROOT/'data'/'validator_epochs.csv.gz')
    row=df[(df.validator_id==a.validator)&(df.epoch==a.epoch)]
    if row.empty: p.error('No record for this validator/epoch (valid IDs 1..50; epochs 31..4999)')
    results=json.loads((ROOT/'models'/'analysis_results.json').read_text(encoding='utf-8'))
    files={'Logistic Regression':'logistic_regression','Random Forest':'random_forest','Histogram Gradient Boosting':'hist_gradient_boosting'}
    # Deployment example fixed to HGB; the test set is not used to choose a deployed model.
    name='Histogram Gradient Boosting'
    bundle=joblib.load(ROOT/'models'/f'{files[name]}.joblib')
    risk=float(bundle['model'].predict_proba(row[bundle['features']])[0,1]); target=max(1000,min(10000,round(10000*(1-risk))))
    new=max(1000,min(10000,a.reputation+max(-500,min(500,target-a.reputation))))
    stake=int(row.stake_eth.iloc[0])
    print(f'Validator: {a.validator}; epoch: {a.epoch}; profile (analysis only): {row.behavior_profile.iloc[0]}')
    print(f'Stake: {stake} ETH (simulated); model: {name}; risk: {risk:.2%}; threshold: {bundle["threshold"]:.4f}')
    print(f'Predicted failure: {int(risk>=bundle["threshold"])}; actual next-epoch failure (for verification only): {int(row.failure_next_epoch.iloc[0])}')
    print(f'Reputation: {a.reputation} -> target {target} -> updated {new}; selection weight: {stake*new/10000:.4f}')
    print('Off-chain demonstration only. No transaction or financial penalty.')
if __name__=='__main__': main()
