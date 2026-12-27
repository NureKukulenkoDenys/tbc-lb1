from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 35
EPOCHS = 5000
PROFILES = {
    'honest':       (25, .0092, .009, 100, .0001),
    'unreliable':   (10, .1983, .22, 230, .0004),
    'high_latency': (10, .0839, .11, 650, .0002),
    'malicious':    (5,  .1296, .16, 260, .018),
}

def simulate(seed=SEED, epochs=EPOCHS):
    if epochs < 32:
        raise ValueError('At least 32 epochs are required')
    rng = np.random.default_rng(seed)
    frames = []
    validator_id = 0
    for profile, (count, miss_rate, bad_fraction, latency_base, double_rate) in PROFILES.items():
        for _ in range(count):
            validator_id += 1
            stake = int(rng.integers(16,65))
            bad = np.zeros(epochs, dtype=bool)
            bad[0] = rng.random() < bad_fraction
            switches = rng.random(epochs)
            # A persistent hidden operating condition produces bursts of failures.
            exit_rate = .16
            enter_rate = bad_fraction * exit_rate / (1-bad_fraction)
            for t in range(1,epochs):
                bad[t] = switches[t] >= exit_rate if bad[t-1] else switches[t] < enter_rate
            p_bad = .78 if profile != 'honest' else .55
            p_good = max(.001, (miss_rate-bad_fraction*p_bad)/(1-bad_fraction))
            missed = (rng.random(epochs) < np.where(bad,p_bad,p_good)).astype(np.int8)
            double = (rng.random(epochs) < double_rate*np.where(bad,2,1)).astype(np.int8)
            # Latency is observable even when a task is missed; rare values are absent.
            latency = rng.lognormal(np.log(latency_base), .45, epochs) + bad*rng.lognormal(np.log(850), .48, epochs)
            failure = ((missed==1)|(double==1)|(latency>1500)).astype(np.int8)
            latency[rng.random(epochs)<.0039] = np.nan
            frames.append(pd.DataFrame({'validator_id':validator_id,'behavior_profile':profile,'epoch':np.arange(1,epochs+1),'stake_eth':stake,'missed':missed,'double_sign':double,'latency_ms':np.round(latency,2),'failure_current':failure}))
    return pd.concat(frames,ignore_index=True)

def prepare(raw):
    df = raw.sort_values(['validator_id','epoch']).copy()
    g = df.groupby('validator_id',sort=False)
    df['missed_current'] = df['missed']
    df['latency_current'] = df['latency_ms']
    df['miss_rate_20'] = g['missed'].transform(lambda s:s.rolling(20,min_periods=1).mean())
    df['fail_rate_20'] = g['failure_current'].transform(lambda s:s.rolling(20,min_periods=1).mean())
    df['latency_avg_20'] = g['latency_ms'].transform(lambda s:s.rolling(20,min_periods=1).mean())
    df['double_sign_100'] = g['double_sign'].transform(lambda s:s.rolling(100,min_periods=1).sum())
    df['failure_next_epoch'] = g['failure_current'].shift(-1)
    # First 30 observations are a warm-up; the last observation has no future target.
    df = df.loc[(df['epoch']>30)&df['failure_next_epoch'].notna()].copy()
    df['failure_next_epoch'] = df['failure_next_epoch'].astype('int8')
    return df.reset_index(drop=True)

def main():
    p = argparse.ArgumentParser(description='Generate synthetic validator telemetry')
    p.add_argument('--seed',type=int,default=SEED)
    args = p.parse_args()
    raw = simulate(args.seed)
    ready = prepare(raw)
    out = ROOT/'data'; out.mkdir(exist_ok=True)
    raw.to_csv(out/'validator_epochs_raw.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    ready.to_csv(out/'validator_epochs.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    (out/'simulation_config.json').write_text(json.dumps({'seed':args.seed,'epochs':EPOCHS},indent=2),encoding='utf-8')
    print(f'Raw records: {len(raw):,}; prepared records: {len(ready):,}')
    print(raw.groupby('behavior_profile')['validator_id'].nunique().to_string())
    print('Missed duties (%):'); print((raw.groupby('behavior_profile')['missed'].mean()*100).round(2).to_string())
    print(f'Missing latency: {raw.latency_ms.isna().mean():.2%}; target failures: {ready.failure_next_epoch.mean():.2%}')
    print('Saved to data/')

if __name__=='__main__':
    main()
