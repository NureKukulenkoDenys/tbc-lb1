import unittest
import numpy as np
import pandas as pd
from scripts.simulate import simulate,prepare
from scripts.analyze import split_data,FEATURES,TARGET,threshold_for,evaluate

class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=simulate()
        cls.ready=prepare(cls.raw)

    def test_population_and_counts(self):
        self.assertEqual(len(self.raw),250000)
        self.assertEqual(len(self.ready),248450)
        self.assertEqual(self.raw.groupby('behavior_profile').validator_id.nunique().to_dict(),{'honest':25,'unreliable':10,'high_latency':10,'malicious':5})
        self.assertTrue(self.raw.groupby('validator_id').epoch.nunique().eq(5000).all())

    def test_seed_reproducible(self):
        pd.testing.assert_frame_equal(simulate(35,100),simulate(35,100))
        self.assertFalse(simulate(35,100).equals(simulate(36,100)))

    def test_domains_and_uniqueness(self):
        self.assertFalse(self.raw.duplicated(['validator_id','epoch']).any())
        self.assertTrue(self.raw.stake_eth.between(16,64).all())
        for col in ['missed','double_sign','failure_current']:
            self.assertTrue(self.raw[col].isin([0,1]).all())
        self.assertTrue((self.raw.latency_ms.dropna()>=0).all())

    def test_next_epoch_target(self):
        future=self.raw[['validator_id','epoch','failure_current']].copy()
        future['epoch']-=1
        merged=self.ready.merge(future,on=['validator_id','epoch'],suffixes=('','_actual'))
        self.assertEqual(len(merged),len(self.ready))
        np.testing.assert_array_equal(merged[TARGET],merged.failure_current_actual)

    def test_rolling_features_no_future(self):
        a=prepare(self.raw)
        modified=self.raw.copy()
        modified.loc[modified.epoch>3000,'missed']=1
        modified.loc[modified.epoch>3000,'latency_ms']=999999
        b=prepare(modified)
        pd.testing.assert_frame_equal(a.loc[a.epoch<=3000,FEATURES],b.loc[b.epoch<=3000,FEATURES])
        self.assertTrue(a.miss_rate_20.between(0,1).all())
        self.assertTrue(a.double_sign_100.between(0,100).all())

    def test_chronological_split_and_metrics(self):
        train,val,test=split_data(self.ready)
        self.assertEqual([len(train),len(val),len(test)],[173500,37500,37450])
        self.assertLess(train.epoch.max(),val.epoch.min()); self.assertLess(val.epoch.max(),test.epoch.min())
        self.assertFalse(set(FEATURES)&{'validator_id','behavior_profile',TARGET,'epoch'})
        t=threshold_for(val[TARGET],val.miss_rate_20)
        result=evaluate(test[TARGET],test.miss_rate_20,t)
        self.assertTrue(all(0<=v<=1 for v in result.values()))

if __name__=='__main__': unittest.main()
