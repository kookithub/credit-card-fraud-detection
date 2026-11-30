"""EDA 02: duplicates, id-order signal, partial-key matches train<->test."""
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path
R = str(Path(__file__).resolve().parents[2] / 'data') + '/'
tr = pd.read_csv(R+'raw/train.csv'); te = pd.read_csv(R+'raw/test.csv')
y = tr.is_fraud.values
F = [c for c in tr.columns if c not in ('id','is_fraud')]

# exact duplicates inside train, inside test, and between them
print('dup rows: train', tr.duplicated(F).sum(), 'test', te.duplicated(F).sum(),
      'train-test', tr[F].merge(te[F].drop_duplicates(), on=F, how='inner').shape[0])
# does the row id carry signal?
print('id AUC', round(roc_auc_score(y, tr.id), 4))

# partial keys: combos of high-cardinality columns. A shared key with a useful leave-one-out fraud rate would be a leak.
for key in [['account_balance_usd'], ['amount_usd','account_balance_usd'], ['account_balance_usd','customer_age'], ['amount_usd','hours_since_last_txn'], ['distance_from_home_km','account_balance_usd']]:
    g = tr.groupby(key).is_fraud.agg(['sum','count'])
    cnt = tr[key].merge(g, left_on=key, right_index=True, how='left')
    loo = (cnt['sum']-y)/(cnt['count']-1)
    m = cnt['count']>1
    print(key, 'share w/ partner', m.mean().round(3), 'LOO-rate auc', round(roc_auc_score(y[m], loo[m]),4), 'test share in train', te[key].merge(g, left_on=key, right_index=True, how='inner').shape[0]/len(te))
