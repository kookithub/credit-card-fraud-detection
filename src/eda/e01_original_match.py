"""EDA 01: how synthetic train/test values relate to the original 20k dataset."""
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path
R = str(Path(__file__).resolve().parents[2] / 'data') + '/'
tr = pd.read_csv(R+'raw/train.csv'); te = pd.read_csv(R+'raw/test.csv')
og = pd.read_csv(R+'external/original/credit_card_fraud_2026.csv')
print(tr.shape, te.shape, og.shape, 'fraud', tr.is_fraud.mean(), og.is_fraud.mean())
print(tr.dtypes.value_counts())
num = [c for c in tr.columns if c not in ('id','is_fraud') and tr[c].dtype != object and tr[c].dtype != bool]
for c in num:
    s_og = set(og[c]); in_og = tr[c].isin(s_og)
    auc = roc_auc_score(tr.is_fraud, in_og) if in_og.nunique()>1 else np.nan
    print(f'{c:26s} nuniq tr={tr[c].nunique():7d} te={te[c].nunique():7d} og={og[c].nunique():6d} | tr in og={in_og.mean():.3f} te in og={te[c].isin(s_og).mean():.3f} fr(in)={tr.is_fraud[in_og].mean():.4f} fr(out)={tr.is_fraud[~in_og].mean():.4f} auc={auc:.4f}')
# map each value to original label mean
for c in ['account_balance_usd','amount_usd','distance_from_home_km','hours_since_last_txn']:
    m = og.groupby(c).is_fraud.mean(); v = tr[c].map(m)
    ok = v.notna()
    print(c, 'mapped', ok.mean(), 'auc of og label among mapped', roc_auc_score(tr.is_fraud[ok], v[ok]) if ok.sum() else None)
