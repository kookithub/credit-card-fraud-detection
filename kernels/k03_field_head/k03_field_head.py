"""K03: 'field head' members on the GPT-2 storyteller per-field evidence.
The public K9 TPU run (mojjeed/gpt-2-storyteller-on-a-tpu-v5e-8) saved, for every row, 24 per-field log-likelihood
ratios log p(field | label=1) - log p(field | label=0) from the fold model that did not see the row.
Their plain sum is the storyteller. Here a learner re-weights them (the generator sampled at T~0.7, so the
right weight per field need not be 1) and can mix them with raw columns.
Standard folds SKF(5, shuffle, 42). Writes oof_<name>.npy / test_<name>.npy."""
import glob, os, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

t0 = time.time()
def log(*a): print(f'[{(time.time()-t0)/60:5.1f}m]', *a, flush=True)
comp = os.path.dirname([p for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'playground-series-s6e11' in p][0])
tr = pd.read_csv(f'{comp}/train.csv'); te = pd.read_csv(f'{comp}/test.csv')
y = tr.is_fraud.values.astype(int); N, NT = len(tr), len(te)
fold = np.zeros(N, int)
for f, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y)): fold[v] = f

def load_fields(tag):
    p0 = glob.glob(f'/kaggle/input/**/parts/{tag}_f0_val_idx.npy', recursive=True)
    if not p0: return None
    d = os.path.dirname(p0[0]); F = None; FT = 0
    for f in range(5):
        vi = np.load(f'{d}/{tag}_f{f}_val_idx.npy'); fo = np.load(f'{d}/{tag}_f{f}_oof.npy'); ft = np.load(f'{d}/{tag}_f{f}_test.npy')
        if F is None: F = np.full((N, fo.shape[1]), np.nan, np.float32)
        F[vi] = fo; FT = FT + ft / 5
        assert np.all(fold[vi] == f), 'fold mismatch'
    assert not np.isnan(F).any()
    return F, FT.astype(np.float32)

F, FT = load_fields('gpt2tffields')
log('fields', F.shape, 'sum AUC', roc_auc_score(y, F.sum(1)))
for j in range(F.shape[1]): print(j, round(roc_auc_score(y, F[:, j]), 4), end=' | ')
print()

CATS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
X0 = tr.drop(columns=['id', 'is_fraud']).copy(); XT0 = te.drop(columns=['id']).copy()
for c in X0.columns:
    if c in CATS:
        cats = sorted(set(X0[c]) | set(XT0[c])); X0[c] = pd.Categorical(X0[c], cats).codes; XT0[c] = pd.Categorical(XT0[c], cats).codes
    else:
        X0[c] = X0[c].astype(float); XT0[c] = XT0[c].astype(float)

def save(name, oof, test):
    fa = [roc_auc_score(y[fold == f], oof[fold == f]) for f in range(5)]
    log(f'{name:24s} OOF {roc_auc_score(y, oof):.6f} folds {np.round(fa, 5)}')
    np.save(f'oof_{name}.npy', oof.astype(np.float32)); np.save(f'test_{name}.npy', test.astype(np.float32))

# 1. logistic re-weighting of the 24 field LLRs (+ squares to allow saturation)
for nm, A, AT in [('fh_glm', F, FT), ('fh_glm2', np.c_[F, np.sign(F) * F**2], np.c_[FT, np.sign(FT) * FT**2])]:
    mu, sd = A.mean(0), A.std(0) + 1e-6; A = (A - mu) / sd; AT = (AT - mu) / sd
    oof = np.zeros(N)
    for f in range(5):
        m = LogisticRegression(C=1.0, max_iter=1000).fit(A[fold != f], y[fold != f]); oof[fold == f] = m.decision_function(A[fold == f])
    m = LogisticRegression(C=1.0, max_iter=1000).fit(A, y); save(nm, oof, m.decision_function(AT))
    print('coef', np.round(m.coef_[0][:24] / sd[:24] if nm == 'fh_glm' else m.coef_[0][:5], 3))

# 2. LightGBM on fields (+ raw columns), boosted from the field-sum logit
def lgb_member(name, X, XT, init, initT, leaves, lr=0.03):
    P = dict(objective='binary', learning_rate=lr, num_leaves=leaves, min_data_in_leaf=200, feature_fraction=0.7,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=os.cpu_count())
    oof = np.zeros(N); its = []
    for f in range(5):
        a, b = fold != f, fold == f
        # inner early stopping on 10% of the training part, never on the scored fold
        rng = np.random.default_rng(f); ia = np.flatnonzero(a); rng.shuffle(ia); es, fit = ia[:len(ia) // 10], ia[len(ia) // 10:]
        dt = lgb.Dataset(X[fit], y[fit], init_score=init[fit]); dv = lgb.Dataset(X[es], y[es], init_score=init[es])
        bst = lgb.train(P, dt, 5000, valid_sets=[dv], callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = init[b] + bst.predict(X[b], raw_score=True); its.append(bst.best_iteration)
    bst = lgb.train(P, lgb.Dataset(X, y, init_score=init), int(np.mean(its) * 1.1))
    save(name, oof, initT + bst.predict(XT, raw_score=True)); log(name, 'iters', its)

s, sT = F.sum(1), FT.sum(1)
lgb_member('fh_lgb_fields', F, FT, s, sT, 4)
lgb_member('fh_lgb_fields_raw', np.c_[F, X0.values].astype(np.float32), np.c_[FT, XT0.values].astype(np.float32), s, sT, 4)
lgb_member('fh_lgb_fields_raw15', np.c_[F, X0.values].astype(np.float32), np.c_[FT, XT0.values].astype(np.float32), s, sT, 15, 0.02)
