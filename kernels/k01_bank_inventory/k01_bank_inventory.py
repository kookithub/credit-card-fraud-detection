"""K01: inventory every public OOF/test prediction under /kaggle/input.
Writes pool_oof_raw.npy / pool_test_raw.npy (float32, one column per paired member, oriented so higher = fraud),
members.csv (src, key, OOF AUC, per-fold sd), files.csv (every file seen), cands.csv (every 1-D candidate)."""
import os, re, glob, hashlib
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

NTR, NTE = 699960, 299984
comp = [p for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'playground-series-s6e11' in p][0]
tr = pd.read_csv(comp); y = tr.is_fraud.values.astype(int)
te_ids = pd.read_csv(comp.replace('train.csv', 'sample_submission.csv')).id.values
std_fold = np.zeros(NTR, int)
for f, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y)):
    std_fold[v] = f

files, cand = [], []  # cand: (dir, key, kind, vec, path)


def add(path, key, arr, kind):
    arr = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(arr).all() or np.std(arr) == 0:
        return
    cand.append((os.path.dirname(path), key, kind, arr.astype(np.float32), path))


def norm(name):
    n = os.path.splitext(os.path.basename(name))[0].lower()
    n = re.sub(r'(^|_)(oof|test|refit|pred|preds|predictions|sub|submission|valid|val|tst|te|train)(?=_|$)', '_', n)
    return re.sub(r'_+', '_', n).strip('_') or 'x'


def kind_of(n):
    return 'oof' if n == NTR else 'test' if n == NTE else None


for path in glob.glob('/kaggle/input/**/*', recursive=True):
    if os.path.isdir(path) or 'playground-series-s6e11' in path:
        continue
    ext = os.path.splitext(path)[1].lower(); sz = os.path.getsize(path)
    try:
        if ext == '.npy':
            a = np.load(path, mmap_mode='r', allow_pickle=False)
            files.append((path, sz, str(a.shape), str(a.dtype)))
            if a.ndim == 0 or a.ndim > 2 or a.dtype.kind not in 'fiub':
                continue
            k = kind_of(a.shape[0])
            if k is None and a.ndim == 2 and a.shape[0] <= 400 and a.shape[1] in (NTR, NTE):
                a = np.asarray(a).T; k = kind_of(a.shape[0])
            if k is None:
                continue
            if a.ndim == 1:
                add(path, norm(path), a, k)
            elif a.shape[1] <= 400:
                for j in range(a.shape[1]):
                    add(path, f'{norm(path)}#{j}', a[:, j], k)
        elif ext in ('.csv', '.parquet') and sz < 600e6:
            d = pd.read_parquet(path) if ext == '.parquet' else pd.read_csv(path)
            files.append((path, sz, str(d.shape), ','.join(map(str, d.columns[:8]))))
            k = kind_of(len(d))
            if k is None:
                continue
            if 'id' in d.columns:
                ref = tr.id.values if k == 'oof' else te_ids
                if not np.array_equal(d['id'].values, ref):
                    if set(d['id'].values) != set(ref):
                        continue
                    d = d.set_index('id').loc[ref].reset_index()
            for c in d.columns:
                if str(c).lower() in ('id', 'fold', 'folds', 'target', 'y', 'label') or d[c].dtype.kind not in 'fiub':
                    continue
                if d[c].nunique() < 50:
                    continue
                add(path, f'{norm(path)}@{c}', d[c].values, k)
    except Exception as e:
        files.append((path, sz, 'ERR', str(e)[:80]))

pd.DataFrame(files, columns=['path', 'size', 'shape', 'info']).to_csv('files.csv', index=False)
pd.DataFrame([(c[4], c[1], c[2]) for c in cand], columns=['path', 'key', 'kind']).to_csv('cands.csv', index=False)
print('files', len(files), 'cands', len(cand), flush=True)

# pair oof with test inside the same directory by normalised key
tidx = {}
for c in cand:
    if c[2] == 'test':
        tidx.setdefault((c[0], c[1]), []).append(c)
members = []
for d, key, kind, v, path in cand:
    if kind != 'oof':
        continue
    m = tidx.get((d, key))
    if not m:
        continue
    t = m[0][3]
    auc = roc_auc_score(y, v)
    if auc < 0.5:
        v, t, auc = -v, -t, 1 - auc
    if auc < 0.90:
        continue
    fa = [roc_auc_score(y[std_fold == f], v[std_fold == f]) for f in range(5)]
    members.append(dict(src=path.replace('/kaggle/input/', ''), test_src=m[0][4].replace('/kaggle/input/', ''), key=key,
                        auc=auc, fold_sd=float(np.std(fa)), fold_min=float(np.min(fa)),
                        h=hashlib.md5(np.round(v.astype(np.float64), 5).tobytes()).hexdigest()[:10], oof=v, test=t))
print('paired members', len(members), flush=True)
df = pd.DataFrame([{k: v for k, v in m.items() if k not in ('oof', 'test')} for m in members])
keep = (~df.duplicated('h')).values
df = df[keep].reset_index(drop=True); members = [m for m, k in zip(members, keep) if k]
np.save('pool_oof_raw.npy', np.stack([m['oof'] for m in members], 1).astype(np.float32))
np.save('pool_test_raw.npy', np.stack([m['test'] for m in members], 1).astype(np.float32))
np.save('y.npy', y); np.save('std_fold.npy', std_fold)
df.to_csv('members.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
print(df.sort_values('auc', ascending=False).head(80).to_string())
