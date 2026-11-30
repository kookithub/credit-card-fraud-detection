"""K02: honest stacking of the K01 member pool.
Every stacker is scored by outer 5-fold CV on the standard folds (fit on 4 folds of OOF, score the 5th).
Outputs: stack_scores.csv, oof_<name>.npy, test_<name>.npy, sub_<name>.csv."""
import glob, os, time
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

t0 = time.time()
def log(*a): print(f'[{(time.time()-t0)/60:5.1f}m]', *a, flush=True)
INV = os.path.dirname(glob.glob('/kaggle/input/**/members.csv', recursive=True)[0])
comp = os.path.dirname([p for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'playground-series-s6e11' in p][0])
M = pd.read_csv(f'{INV}/members.csv'); O = np.load(f'{INV}/pool_oof_raw.npy'); T = np.load(f'{INV}/pool_test_raw.npy')
y = np.load(f'{INV}/y.npy'); fold = np.load(f'{INV}/std_fold.npy')
log('pool', O.shape, T.shape)

# GPT-2 storyteller outputs are saved per fold (val_idx + (n, K, 2) log-likelihoods), so K01 can't pair them.
# They are assembled here.
def k9_members():
    """A folder with all 5 folds gives one member. My GPT-2-medium run was split over two kernels
    (s6e11-cf-lm-*), so its fold files are merged by tag across folders."""
    out, split = [], {}
    for p in glob.glob('/kaggle/input/**/*_f[0-4]_val_idx.npy', recursive=True):
        d, b = os.path.dirname(p), os.path.basename(p)[:-len('_val_idx.npy')]
        tag, f = b[:-3], int(b[-1])
        key = ('own', tag) if 's6e11-cf-lm-' in d else (d, tag)
        split.setdefault(key, {})[f] = d
    for (grp, tag), fd in split.items():
        if sorted(fd) != [0, 1, 2, 3, 4]:
            log('k9 incomplete', grp, tag, sorted(fd)); continue
        try:
            oof = np.full(len(y), np.nan); tst = 0
            for f, d in fd.items():
                vi = np.load(f'{d}/{tag}_f{f}_val_idx.npy'); so = np.load(f'{d}/{tag}_f{f}_oof_scores.npy')
                st = np.load(f'{d}/{tag}_f{f}_test_scores.npy')
                assert np.all(fold[vi] == f), 'fold mismatch'
                oof[vi] = (so[..., 1] - so[..., 0]).mean(1); tst = tst + (st[..., 1] - st[..., 0]).mean(1) / 5
            if np.isnan(oof).any(): continue
            name = ('own-lm' if grp == 'own' else fd[0].replace('/kaggle/input/', '')) + '/' + tag
            out.append((name, oof, tst))
        except Exception as e:
            log('k9 skip', grp, tag, e)
    return out
def own_members():  # my own member kernels (s6e11-cf-*): oof_<name>.npy + test_<name>.npy
    out = []
    for po in glob.glob('/kaggle/input/**/oof_*.npy', recursive=True):
        if 's6e11-cf-' not in po or 'inventory' in po or 'cf-stack' in po: continue
        pt = po.replace('/oof_', '/test_')
        if os.path.exists(pt):
            o, t = np.load(po).astype(np.float64), np.load(pt).astype(np.float64)
            if len(o) == len(y) and len(t) == T.shape[0]: out.append((po.replace('/kaggle/input/', ''), o, t))
    return out
ex = k9_members() + own_members()
if ex:
    rows = [dict(src=s, test_src=s, key='k9', auc=roc_auc_score(y, o), fold_sd=0, fold_min=0, h='') for s, o, t in ex]
    log('k9 members:\n', pd.DataFrame(rows)[['src', 'auc']].to_string())
    M = pd.concat([M, pd.DataFrame(rows)], ignore_index=True)
    O = np.c_[O, np.stack([o for _, o, _ in ex], 1).astype(np.float32)]; T = np.c_[T, np.stack([t for _, _, t in ex], 1).astype(np.float32)]

AUC_MIN, AUC_LEAK = float(os.environ.get('AUC_MIN', 0.945)), 0.9540
STACK_RE = r'sovereign|public-stack|strike|podium|meta-bundle|blend|stack_'   # other people's stack outputs
def rg(v):  # rank-gauss
    return norm.ppf((rankdata(v) - 0.5) / len(v)).astype(np.float32)
tr_df = pd.read_csv(f'{comp}/train.csv'); te_df = pd.read_csv(f'{comp}/test.csv')
ids = te_df.id.values
scores = []

def run(tag, excl):
    ok = (M.auc >= AUC_MIN) & (M.auc <= AUC_LEAK)
    if excl: ok &= ~(M.src.str.contains(excl, case=False, regex=True) | M.key.astype(str).str.contains(excl, case=False, regex=True))
    idx = np.where(ok)[0]; log(tag, 'after filters', len(idx))
    Z = np.stack([rg(O[:, j]) for j in idx], 1); ZT = np.stack([rg(T[:, j]) for j in idx], 1)
    Mi = M.iloc[idx].reset_index(drop=True)
    Cm = np.corrcoef(Z[::5].T); order = np.argsort(-Mi.auc.values); keep = []
    for j in order:
        if not keep or np.max(np.abs(Cm[j, keep])) < 0.9990: keep.append(j)
    keep = np.array(keep); Z, ZT, Mi = Z[:, keep], ZT[:, keep], Mi.iloc[keep].reset_index(drop=True)
    log(tag, 'after corr prune', Z.shape[1]); Mi.to_csv(f'members_used_{tag}.csv', index=False)

    def report(name, oof, test, extra=''):
        name = f'{tag}_{name}'
        fa = [roc_auc_score(y[fold == f], oof[fold == f]) for f in range(5)]
        a = roc_auc_score(y, oof)
        scores.append(dict(name=name, auc=a, fold_mean=np.mean(fa), fold_min=np.min(fa), extra=extra))
        np.save(f'oof_{name}.npy', oof.astype(np.float32)); np.save(f'test_{name}.npy', test.astype(np.float32))
        log(f'{name:34s} OOF {a:.6f}  folds {np.round(fa, 5)} {extra}')
        pd.DataFrame(scores).to_csv('stack_scores.csv', index=False)

    b1 = Mi.auc.idxmax(); report('best_single', Z[:, b1], ZT[:, b1], Mi.src[b1])
    top = np.argsort(-Mi.auc.values)[:20]; report('mean_top20', Z[:, top].mean(1), ZT[:, top].mean(1))

    def fitlr(A, yy, C):
        return LogisticRegression(C=C, max_iter=2000, tol=1e-6).fit(A, yy)
    def nested_topk(ks, C=1.0):
        """top-k by |coef| chosen INSIDE each outer fold's training rows, then refit; fully honest outer CV."""
        oofs = {k: np.zeros(len(y)) for k in ks}
        for f in range(5):
            tr = fold != f
            full = fitlr(Z[tr], y[tr], C); rk = np.argsort(-np.abs(full.coef_[0]))
            for k in ks:
                m = fitlr(Z[tr][:, rk[:k]], y[tr], C); oofs[k][~tr] = m.decision_function(Z[~tr][:, rk[:k]])
            log(tag, 'fold', f, 'done')
        full = fitlr(Z, y, C); rk = np.argsort(-np.abs(full.coef_[0]))
        pd.Series(full.coef_[0], index=Mi.src + '|' + Mi.key.astype(str)).sort_values().to_csv(f'lr_weights_{tag}.csv')
        for k in ks:
            m = fitlr(Z[:, rk[:k]], y, C)
            report(f'lr_nested_top{k}_C{C}', oofs[k], m.decision_function(ZT[:, rk[:k]]), f'C={C}')
        return oofs
    for C in (0.02, 0.1, 1.0):
        nested_topk((70, 85, 100), C)
    # average the 9 (C, k) fits in rank space: steadier than betting on one
    nm = [s['name'] for s in scores if s['name'].startswith(f'{tag}_lr_nested')]
    ao = np.mean([rankdata(np.load(f'oof_{n}.npy')) for n in nm], 0); at = np.mean([rankdata(np.load(f'test_{n}.npy')) for n in nm], 0)
    report('lr_grid_avg', ao, at, f'{len(nm)} fits')

    # residual boosting: shallow LGB on raw columns starting from the LR-stack logit (all inside outer folds)
    X0 = tr_df.drop(columns=['id', 'is_fraud']).copy(); XT0 = te_df.drop(columns=['id']).copy()
    for c in X0.columns:
        if X0[c].dtype == object or str(X0[c].dtype) == 'category' or X0[c].dtype == bool:
            cats = sorted(set(X0[c].astype(str)) | set(XT0[c].astype(str)))
            X0[c] = pd.Categorical(X0[c].astype(str), cats).codes; XT0[c] = pd.Categorical(XT0[c].astype(str), cats).codes
    X0, XT0 = X0.values.astype(np.float32), XT0.values.astype(np.float32)
    def stack_lr(A, yy, AT_list, k=100, C=0.1):
        rk = np.argsort(-np.abs(fitlr(A, yy, C).coef_[0]))[:k]; m = fitlr(A[:, rk], yy, C)
        return [m.decision_function(B[:, rk]) for B in AT_list]
    for leaves, lr_, mdl in [(7, 0.02, 1000), (15, 0.01, 2000)]:
        P = dict(objective='binary', learning_rate=lr_, num_leaves=leaves, min_data_in_leaf=mdl, feature_fraction=0.7,
                 bagging_fraction=0.7, bagging_freq=1, lambda_l2=20, verbose=-1, num_threads=os.cpu_count())
        oof = np.zeros(len(y)); base = np.zeros(len(y)); its = []
        for f in range(5):
            trm, va = fold != f, fold == f
            i_tr, i_va = stack_lr(Z[trm], y[trm], [Z[trm], Z[va]])
            rng = np.random.default_rng(f); ia = np.arange(trm.sum()); rng.shuffle(ia); es, fi = ia[:len(ia) // 10], ia[len(ia) // 10:]
            Xa, ya = X0[trm], y[trm]
            bst = lgb.train(P, lgb.Dataset(Xa[fi], ya[fi], init_score=i_tr[fi]), 4000,
                            valid_sets=[lgb.Dataset(Xa[es], ya[es], init_score=i_tr[es])], callbacks=[lgb.early_stopping(200, verbose=False)])
            oof[va] = i_va + bst.predict(X0[va], raw_score=True); base[va] = i_va; its.append(bst.best_iteration)
            log(tag, 'resid', leaves, 'fold', f, 'iters', bst.best_iteration)
        i_all, i_te = stack_lr(Z, y, [Z, ZT])
        bst = lgb.train(P, lgb.Dataset(X0, y, init_score=i_all), max(1, int(np.mean(its) * 1.1)))
        tst = i_te + bst.predict(XT0, raw_score=True)
        if leaves == 7: report('lr100_base', base, i_te, 'C=0.1 nested')
        report(f'resid_lgb{leaves}', oof, tst, f'iters {its}')
        report(f'resid_lgb{leaves}_x_grid', (rankdata(oof) + ao) / 2, (rankdata(tst) + at) / 2, 'rank avg with grid')

run('clean', STACK_RE)   # third-party stacks excluded: they leak (s03: CV 0.9528 but public 0.9521)
S = pd.DataFrame(scores).sort_values('auc', ascending=False); log('\n' + S.to_string())
for n in S.name[:4]:
    t = np.load(f'test_{n}.npy'); pd.DataFrame({'id': ids, 'is_fraud': rankdata(t) / len(t)}).to_csv(f'sub_{n}.csv', index=False)
