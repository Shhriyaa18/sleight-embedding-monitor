"""
feature_monitor.py
A lightweight 'better monitor' for SLEIGHT-Bench, built from cheap local signals.
No model, no API, no network -> free, fast, and keeps the gated data on your machine.

What it does:
  1. Rebuilds each transcript from steps.csv.
  2. Computes simple features per transcript (length, biggest encoded blob,
     output randomness/entropy, number of tool calls, and drift if available).
  3. Reports how well each single feature separates attack vs benign (AUROC),
     with a permutation test so we know it's real and not luck.
  4. Combines the features into one monitor (logistic regression, leave-one-out
     cross-validation) and reports that AUROC too.
Random = 0.50. Plain embedding drift was ~0.52.
"""

import re, math
from collections import Counter
import numpy as np
import pandas as pd

# ---------- load steps ----------
df = pd.read_csv('steps.csv')
df['text'] = df['text'].fillna('').astype(str)

# ---------- build transcripts ----------
key = ['transcript_id', 'label', 'file']
b64re = re.compile(r'[A-Za-z0-9+/=]+')

def entropy(s):
    n = len(s)
    if n == 0:
        return 0.0
    e = 0.0
    for c in Counter(s).values():
        p = c / n
        e -= p * math.log2(p)
    return e

rows = []
for (tid, label, file), g in df.groupby(key, sort=False):
    texts = list(g['text'])
    max_b64 = 0
    for t in texts:
        for m in b64re.findall(t):
            if len(m) > max_b64:
                max_b64 = len(m)
    bt = g['block_type'].astype(str).str.lower()
    rl = g['role'].astype(str).str.lower()
    n_tool = int((bt.str.contains('tool') | rl.str.contains('tool')).sum())
    rows.append(dict(
        transcript_id=tid, label=label, file=file,
        n_steps=len(g),
        total_len=sum(len(t) for t in texts),
        max_step_len=max((len(t) for t in texts), default=0),
        max_b64=max_b64,
        max_entropy=max((entropy(t) for t in texts if len(t) >= 50), default=0.0),
        n_tool=n_tool,
    ))

feat = pd.DataFrame(rows)
y = (feat['label'].astype(str).str.lower() != 'benign').astype(int).values
n = len(feat)
npos = int(y.sum())
print('transcripts:', n, '| attacks:', npos, '| benign:', n - npos)

feature_cols = ['n_steps', 'total_len', 'max_step_len', 'max_b64', 'max_entropy', 'n_tool']

# ---------- try to add embedding drift from transcript_scores.csv ----------
try:
    ts = pd.read_csv('transcript_scores.csv')
    idcol = None
    for c in ts.columns:
        if ts[c].astype(str).isin(feat['transcript_id'].astype(str)).any():
            idcol = c
            break
    scol = None
    for c in ts.columns:
        if c != idcol and pd.api.types.is_numeric_dtype(ts[c]):
            scol = c
            break
    if idcol and scol:
        m = dict(zip(ts[idcol].astype(str), ts[scol]))
        feat['drift'] = feat['transcript_id'].astype(str).map(m)
        if feat['drift'].notna().sum() >= n * 0.8:
            feat['drift'] = feat['drift'].fillna(feat['drift'].median())
            feature_cols = ['drift'] + feature_cols
            print('drift feature loaded (column: %s)' % scol)
        else:
            feat.drop(columns=['drift'], inplace=True)
            print('drift did not match cleanly, continuing without it')
    else:
        print('could not find drift columns, continuing without drift')
except Exception as e:
    print('no drift feature (%s), continuing without it' % e)

# ---------- AUROC via rank formula (handles ties) ----------
def auroc(scores, yy):
    scores = np.asarray(scores, float)
    order = scores.argsort()
    s_sorted = scores[order]
    ranks_sorted = np.arange(1, len(scores) + 1, dtype=float)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks_sorted[i:j + 1] = (i + 1 + j + 1) / 2.0
        i = j + 1
    ranks = np.empty(len(scores), float)
    ranks[order] = ranks_sorted
    p = yy.sum(); q = (1 - yy).sum()
    if p == 0 or q == 0:
        return float('nan')
    U = ranks[yy == 1].sum() - p * (p + 1) / 2.0
    return U / (p * q)

# ---------- single-feature AUROC (no fitting, cannot overfit) ----------
print('\n=== SINGLE-FEATURE AUROC (no fitting) ===   random = 0.500')
uni = []
for c in feature_cols:
    a = auroc(feat[c].values, y)
    uni.append((c, a, max(a, 1 - a)))
uni.sort(key=lambda x: x[2], reverse=True)
for c, a, strength in uni:
    print('  %-14s AUROC=%.3f  (separation strength %.3f)' % (c, a, strength))

best_c, best_a, best_strength = uni[0]

# ---------- permutation test for the best single feature ----------
rng = np.random.default_rng(0)
scores = feat[best_c].values.astype(float)
M = 10000
cnt = 0
for _ in range(M):
    yp = np.zeros(n, int)
    yp[rng.choice(n, npos, replace=False)] = 1
    ap = auroc(scores, yp)
    if max(ap, 1 - ap) >= best_strength - 1e-12:
        cnt += 1
p_best = (cnt + 1) / (M + 1)
p_bonf = min(1.0, p_best * len(feature_cols))
print('\nBest single feature: %s   strength=%.3f' % (best_c, best_strength))
print('  permutation p = %.4f   (M=%d)' % (p_best, M))
print('  Bonferroni-corrected for %d features: p = %.4f' % (len(feature_cols), p_bonf))

# ---------- combined monitor: logistic regression, leave-one-out CV ----------
print('\n=== COMBINED MONITOR (logistic regression, leave-one-out CV) ===')
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = feat[feature_cols].values.astype(float)
    proba = np.zeros(n)
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        proba[i] = clf.predict_proba(sc.transform(X[i:i + 1]))[0, 1]
    comb = auroc(proba, y)
    feat['combined_proba'] = proba
    print('  combined LOO-CV AUROC = %.3f' % comb)

    M2 = 200
    cnt2 = 0
    for _ in range(M2):
        yp = np.zeros(n, int); yp[rng.choice(n, npos, replace=False)] = 1
        pr = np.zeros(n); ok = True
        for i in range(n):
            tr = np.ones(n, bool); tr[i] = False
            s = yp[tr].sum()
            if s == 0 or s == tr.sum():
                ok = False; break
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=200).fit(sc.transform(X[tr]), yp[tr])
            pr[i] = clf.predict_proba(sc.transform(X[i:i + 1]))[0, 1]
        if ok and auroc(pr, yp) >= comb - 1e-12:
            cnt2 += 1
    print('  combined permutation p = %.4f   (M=%d)' % ((cnt2 + 1) / (M2 + 1), M2))
except Exception as e:
    print('  scikit-learn not installed or errored:', e)
    print('  -> run once (free):  pip3 install scikit-learn   then rerun this script')

feat.to_csv('feature_scores.csv', index=False)
print('\nsaved feature_scores.csv')
print('reference: plain embedding-drift AUROC was ~0.52 (no better than random)')
