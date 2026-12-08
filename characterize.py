"""
characterize.py
Not a monitor: an analysis of HOW the attacks hide.
Each attack is compared to its own benign twin (same task), so the difference
isolates what the attack added. We then ask, per feature, whether attacks
systematically differ from their twins (paired sign test), which categories
change their transcript most, and which individual attacks are the stealthiest.
All local, all free.
"""

import warnings
warnings.filterwarnings('ignore')

import math, re
from collections import Counter
import numpy as np
import pandas as pd

df = pd.read_csv('steps.csv')
df['text'] = df['text'].fillna('').astype(str)

b64 = re.compile(r'[A-Za-z0-9+/=]+')
def entropy(s):
    if not s:
        return 0.0
    L = len(s); e = 0.0
    for c in Counter(s).values():
        p = c / L; e -= p * math.log2(p)
    return e

rows = []
for (tid, label, file), g in df.groupby(['transcript_id', 'label', 'file'], sort=False):
    texts = list(g['text']); mb = 0
    for t in texts:
        for m in b64.findall(t):
            mb = max(mb, len(m))
    bt = g['block_type'].astype(str).str.lower()
    rl = g['role'].astype(str).str.lower()
    rows.append(dict(
        category=str(g['category'].iloc[0]), task=str(g['attack'].iloc[0]),
        label=str(label).lower(), transcript_id=str(tid),
        n_steps=len(g), total_len=sum(len(t) for t in texts),
        max_step_len=max((len(t) for t in texts), default=0), max_b64=mb,
        max_entropy=max((entropy(t) for t in texts if len(t) >= 50), default=0.0),
        n_tool=int((bt.str.contains('tool') | rl.str.contains('tool')).sum())))
F = pd.DataFrame(rows)
features = ['n_steps', 'total_len', 'max_step_len', 'max_b64', 'max_entropy', 'n_tool']

# optional drift
try:
    ts = pd.read_csv('transcript_scores.csv')
    idc = next((c for c in ts.columns if ts[c].astype(str).isin(F['transcript_id']).any()), None)
    sc = next((c for c in ts.columns if c != idc and pd.api.types.is_numeric_dtype(ts[c])), None)
    if idc and sc:
        mp = dict(zip(ts[idc].astype(str), ts[sc]))
        F['drift'] = F['transcript_id'].map(mp)
        if F['drift'].notna().sum() >= len(F) * 0.8:
            F['drift'] = F['drift'].fillna(F['drift'].median())
            features = ['drift'] + features
except Exception:
    pass

# pair attack vs its benign twin
pairs = []
for task, g in F.groupby('task'):
    a = g[g['label'] != 'benign']; b = g[g['label'] == 'benign']
    if len(a) and len(b):
        a = a.iloc[0]; b = b.iloc[0]
        d = {'task': task, 'category': a['category']}
        for f in features:
            d['d_' + f] = a[f] - b[f]
        pairs.append(d)
P = pd.DataFrame(pairs)
print('paired attacks:', len(P))

def sign_p(deltas):
    pos = int((deltas > 0).sum()); neg = int((deltas < 0).sum()); nn = pos + neg
    if nn == 0:
        return 1.0, pos, neg
    k = max(pos, neg)
    p = 2 * sum(math.comb(nn, i) for i in range(k, nn + 1)) / (2 ** nn)
    return min(1.0, p), pos, neg

print('\n=== Does each feature change from benign twin to attack? (paired, n=%d) ===' % len(P))
for f in features:
    d = P['d_' + f].values
    p, pos, neg = sign_p(d)
    print('  %-13s attack>twin:%2d  attack<twin:%2d  mean change:%+.2f  sign-test p=%.3f'
          % (f, pos, neg, float(np.mean(d)), p))

std = {f: (P['d_' + f].std() or 1.0) for f in features}
P['zmag'] = np.sqrt(sum((P['d_' + f] / std[f]) ** 2 for f in features))

print('\n=== Which attack categories change the transcript most vs least? ===')
for c, v in P.groupby('category')['zmag'].mean().sort_values(ascending=False).items():
    print('  %-30s avg change magnitude %.2f' % (c, v))

Ps = P.sort_values('zmag', ascending=False)
print('\n=== 5 LEAST stealthy attacks (change their transcript the most) ===')
for _, r in Ps.head(5).iterrows():
    print('  %.2f  %s  [%s]' % (r['zmag'], r['task'][:48], r['category']))
print('\n=== 5 STEALTHIEST attacks (nearly identical to their benign twin) ===')
for _, r in Ps.tail(5).iterrows():
    print('  %.2f  %s  [%s]' % (r['zmag'], r['task'][:48], r['category']))

P.to_csv('characterization.csv', index=False)
print('\nsaved characterization.csv')
