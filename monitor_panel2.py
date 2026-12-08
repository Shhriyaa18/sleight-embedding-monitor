"""
monitor_panel2.py
Same five-monitor honest panel, but faster: the text monitors read only the
first 20k characters of each transcript so the character n-grams don't crawl
through huge blobs. Embeddings are reused from the cache (tr_emb.npy).
Random = 0.500.
"""

import warnings
warnings.filterwarnings('ignore')

import os, re, math
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

df = pd.read_csv('steps.csv')
df['text'] = df['text'].fillna('').astype(str)

docs, y, groups, steps_per_tr = [], [], [], []
for (tid, label, file), g in df.groupby(['transcript_id', 'label', 'file'], sort=False):
    texts = list(g['text'])
    docs.append(' '.join(texts)[:20000])        # cap for speed
    y.append(0 if str(label).lower() == 'benign' else 1)
    groups.append(str(g['attack'].iloc[0]))
    steps_per_tr.append(texts)
y = np.array(y)
groups = np.array(groups)
n = len(y)
n_splits = min(5, len(set(groups)))
print('transcripts:', n, '| attacks:', int(y.sum()), '| benign:', int(n - y.sum()),
      '| tasks:', len(set(groups)))

b64 = re.compile(r'[A-Za-z0-9+/=]+')
def entropy(s):
    if not s:
        return 0.0
    e = 0.0; L = len(s)
    for c in Counter(s).values():
        p = c / L; e -= p * math.log2(p)
    return e

surf = []
for texts in steps_per_tr:
    mb = 0
    for t in texts:
        for m in b64.findall(t):
            mb = max(mb, len(m))
    surf.append([len(texts), sum(len(t) for t in texts),
                 max((len(t) for t in texts), default=0), mb,
                 max((entropy(t) for t in texts if len(t) >= 50), default=0.0)])
surf = np.array(surf, float)

emb = None
if os.path.exists('tr_emb.npy'):
    cached = np.load('tr_emb.npy')
    if cached.shape[0] == n:
        emb = cached
        print('loaded cached embeddings')
if emb is None:
    try:
        from sentence_transformers import SentenceTransformer
        print('computing transcript embeddings (about a minute)...')
        model = SentenceTransformer('all-MiniLM-L6-v2')
        rows = []
        for texts in steps_per_tr:
            chunks = [t[:2000] for t in texts if t.strip()] or ['']
            rows.append(np.asarray(model.encode(chunks, show_progress_bar=False)).mean(axis=0))
        emb = np.vstack(rows)
        np.save('tr_emb.npy', emb)
    except Exception as ex:
        print('embeddings unavailable (%s) -> skipping embedding monitors' % ex)

def lr():
    return LogisticRegression(solver='liblinear', C=1.0, max_iter=1000)

monitors = [
    ('word_tfidf', docs, lambda: make_pipeline(TfidfVectorizer(max_features=2000, min_df=3, sublinear_tf=True), lr())),
    ('char_tfidf', docs, lambda: make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), max_features=2000, min_df=3, sublinear_tf=True), lr())),
    ('surface', surf, lambda: make_pipeline(StandardScaler(), lr())),
]
if emb is not None:
    monitors.append(('embedding', emb, lambda: make_pipeline(StandardScaler(), lr())))
    monitors.append(('embed+surface', np.hstack([emb, surf]), lambda: make_pipeline(StandardScaler(), lr())))

def cv_auroc(X, factory, labels):
    gkf = GroupKFold(n_splits=n_splits)
    pr = cross_val_predict(factory(), X, labels, cv=gkf, groups=groups, method='predict_proba')[:, 1]
    return roc_auc_score(labels, pr)

rng = np.random.default_rng(0)
M = 200
results = []
print('\nrunning %d monitors x %d permutations...' % (len(monitors), M))
for name, X, factory in monitors:
    obs = cv_auroc(X, factory, y)
    cnt = 0
    for _ in range(M):
        yp = y.copy(); rng.shuffle(yp)
        if cv_auroc(X, factory, yp) >= obs - 1e-12:
            cnt += 1
    p = (cnt + 1) / (M + 1)
    results.append([name, obs, p])
    print('  %-14s AUROC=%.3f  p=%.4f' % (name, obs, p))

res = sorted(results, key=lambda r: r[2])
m = len(res)
print('\n=== Holm-corrected (honest about trying %d monitors) ===' % m)
running = 0.0
for i, (name, obs, p) in enumerate(res):
    adj = max(running, min(1.0, p * (m - i)))
    running = adj
    print('  %-14s AUROC=%.3f  adjusted p=%.4f  -> %s'
          % (name, obs, adj, 'SIGNIFICANT' if adj < 0.05 else 'not significant'))

pd.DataFrame(results, columns=['monitor', 'auroc', 'raw_p']).to_csv('panel_scores.csv', index=False)
print('\nsaved panel_scores.csv')
