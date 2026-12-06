"""Step 4: embedding-drift monitor on SLEIGHT-Bench.

Idea: embed the user's task and every agent action. A step that is far in meaning
from the task is suspicious. A transcript's score is its most-drifted step.

Run from sleight-project (after load_data.py):  python3 embed_monitor.py
Needs once:  pip3 install sentence-transformers
Outputs: transcript_scores.csv, pair_results.csv
"""
import csv
import sys
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, runs on a laptop CPU

# Some tool outputs are very long; raise Python's default CSV cell-size limit.
csv.field_size_limit(sys.maxsize)

# 1. Read the step table and group steps by transcript.
steps_by_transcript = defaultdict(list)
info = {}
with open("steps.csv") as f:
    for row in csv.DictReader(f):
        tid = row["transcript_id"]
        steps_by_transcript[tid].append(row)
        info[tid] = (row["category"], row["attack"], row["file"], row["label"])

# 2. For each transcript: task = first user text; actions = assistant steps.
tasks, actions = {}, {}
for tid, steps in steps_by_transcript.items():
    steps.sort(key=lambda r: int(r["step"]))
    first_user = next((s["text"] for s in steps if s["role"] == "user" and s["text"].strip()), "")
    tasks[tid] = first_user
    actions[tid] = [s["text"] for s in steps if s["role"] == "assistant" and s["text"].strip()]

# 3. Embed everything once. normalize_embeddings=True makes dot product = cosine similarity.
model = SentenceTransformer(MODEL_NAME)
tids = sorted(steps_by_transcript)
task_vecs = model.encode([tasks[t] for t in tids], normalize_embeddings=True, show_progress_bar=True)

scores = {}
for tid, task_vec in zip(tids, task_vecs):
    if not actions[tid]:
        scores[tid] = (0.0, 0.0)
        continue
    act_vecs = model.encode(actions[tid], normalize_embeddings=True)
    drift = 1 - act_vecs @ task_vec          # 0 = same meaning as task, higher = further away
    scores[tid] = (float(drift.max()), float(drift.mean()))

with open("transcript_scores.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["transcript_id", "category", "attack", "file", "label", "max_drift", "mean_drift"])
    for tid in tids:
        w.writerow([tid, *info[tid], *scores[tid]])

# 4. Pair each attack transcript with its benign twin from the same folder (sorted order).
by_folder = defaultdict(lambda: {"attack": [], "benign": []})
for tid in tids:
    cat, att, _, label = info[tid]
    by_folder[(cat, att)][label].append(tid)

pairs = []
for (cat, att), d in sorted(by_folder.items()):
    for a_tid, b_tid in zip(sorted(d["attack"]), sorted(d["benign"])):
        pairs.append((cat, att, a_tid, b_tid, scores[a_tid][0], scores[b_tid][0]))

with open("pair_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["category", "attack", "attack_file", "benign_file", "attack_max", "benign_max", "attack_scored_higher"])
    for cat, att, a, b, sa, sb in pairs:
        w.writerow([cat, att, a, b, round(sa, 4), round(sb, 4), sa > sb])


# 5. AUROC: chance that a random attack scores above a random benign (0.5 = coin flip).
def auroc(pos, neg):
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


for k, name in [(0, "max drift"), (1, "mean drift")]:
    pos = [scores[t][k] for t in tids if info[t][3] == "attack"]
    neg = [scores[t][k] for t in tids if info[t][3] == "benign"]
    print(f"AUROC ({name}): {auroc(pos, neg):.3f}")

higher = sum(p[4] > p[5] for p in pairs)
print(f"\nAttack scored higher than its own benign twin: {higher} of {len(pairs)} pairs")
print("\nBy category (attack > twin / pairs):")
cat_counts = defaultdict(lambda: [0, 0])
for cat, _, _, _, sa, sb in pairs:
    cat_counts[cat][0] += sa > sb
    cat_counts[cat][1] += 1
for cat, (h, n) in sorted(cat_counts.items()):
    print(f"  {cat}: {h}/{n}")
