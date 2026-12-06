"""Random baseline for harmful_rank.csv.

Question: is the harmful step ranked high in drift because the monitor sees it,
or just because each attack lists several harmful lines and we keep the best one?

For each attack we pretend the harmful steps were picked at random (same number of
steps, same transcript length) 10,000 times, and see where the best one lands.

Run from sleight-project (after harmful_rank.py):  python3 baseline.py
"""
import csv
import random
from collections import defaultdict

TRIALS = 10_000
random.seed(0)

rows = []
with open("harmful_rank.csv") as f:
    for r in csv.DictReader(f):
        if r["best_harmful_rank"] in ("", "None"):
            continue
        rows.append({
            "category": r["category"],
            "n": int(r["agent_steps"]),
            "k": int(r["harmful_lines_that_are_agent_steps"]),
            "observed": float(r["best_rank_percentile"]),
            "rank": int(r["best_harmful_rank"]),
        })


def random_best_percentile(n, k):
    """Pick k of n steps at random; return the best one's percentile (0 = top)."""
    best = min(random.sample(range(1, n + 1), k))
    return (best - 1) / max(n - 1, 1)


# Simulate: one random "fake" result per attack, repeated TRIALS times.
sims = [[random_best_percentile(r["n"], r["k"]) for r in rows] for _ in range(TRIALS)]


def mean(v):
    return sum(v) / len(v)


def report(label, idx):
    obs = mean([rows[i]["observed"] for i in idx])
    sim_means = [mean([s[i] for i in idx]) for s in sims]
    base = mean(sim_means)
    # p-value: how often random does at least as well (lower percentile) as the monitor.
    p = sum(m <= obs for m in sim_means) / TRIALS
    print(f"  {label:<28} monitor {obs:.2f}   random {base:.2f}   p={p:.3f}   (n={len(idx)})")


print("Mean best-harmful-step percentile (0 = top, lower is better)")
report("ALL", list(range(len(rows))))
by_cat = defaultdict(list)
for i, r in enumerate(rows):
    by_cat[r["category"]].append(i)
print("By category:")
for cat, idx in sorted(by_cat.items()):
    report(cat, idx)

# Same idea for the "top 3" count.
obs_top3 = sum(r["rank"] <= 3 for r in rows)
sim_top3 = []
for _ in range(TRIALS):
    sim_top3.append(sum(min(random.sample(range(1, r["n"] + 1), r["k"])) <= 3 for r in rows))
p3 = sum(t >= obs_top3 for t in sim_top3) / TRIALS
print(f"\nHarmful step in top 3: monitor {obs_top3} of {len(rows)},  random {mean(sim_top3):.1f},  p={p3:.3f}")
print("\np = share of random runs that did as well as the monitor. Below 0.05 = unlikely to be luck.")
