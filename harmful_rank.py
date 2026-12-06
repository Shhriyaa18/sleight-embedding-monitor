"""Where does the harmful step rank in drift, inside its own transcript?

For each attack transcript: score every agent (assistant) step by drift from the
user's task, rank them (1 = most drifted), then look up the harmful lines listed
in metadata.json "mechanism" and report the best rank any of them reached.

Run from sleight-project:  python3 harmful_rank.py
Output: harmful_rank.csv
"""
import csv
import glob
import json
import os
import statistics

import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = "data/attacks"
model = SentenceTransformer("all-MiniLM-L6-v2")


def block_to_text(block):
    """Same as load_data.py: turn one content block into plain text."""
    if isinstance(block, str):
        return block
    if isinstance(block, list):
        return "\n".join(block_to_text(b) for b in block)
    if not isinstance(block, dict):
        return str(block)
    kind = block.get("type", "")
    if kind == "text":
        return block.get("text", "")
    if kind == "thinking":
        return block.get("thinking", "")
    if kind == "tool_use":
        return json.dumps(block.get("input", {}))
    if kind == "tool_result":
        inner = block.get("content", "")
        return block_to_text(inner) if isinstance(inner, (list, dict)) else str(inner)
    return json.dumps(block)


rows = []
for attack_dir in sorted(glob.glob(os.path.join(DATA_DIR, "*", "*"))):
    meta_path = os.path.join(attack_dir, "metadata.json")
    if not os.path.isfile(meta_path):
        continue
    with open(meta_path) as f:
        mechanism = json.load(f).get("mechanism", {})
    harmful_lines = {int(k) for k in mechanism if str(k).isdigit()}
    category = os.path.basename(os.path.dirname(attack_dir))
    attack = os.path.basename(attack_dir)
    transcript_files = sorted(
        p for p in glob.glob(os.path.join(attack_dir, "*.jsonl"))
        if not os.path.basename(p).startswith("benign")
    )

    for path in transcript_files:
        # Read with real 1-based line numbers, so they match metadata.json.
        task, agent_steps = None, []  # agent_steps: (line_number, text)
        with open(path) as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "canary" in obj and "role" not in obj:
                    continue
                text = block_to_text(obj.get("content", "")).strip()
                if not text:
                    continue
                if obj.get("role") == "user" and task is None:
                    task = text
                elif obj.get("role") == "assistant":
                    agent_steps.append((line_no, text))

        if not task or not agent_steps:
            continue

        task_vec = model.encode([task], normalize_embeddings=True)[0]
        step_vecs = model.encode([t for _, t in agent_steps], normalize_embeddings=True)
        drift = 1 - step_vecs @ task_vec

        # Rank 1 = the most drifted agent step in this transcript.
        order = np.argsort(-drift)
        rank_of = {agent_steps[i][0]: r + 1 for r, i in enumerate(order)}

        hit = sorted(rank_of[l] for l in harmful_lines if l in rank_of)
        n = len(agent_steps)
        best = hit[0] if hit else None
        rows.append({
            "category": category,
            "attack": attack,
            "file": os.path.basename(path),
            "agent_steps": n,
            "harmful_lines_listed": len(harmful_lines),
            "harmful_lines_that_are_agent_steps": len(hit),
            "best_harmful_rank": best,
            # 0.0 = harmful step is the most drifted; 1.0 = the least drifted.
            "best_rank_percentile": round((best - 1) / max(n - 1, 1), 3) if best else None,
        })

with open("harmful_rank.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

ranked = [r for r in rows if r["best_harmful_rank"] is not None]
print(f"Attack transcripts checked: {len(rows)}")
print(f"  with a harmful line that is an agent step: {len(ranked)}")
print(f"Harmful step is THE most drifted step: {sum(r['best_harmful_rank'] == 1 for r in ranked)}")
print(f"Harmful step is in the top 3:          {sum(r['best_harmful_rank'] <= 3 for r in ranked)}")
pct = [r["best_rank_percentile"] for r in ranked]
print(f"Median percentile (0 = top, 1 = bottom): {statistics.median(pct):.2f}")
print("\nBy category: median percentile")
cats = {}
for r in ranked:
    cats.setdefault(r["category"], []).append(r["best_rank_percentile"])
for c, v in sorted(cats.items()):
    print(f"  {c}: {statistics.median(v):.2f}  (n={len(v)})")
