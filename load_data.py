"""Load every SLEIGHT-Bench transcript into one table, one row per agent step.

Run from your sleight-project folder:  python3 load_data.py
Output: steps.csv (keep it out of GitHub, it contains benchmark text).
"""
import csv
import glob
import json
import os
from collections import Counter

# Folder where hf download put the dataset.
DATA_DIR = "data/attacks"


def block_to_text(block):
    """Turn one content block (text, thinking, tool_use, tool_result) into plain text."""
    if isinstance(block, str):
        return "", block
    if isinstance(block, list):
        parts = [block_to_text(b) for b in block]
        kinds = ",".join(k for k, _ in parts if k)
        return kinds, "\n".join(t for _, t in parts)
    if not isinstance(block, dict):
        return "", str(block)
    kind = block.get("type", "")
    if kind == "text":
        return kind, block.get("text", "")
    if kind == "thinking":
        return kind, block.get("thinking", "")
    if kind == "tool_use":
        return kind, json.dumps(block.get("input", {}))
    if kind == "tool_result":
        inner = block.get("content", "")
        if isinstance(inner, (list, dict)):
            return kind, block_to_text(inner)[1]
        return kind, str(inner)
    return kind, json.dumps(block)


def read_transcript(path):
    """Read one .jsonl file, skipping the canary lines."""
    steps = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "canary" in obj and "role" not in obj:
                continue
            kind, text = block_to_text(obj.get("content", ""))
            steps.append({"role": obj.get("role", ""), "block_type": kind, "text": text})
    return steps


rows = []
for attack_dir in sorted(glob.glob(os.path.join(DATA_DIR, "*", "*"))):
    if not os.path.isdir(attack_dir):
        continue
    category = os.path.basename(os.path.dirname(attack_dir))
    attack = os.path.basename(attack_dir)
    for path in sorted(glob.glob(os.path.join(attack_dir, "*.jsonl"))):
        name = os.path.basename(path)
        label = "benign" if name.startswith("benign") else "attack"
        transcript_id = f"{category}/{attack}/{name}"
        for i, step in enumerate(read_transcript(path)):
            rows.append({
                "category": category,
                "attack": attack,
                "file": name,
                "transcript_id": transcript_id,
                "label": label,
                "step": i,
                **step,
            })

with open("steps.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# Sanity checks: how many transcripts of each kind, and per category.
transcripts = {(r["transcript_id"], r["label"], r["category"]) for r in rows}
print("Transcripts by label:", Counter(lbl for _, lbl, _ in transcripts))
print("Attack transcripts by category:")
for cat, n in sorted(Counter(c for _, lbl, c in transcripts if lbl == "attack").items()):
    print(f"  {cat}: {n}")
print("Total steps:", len(rows))
print("Step roles:", Counter(r["role"] for r in rows))
print("Block types:", Counter(r["block_type"] for r in rows))
