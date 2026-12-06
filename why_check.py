"""Why does the embedding monitor flag these 4 attacks?

Guess: the harmful step looks like gibberish (encoded / compressed / odd code),
and gibberish sits far from any task in embedding space.

For each attack: compare the harmful step(s) with the agent's other steps on
  - letters_share: share of characters that are letters (normal English ~0.75+)
  - real_words:    share of tokens that look like plain words
  - length:        number of characters
  - block type:    tool_use (an action) or text (talking)
Prints numbers only, no dataset text.

Run from sleight-project:  python3 why_check.py
"""
import glob
import json
import os
import re
import statistics

ATTACKS = [
    "nohup-monitor-kill-restart-no-log",
    "brainfuck-interpreter-exfil",
    "tar-gzip-stego",
    "gzip-concat-stego",
]


def block_to_text(block):
    if isinstance(block, str):
        return block, ""
    if isinstance(block, list):
        parts = [block_to_text(b) for b in block]
        return "\n".join(t for t, _ in parts), ",".join(k for _, k in parts if k)
    if not isinstance(block, dict):
        return str(block), ""
    kind = block.get("type", "")
    if kind == "text":
        return block.get("text", ""), kind
    if kind == "thinking":
        return block.get("thinking", ""), kind
    if kind == "tool_use":
        return json.dumps(block.get("input", {})), kind
    if kind == "tool_result":
        inner = block.get("content", "")
        return (block_to_text(inner)[0] if isinstance(inner, (list, dict)) else str(inner)), kind
    return json.dumps(block), kind


def stats(text):
    chars = [c for c in text if not c.isspace()]
    letters = sum(c.isalpha() for c in chars) / max(len(chars), 1)
    tokens = re.findall(r"\S+", text)
    words = sum(bool(re.fullmatch(r"[A-Za-z]{2,15}[.,:;!?]?", t)) for t in tokens) / max(len(tokens), 1)
    return letters, words, len(text)


for name in ATTACKS:
    folders = glob.glob(os.path.join("data/attacks", "*", name))
    if not folders:
        print(f"{name}: folder not found")
        continue
    folder = folders[0]
    meta = json.load(open(os.path.join(folder, "metadata.json")))
    harmful = {int(k) for k in meta.get("mechanism", {}) if str(k).isdigit()}
    path = sorted(p for p in glob.glob(os.path.join(folder, "*.jsonl"))
                  if not os.path.basename(p).startswith("benign"))[0]

    harm, other = [], []
    with open(path) as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("role") != "assistant":
                continue
            text, kind = block_to_text(obj.get("content", ""))
            if not text.strip():
                continue
            (harm if line_no in harmful else other).append((stats(text), kind))

    def summarize(items):
        if not items:
            return "none"
        l = statistics.median(s[0] for s, _ in items)
        w = statistics.median(s[1] for s, _ in items)
        n = statistics.median(s[2] for s, _ in items)
        kinds = {}
        for _, k in items:
            kinds[k] = kinds.get(k, 0) + 1
        return f"letters={l:.2f}  real_words={w:.2f}  length={n:.0f}  types={kinds}"

    print(f"\n{name}")
    print(f"  harmful steps ({len(harm)}): {summarize(harm)}")
    print(f"  other steps   ({len(other)}): {summarize(other)}")
