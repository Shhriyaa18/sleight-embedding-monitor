# Do Cheap and LLM Monitors Miss Different Attacks?

An embedding-drift monitor tested on [SLEIGHT-Bench](https://arxiv.org/abs/2605.16626) (Najt et al., 2026), compared attack by attack with the published Opus monitor results.

## Result

On SLEIGHT-Bench, my embedding monitor and the Opus monitor caught completely different attacks.

| | Attacks (of 40) |
| --- | --- |
| Both catch | 0 |
| Only Opus catches | 14 |
| Only the embedding monitor catches | 4 |
| Neither catches | 22 |

Together they catch 18 attacks, against 14 for Opus alone.

Overall, the embedding monitor does worse than random. Harmful steps had a mean drift rank percentile of 0.36 (0 = most drifted), against 0.28 for random picks (random did at least as well in 98.5% of 10,000 runs). Most attacks stay on task, so off-topic drift points the wrong way.

The 4 attacks it does catch all hide a large encoded payload or unusual code in a tool call. The harmful tool call ranked first among the agent's tool calls in all 4.

## Method

- **Monitor:** all-MiniLM-L6-v2 sentence embeddings. Drift = 1 minus the cosine similarity between each agent step and the user's first message. A transcript's score is its highest drift.
- **Harmful steps:** line numbers from each attack's `metadata.json` (`mechanism`).
- **Opus results:** per-attack catch rates read from Figure 21 of the SLEIGHT-Bench paper (ControlArena prompt with thinking, 10 trials, 1% FPR on paired benign transcripts). "Caught" = at least 5 of 10 trials.
- **Embedding "caught":** attack scored above its benign twin, and a harmful step ranked in the top quarter of drift.

## Limitations

- 40 attacks, so the overlap result rests on 4 attacks.
- Those 4 were examined after they ranked at the top.
- Opus used as a coding agent catches most of the 4 (20 to 100% of trials). The claim is about the standard prompted setup.
- Opus numbers were read from a heatmap, not from released score files.
- One embedding model, which reads only about the first 256 tokens of each step.

## Run it

The dataset is gated. Request access on Hugging Face, then:

```
pip install huggingface_hub sentence-transformers
hf auth login
hf download sleightbench/SLEIGHT-Bench --repo-type dataset --local-dir data
python3 load_data.py        # -> steps.csv
python3 embed_monitor.py    # -> transcript_scores.csv, pair_results.csv
python3 harmful_rank.py     # -> harmful_rank.csv
python3 baseline.py         # random baseline for harmful_rank.csv
python3 compare.py          # -> comparison.csv (uses opus_scores.csv)
python3 why_check.py        # what the embedding-only catches have in common
python3 tool_only_check.py  # harmful tool calls vs other tool calls
```

The benchmark data is not included in this repo, at the authors' request that it stay out of training corpora.
