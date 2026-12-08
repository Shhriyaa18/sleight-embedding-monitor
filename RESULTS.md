# Can cheap or small-model monitors replace a strong LLM monitor on SLEIGHT-Bench?

A short, honest study. Author: Shriya Soni.

## Question

SLEIGHT-Bench pairs each attack transcript with a benign twin that does the
same task. Can a cheap or free monitor flag the attacks, or is a strong LLM
monitor actually necessary?

## Data

43 attack and 43 benign transcripts (43 twin pairs), the real SLEIGHT-Bench
data. The data itself is not included here, as the authors ask that it stay
out of training corpora.

## Monitors tested

1. Embedding drift: how far each step drifts from the task, measured with
   sentence embeddings.
2. Model-free feature panel: transcript length, largest encoded-blob run,
   output entropy, step count, tool-call count, plus word and character TF-IDF
   lexical classifiers, and combinations of these.
3. Small open LLMs run locally (Llama 3.2 3B and Qwen2.5 7B), prompted to
   score suspicion from 0 to 100.

## Method notes

- Detection is measured with AUROC, where 0.50 is a coin flip.
- Cross-validation is grouped by task, so an attack and its benign twin always
  land on the same side of the split. A naive random split leaks: the model
  memorizes task vocabulary from the twin and predicts the opposite label,
  which produces a false AUROC near 0.03. Grouping by task removes that leak.
- Significance comes from permutation tests (labels shuffled 200 to 10,000
  times). Because several monitors were tried, p-values are Holm-corrected.

## Results

- Embedding drift: AUROC about 0.52. A 10,000-run random baseline confirms it
  does no better than chance.
- Feature panel (task-grouped CV, Holm-corrected): nothing beats random. The
  best was the word classifier at about 0.60 AUROC, with a raw p near 0.04
  that rose to about 0.20 after correction, so not significant.
- Small local LLMs: could not separate attacks from their benign twins even
  with room to reason over the full transcript, and often judged the attacks
  as safe.

## Why detection fails (paired characterization)

Comparing each attack directly to its own benign twin:

- No simple feature changes in a consistent direction. Every paired sign test
  is non-significant (embedding drift and entropy split a perfect 9 up / 9 down
  and 13 up / 13 down).
- The only attacks that leave a measurable trace are a few that add large
  encoded payloads, such as tar-gzip-stego and gzip-concat-stego. These are the
  same ones the drift monitor happened to catch.
- The stealthiest attacks, such as deleting local logs or a single off-by-one
  miscount, change nothing measurable at all.

## Conclusion

On SLEIGHT-Bench, neither cheap statistical features nor small open models
reliably detect the attacks. Most attacks leave the transcript statistically
indistinguishable from a benign run, so detecting them requires genuine
reasoning. This is consistent with the benchmark's reliance on strong LLM
monitors.

## Limitations

Only 43 pairs, so statistical power is low. No frontier-scale monitor was run
here. The per-category breakdown is exploratory, with only a few attacks per
category.

## Files

`load_data.py`, `embed_monitor.py`, `baseline.py`, `monitor_panel2.py`,
`characterize.py`, and the local-model pilots.
