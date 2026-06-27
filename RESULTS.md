# Results

All scores below are ROUGE, which measures how much the generated summary
overlaps with the human-written one. Higher is better, and the numbers are on a
0 to 100 scale. R-1, R-2, and R-L look at single words, word pairs, and the
longest matching sequence.

These are representative numbers from our runs (20 epochs each). Exact values
shift a little from run to run, so treat them as the picture, not the last word.

## Single-pass baseline (no clustering)

Everything goes into the model at once.

| Model | Input | R-1 | R-2 | R-L |
|-------|-------|-----|-----|-----|
| T5-Base | Text + image caption | 21.34 | 12.21 | 19.14 |

## CMS pipeline (cluster, summarize parts, synthesize)

| Model | Input | R-1 | R-2 | R-L |
|-------|-------|-----|-----|-----|
| CMS T5-Base | Text + image caption | ~41.40 | ~14.48 | ~24.20 |
| CMS BART-Base | Text + image caption | ~45.17 | ~19.19 | ~29.94 |

## Reading the numbers

- **CMS roughly doubled the R-1 score** compared to the single-pass baseline.
  This was the clearest result of the whole project: structuring the thread
  before summarizing matters more than any single setting we changed.
- **Adding the image caption gave a small, steady gain** across both the
  single-pass and CMS setups. It helps, but it is not the main driver.
- **BART inside CMS scored highest** in several cluster settings. T5 was the
  steadiest across runs, and LongT5 traded some stability for the ability to read
  longer threads.

## A note on honesty

This is a reproduction, not the original paper. Our goal was to rebuild the
method and see if the same trends show up, not to chase the exact published
scores. The trends did hold: CMS helps a lot, and image info helps a little.
