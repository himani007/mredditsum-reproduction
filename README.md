# MRedditSum: Does Adding Image Info Help Summarize Reddit Threads?

This is a reproduction study from my NLP class. Working in a group of two, we
rebuilt the **Cluster-based Multi-Stage (CMS)** summarization pipeline from the
*MRedditSum* paper and used it to ask one simple question:

> When we summarize a Reddit thread, does telling the model what is in the
> attached image actually make the summary better?

The short answer we found: yes, but only a little. The bigger win came from how
we structured the thread before summarizing it, not from the image.

---

## The problem in plain words

Reddit threads are messy. One person asks a question, attaches a photo, and then
dozens of people reply. A lot of those replies repeat each other, some argue, and
some go off topic. If you hand all of that to a summarization model at once, it
gets overwhelmed and the summary turns repetitive.

[MRedditSum](https://github.com/Koverbay/mredditsum) is a dataset built exactly
for this. Each example has:

- an original post (the question)
- an image, described by a caption
- a pile of community comments
- a human-written summary we can compare against

Our job was to generate that summary automatically, and to check whether the
image caption helps.

---

## The idea we reproduced: CMS

Instead of summarizing everything in one go, the CMS pipeline breaks the work
into three stages. Think of it as tidying the room before describing it.

1. **Cluster the comments.** Group comments that mean the same thing, so each
   group is one topic. We turn each comment into a vector with a sentence model,
   then use agglomerative clustering (cosine distance, average linkage).
2. **Summarize each part on its own.** Summarize the original post, and summarize
   each comment cluster separately. Now we have a few short, focused summaries.
3. **Synthesize.** Join those small summaries and run the model one last time to
   produce a single final summary.

We compared this against a **single-pass baseline**, which just dumps the whole
thread into the model at once.

---

## What we tried

Three summarization models, each run two ways (with the image caption added to
the input, and without it):

| Model | Why we picked it |
|-------|------------------|
| **T5-Base** | A solid, well-known starting point |
| **BART-Base** | Strong on summarization tasks |
| **LongT5** | Handles much longer inputs, useful for big threads |

That is 3 models x 2 image settings = the six notebooks in this repo.

---

## What is in this repo

```
mredditsum-reproduction/
├── README.md            you are here
├── RESULTS.md           the numbers and what they mean
├── requirements.txt     packages to install
├── notebooks/           the 6 original Colab notebooks, kept exactly as we ran them
├── scripts/             a cleaner, commented version of the same pipeline
└── paper/               the original MRedditSum paper (PDF)
```

The **notebooks** are the real runs, with their outputs saved inside. The
**scripts** are a tidied-up rewrite of the same logic, split into four readable
steps so the pipeline is easy to follow later.

### How the scripts map to the four stages

| File | What it does |
|------|--------------|
| [scripts/config.py](scripts/config.py) | All the settings in one place. Edit this to switch models or turn image captions on and off. |
| [scripts/step1_cluster_comments.py](scripts/step1_cluster_comments.py) | Stage 1: group similar comments into clusters. |
| [scripts/step2_finetune.py](scripts/step2_finetune.py) | Fine-tune T5, BART, or LongT5 on MRedditSum. |
| [scripts/step3_run_cms.py](scripts/step3_run_cms.py) | Stages 2 and 3: summarize each part, then synthesize the final summary. Also has the single-pass baseline. |
| [scripts/step4_evaluate_cms.py](scripts/step4_evaluate_cms.py) | Score the full pipeline on the test set with ROUGE and build a comparison table. |

The six notebooks all share these same four stages. They differ only in two
things: which model they load, and whether they read the image-caption data
files or the plain text ones. That is exactly what `config.py` controls.

---

## How to run it

You need a GPU (we used Google Colab with an A100) and the MRedditSum dataset.

1. **Get the data.** The dataset is not included here because it is large and
   belongs to the original authors. Grab `train.json` and the preprocessed
   `.txt` files from the [MRedditSum repo](https://github.com/Koverbay/mredditsum),
   then point `RAW_DATA_DIR` and `PREPROCESSED_DIR` in `config.py` at them.

2. **Install the packages.**
   ```bash
   pip install -r requirements.txt
   ```

3. **Pick an experiment** by editing the top of `config.py`:
   ```python
   MODEL_KEY = "t5"     # or "bart" or "longt5"
   USE_IMAGE = True     # True to add the image caption, False for text only
   ```

4. **Run the steps in order** (from inside the `scripts/` folder):
   ```bash
   python step1_cluster_comments.py   # see the clustering on one thread
   python step2_finetune.py           # fine-tune and save the model
   python step3_run_cms.py            # run the CMS summary on one thread
   python step4_evaluate_cms.py       # score on the full test set
   ```

---

## What we found

The full table is in [RESULTS.md](RESULTS.md), but here are the takeaways:

- **CMS beats the single-pass baseline by a wide margin.** Tidying the thread
  into clusters before summarizing helped a lot more than anything else we tried.
- **Image captions help, but only a little.** Adding the caption gave a small,
  steady bump. It adds useful detail, but it does not replace the value of
  structuring the thread well.
- **The model matters.** BART inside CMS scored highest in several settings,
  while T5 was the most stable across runs. LongT5 let us feed in longer threads
  but needed careful training (bf16 instead of fp16) to stay stable.
- **Cluster size is a balance.** Too few clusters mix topics together, too many
  break the summary into fragments. A middle ground worked best.

---

## Credits

- This was a two-person final project for an NLP course. My teammate's original
  repo is [here](https://github.com/dgb28/nlp-projects/tree/main/mredditsum-cms-reproduction-final-project).
- The dataset and the CMS pipeline come from the original **MRedditSum** paper,
  included in [paper/](paper/) for reference. The dataset itself lives at
  [github.com/Koverbay/mredditsum](https://github.com/Koverbay/mredditsum).
- This repo is my own cleaner write-up of the same project, meant to be easy to
  read and easy to come back to later.
