"""
Step 3: Run the cluster-based multi-stage (CMS) summary on one thread.

The CMS idea has three stages:
  Stage 1: cluster the comments (see step1_cluster_comments.py).
  Stage 2: summarize the original post and each cluster on its own.
  Stage 3: join those small summaries and summarize them into one final summary.

This file holds the Stage 2 and Stage 3 helpers, plus a single-pass baseline so
you can compare "summarize everything at once" against the CMS approach.

Point the demo at a model you saved in step 2, then run:
    python step3_run_cms.py
"""

import json
import os

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

import config
from step1_cluster_comments import cluster_comments, load_clean_comments

device = "cuda" if torch.cuda.is_available() else "cpu"


def summarize_text(text, model, tokenizer, max_length=128):
    """Summarize a single chunk of text with beam search."""
    inputs = tokenizer("summarize: " + text, return_tensors="pt",
                       max_length=config.MAX_INPUT_LENGTH, truncation=True).to(model.device)
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=max_length,
        min_length=10,
        length_penalty=2.0,
        num_beams=5,            # beam search of 5, as in the paper
        early_stopping=True,
        no_repeat_ngram_size=3,
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def single_pass_summary(thread_text, model, tokenizer):
    """Baseline: summarize the whole thread in one go, with no clustering."""
    return summarize_text(thread_text, model, tokenizer)


def stage_2_summarize_clusters(clusters, op_caption, op_text, model, tokenizer):
    """Summarize the original post and each comment cluster separately."""
    # Give the model the user's question plus what the image shows.
    op_input = f"Original Post: {op_text} Image: {op_caption}"
    op_summary = summarize_text(op_input, model, tokenizer, max_length=150)

    cluster_summaries = []
    for comments in clusters.values():
        cluster_text = " ".join(f"Commenter: {c}" for c in comments)
        cluster_summaries.append(summarize_text(cluster_text, model, tokenizer))
    return op_summary, cluster_summaries


def stage_3_synthesis(op_summary, cluster_summaries, model, tokenizer):
    """Join the small summaries and summarize them into one final summary."""
    combined = (f"Post Summary: {op_summary} Comment Summaries: "
                + " ".join(cluster_summaries))
    return summarize_text(combined, model, tokenizer, max_length=256)


def run_cms_pipeline(thread, model, tokenizer):
    """Full CMS run for one thread: cluster, summarize the parts, then synthesize."""
    comments = load_clean_comments(thread)
    if len(comments) < 2:
        return "Not enough comments to summarize."

    # The first comment is usually the poster clarifying their own question.
    op_clarification = comments[0]
    community_comments = comments[1:]
    op_caption = thread.get("caption", "No image available")

    clusters = cluster_comments(community_comments)
    op_summary, cluster_summaries = stage_2_summarize_clusters(
        clusters, op_caption, op_clarification, model, tokenizer)
    return stage_3_synthesis(op_summary, cluster_summaries, model, tokenizer)


def demo(model_path, thread_index=9):
    """Load a fine-tuned model and run the full CMS pipeline on one thread."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)

    with open(os.path.join(config.RAW_DATA_DIR, "train.json")) as f:
        data = json.load(f)
    thread = data["threads"][thread_index]

    print("Final CMS summary:\n")
    print(run_cms_pipeline(thread, model, tokenizer))


if __name__ == "__main__":
    # Change this to whichever model folder you saved in step 2.
    demo(model_path="./final_t5_img_model")
