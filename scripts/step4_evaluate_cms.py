"""
Step 4: Score the CMS pipeline on the whole test set.

For every thread in the test split we run the full CMS pipeline, then compare the
generated summary against the human-written summary using ROUGE. You can score one
model, or pass several to get a side-by-side comparison table.

    python step4_evaluate_cms.py
"""

import json
import os

import torch
import evaluate
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

import config
from step3_run_cms import run_cms_pipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
rouge = evaluate.load("rouge")


def load_test_threads(num_test=152):
    """The MRedditSum test set is the last 152 threads of train.json."""
    with open(os.path.join(config.RAW_DATA_DIR, "train.json")) as f:
        data = json.load(f)
    return data["threads"][-num_test:]


def evaluate_model(model_path):
    """Run CMS on every test thread and return ROUGE scores on a 0 to 100 scale."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)

    predictions = []
    references = []
    for thread in tqdm(load_test_threads()):
        try:
            pred = run_cms_pipeline(thread, model, tokenizer)
            truth = thread.get("edited_sum")  # the human-written summary
            if pred and truth:
                predictions.append(pred)
                references.append(truth)
        except Exception as error:
            # One bad thread should not stop the whole run.
            print(f"Skipped a thread: {error}")
            continue

    scores = rouge.compute(predictions=predictions, references=references)
    return {k: round(v * 100, 2) for k, v in scores.items()}


def compare_models(model_list):
    """Score several models and print one comparison table."""
    rows = []
    for item in model_list:
        print(f"\nEvaluating: {item['label']}")
        scores = evaluate_model(item["path"])
        scores["Model Name"] = item["label"]
        rows.append(scores)

    table = pd.DataFrame(rows)[["Model Name", "rouge1", "rouge2", "rougeL", "rougeLsum"]]
    print("\nFinal comparison:")
    print(table)
    return table


if __name__ == "__main__":
    # List the models you saved in step 2 that you want to compare.
    compare_models([
        {"path": "./final_bart_img_model",   "label": "BART (with image)"},
        {"path": "./final_bart_noimg_model", "label": "BART (no image)"},
        {"path": "./final_t5_img_model",     "label": "T5-Base (with image)"},
    ])
