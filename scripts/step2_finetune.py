"""
Step 2: Fine-tune a summarization model on MRedditSum.

We start from a pretrained model (T5, BART, or LongT5) and train it to turn a
Reddit thread into a short summary. To choose which of the six experiments you
want, edit MODEL_KEY and USE_IMAGE in config.py, then run:
    python step2_finetune.py

This step needs a GPU. The model and ROUGE scores are saved at the end.
"""

import os

import numpy as np
import evaluate
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)

import config


def load_split(src_file, tgt_file):
    """Read one source file and one target file into a dataset."""
    with open(src_file, "r", encoding="utf-8") as f:
        sources = [line.strip() for line in f]
    with open(tgt_file, "r", encoding="utf-8") as f:
        targets = [line.strip() for line in f]
    return Dataset.from_dict({"text": sources, "summary": targets})


def build_dataset():
    """Load the train, validation, and test splits based on the config choices."""
    files = config.data_files()
    folder = config.PREPROCESSED_DIR

    def paths(split):
        return (os.path.join(folder, files[split][0]),
                os.path.join(folder, files[split][1]))

    return DatasetDict({
        "train":      load_split(*paths("train")),
        "validation": load_split(*paths("val")),
        "test":       load_split(*paths("test")),
    })


def main():
    model_info = config.MODELS[config.MODEL_KEY]
    checkpoint = model_info["checkpoint"]
    tag = "img" if config.USE_IMAGE else "noimg"
    print(f"Fine-tuning {checkpoint}  |  image captions: {config.USE_IMAGE}")

    dataset = build_dataset()

    # AutoTokenizer and AutoModel pick the right T5, BART, or LongT5 class for us,
    # so we do not need a separate import per model.
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)

    def preprocess(examples):
        # All three models here respond to the "summarize: " instruction.
        inputs = ["summarize: " + doc for doc in examples["text"]]
        model_inputs = tokenizer(inputs, max_length=config.MAX_INPUT_LENGTH, truncation=True)
        labels = tokenizer(text_target=examples["summary"],
                           max_length=config.MAX_TARGET_LENGTH, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(preprocess, batched=True)

    # ROUGE measures how much the generated summary overlaps with the human one.
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        # -100 marks padding in the labels, swap it back to a real pad token before decoding.
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
        return {k: round(v * 100, 4) for k, v in result.items()}

    use_bf16 = model_info["precision"] == "bf16"

    args = Seq2SeqTrainingArguments(
        output_dir=f"./checkpoints/{config.MODEL_KEY}_{tag}",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        weight_decay=config.WEIGHT_DECAY,
        save_total_limit=3,
        num_train_epochs=config.NUM_EPOCHS,
        predict_with_generate=True,
        fp16=not use_bf16,
        bf16=use_bf16,
        load_best_model_at_end=True,   # keep the epoch that scored best on validation
        metric_for_best_model="rouge1",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],  # we watch validation during training
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    print("\nFinal scores on the unseen test set:")
    print(trainer.evaluate(eval_dataset=tokenized["test"]))

    save_path = f"./final_{config.MODEL_KEY}_{tag}_model"
    trainer.save_model(save_path)
    print(f"Saved the fine-tuned model to {save_path}")


if __name__ == "__main__":
    main()
