"""
Transformer fine-tuning using Hugging Face Trainer.
Saves the resulting model/tokenizer to output_dir.
"""
import os
import numpy as np
import torch
from datasets import Dataset, DatasetDict, Features, Value, ClassLabel
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.preprocessing import LabelEncoder
from src.data_utils import load_csv_text_label
from src.preprocess import batch_light_clean
import evaluate
import json

def compute_metrics(eval_pred):
    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = metric_acc.compute(predictions=preds, references=labels)["accuracy"]
    f1m = metric_f1.compute(predictions=preds, references=labels, average="macro")["f1"]
    return {"accuracy": acc, "f1_macro": f1m}

def fine_tune_transformer(
    data_path: str,
    output_dir: str,
    model_name: str = "distilbert-base-uncased",
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 2,  # Reduced from 8 to 2
    per_device_eval_batch_size: int = 4,   # Reduced from 16 to 4
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_steps: int = 500,
    max_length: int = 64,                 # Reduced from 128 to 64
    eval_strategy: str = "epoch",
    save_steps: int = 500,
    logging_steps: int = 100,
    verbose: bool = False,
    push_to_hub: bool = False,
    hub_model_id: str = None,
    random_seed: int = 42,
):
    os.makedirs(output_dir, exist_ok=True)
    df = load_csv_text_label(data_path)
    df["text"] = batch_light_clean(df["text"].tolist())

    le = LabelEncoder()
    df["label_id"] = le.fit_transform(df["label"].tolist())
    label_list = list(le.classes_)
    
    # Define features with ClassLabel for proper stratification
    features = Features({
        'text': Value('string'),
        'label': ClassLabel(names=label_list)
    })
    
    # Create dataset with explicit features
    ds = Dataset.from_pandas(df[["text", "label_id"]].rename(columns={"label_id": "label"}), features=features)
    
    # Split dataset
    ds = ds.train_test_split(test_size=0.1, stratify_by_column="label", seed=random_seed)
    train_val = ds["train"].train_test_split(test_size=0.1, seed=random_seed)
    dataset = DatasetDict({
        "train": train_val["train"], 
        "validation": train_val["test"], 
        "test": ds["test"]
    })

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(label_list))

    # Fixed tokenization step with proper padding and truncation
    def tokenize_function(examples):
        return tokenizer(
            examples["text"], 
            padding="max_length", 
            truncation=True, 
            max_length=max_length,
            return_tensors="pt"
        )
    
    dataset = dataset.map(tokenize_function, batched=True)
    
    # Remove the data collator since we're already padding in tokenization
    # data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Check if CUDA is available and set fp16 accordingly
    fp16_enabled = torch.cuda.is_available()
    
    if verbose:
        if fp16_enabled:
            print("CUDA is available. Using mixed precision training (fp16).")
        else:
            print("CUDA not available. Using CPU training without mixed precision.")
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy=eval_strategy,
        save_strategy=eval_strategy,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        save_steps=save_steps,
        logging_steps=logging_steps,
        save_total_limit=2,
        seed=random_seed,
        remove_unused_columns=False,
        push_to_hub=push_to_hub,
        hub_model_id=hub_model_id,
        gradient_accumulation_steps=4,
        fp16=fp16_enabled,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=tokenizer,
        # data_collator=data_collator,  # Removed since we're padding in tokenization
        compute_metrics=compute_metrics,
    )

    if verbose:
        print("Starting fine-tuning transformer...")
    
    trainer.train()
    
    if verbose:
        print("Evaluating on test set...")
    
    preds_output = trainer.predict(dataset["test"])
    metrics = compute_metrics((preds_output.predictions, preds_output.label_ids))
    
    if verbose:
        print("Test metrics:", metrics)

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    with open(os.path.join(output_dir, "label_map.json"), "w", encoding="utf8") as f:
        json.dump({"labels": label_list}, f, ensure_ascii=False)
    
    if verbose:
        print(f"Transformer saved to {output_dir}")
    
    return output_dir