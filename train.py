"""Fine-tune one of the registered Transformer candidates on CoNLL-2003."""

import argparse
import gc
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment import PROTOCOL_SHA256, ROOT, load_experiment
from data import decoded_gold
from metrics import evaluate_ner
from prediction_io import write_predictions
from step1_data import file_sha256, write_json
from step3_alignment import encode_sentence, load_tokenizer, model_features, reassemble_word_predictions, validate_chunks

TOKENIZER_KEYS = {"bert": "bert_base_cased", "roberta": "roberta_base"}
RUN_PREFIXES = {"bert": "bert_search_46a420fb", "roberta": "roberta_search_v1"}
BATCH_SIZE = 16
EPOCHS = 3
WARMUP_FRACTION = 0.1


def encode_split(rows, tokenizer, labels, max_length):
    from datasets import Dataset

    chunks = []
    for index, row in enumerate(rows):
        encoded, _ = encode_sentence(row, index, tokenizer, labels, max_length)
        chunks.extend(encoded)
    validate_chunks(chunks, rows, len(labels), max_length)
    return chunks, Dataset.from_list([model_features(chunk, tokenizer) for chunk in chunks])


def reduce_logits(logits, _labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def run(options):
    import torch
    from transformers import AutoModelForTokenClassification, DataCollatorForTokenClassification, Trainer, TrainingArguments, set_seed

    from extractor import BertExtractor

    destination = options.output.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new candidate output directory: {destination}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Use a Colab runtime with one NVIDIA GPU for the FP16 training recipe.")

    dataset, protocol = load_experiment()
    labels = protocol["label_names"]
    max_length = protocol["transformer"]["max_length"]
    tokenizer, record = load_tokenizer(TOKENIZER_KEYS[options.encoder], ROOT)
    train_rows = list(dataset["train"])
    validation_rows = list(dataset["validation"])
    _, train_data = encode_split(train_rows, tokenizer, labels, max_length)
    validation_chunks, validation_data = encode_split(validation_rows, tokenizer, labels, max_length)
    validation_gold = decoded_gold(validation_rows, labels)
    validation_counts = [len(row["tokens"]) for row in validation_rows]

    def validation_metrics(prediction):
        word_ids = reassemble_word_predictions(validation_chunks, prediction.predictions, validation_counts, len(labels))
        tags = [[labels[index] for index in sentence] for sentence in word_ids]
        overall = evaluate_ner(validation_gold, tags)["overall"]
        return {key: overall[key] for key in ("precision", "recall", "f1")}

    set_seed(options.seed)
    model = AutoModelForTokenClassification.from_pretrained(
        record["repo_id"], revision=record["revision"], token=False,
        num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={label: index for index, label in enumerate(labels)},
        use_safetensors=True, trust_remote_code=False,
    )
    steps_per_epoch = math.ceil(len(train_data) / BATCH_SIZE)
    warmup_steps = math.ceil(steps_per_epoch * EPOCHS * WARMUP_FRACTION)
    roberta = options.encoder == "roberta"
    args = TrainingArguments(
        output_dir=str(destination / "checkpoints"), num_train_epochs=EPOCHS,
        learning_rate=options.learning_rate, per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE, gradient_accumulation_steps=1,
        warmup_steps=warmup_steps, weight_decay=0.01, optim="adamw_torch",
        lr_scheduler_type="linear", fp16=True, bf16=False, eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=3, load_best_model_at_end=False,
        logging_strategy="epoch" if roberta else "steps", logging_steps=500 if roberta else 50,
        metric_for_best_model="f1", greater_is_better=True, report_to="none",
        eval_accumulation_steps=16 if roberta else None, seed=options.seed, data_seed=options.seed,
        dataloader_num_workers=0, dataloader_drop_last=False, push_to_hub=False,
    )
    destination.mkdir(parents=True, exist_ok=False)
    trainer = Trainer(
        model=model, args=args, train_dataset=train_data, eval_dataset=validation_data,
        processing_class=tokenizer, data_collator=DataCollatorForTokenClassification(tokenizer, label_pad_token_id=-100),
        compute_metrics=validation_metrics, preprocess_logits_for_metrics=reduce_logits,
    )
    trainer.train()
    best_path, best_f1 = trainer.state.best_model_checkpoint, trainer.state.best_metric
    history = trainer.state.log_history
    if trainer.state.epoch is None or trainer.state.epoch < EPOCHS - 1e-6 or best_path is None or best_f1 is None:
        raise RuntimeError("Training did not finish with a selected validation checkpoint.")
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    model = AutoModelForTokenClassification.from_pretrained(best_path, local_files_only=True, use_safetensors=True)
    best_dir = destination / "best_model"
    model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(best_dir)
    del model

    with TemporaryDirectory() as work:
        extractor = BertExtractor(best_dir, labels, work, max_length)
        validation_tags = extractor.predict_rows(validation_rows)
    metrics = evaluate_ner(validation_gold, validation_tags)
    if not math.isclose(metrics["overall"]["f1"], best_f1, rel_tol=0, abs_tol=1e-6):
        raise ValueError("The reloaded model did not reproduce the selected validation F1.")

    candidate = f"{RUN_PREFIXES[options.encoder]}_lr_{options.learning_rate:g}_seed{options.seed}"
    write_predictions(destination, candidate, "validation", validation_rows, validation_tags, labels, PROTOCOL_SHA256)
    write_json(destination / "validation_metrics.json", metrics)
    write_json(destination / "run.json", {
        "origin": "fresh_fine_tune_from_pinned_pretrained_model",
        "protocol_sha256": PROTOCOL_SHA256, "encoder": options.encoder,
        "public_model": record["repo_id"], "revision": record["revision"],
        "learning_rate": options.learning_rate, "seed": options.seed,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "warmup_steps": warmup_steps,
        "selected_checkpoint": Path(best_path).name, "selected_validation_f1": best_f1,
        "weights_sha256": file_sha256(best_dir / "model.safetensors"),
        "training_history": history,
    })
    print(f"Best validation micro F1: {best_f1:.4%}")
    print(f"Model and tokenizer: {best_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the candidate")
    parser.add_argument("--encoder", default="bert", choices=TOKENIZER_KEYS)
    parser.add_argument("--learning-rate", type=float, default=5e-5, choices=(2e-5, 5e-5))
    parser.add_argument("--seed", type=int, default=42, choices=(42, 52, 62))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
