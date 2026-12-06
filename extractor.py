"""Run the saved BERT model and map its word-level tags to original text."""

from pathlib import Path

from metrics import canonicalize_predictions, entity_spans
from step3_alignment import MAX_LENGTH, encode_sentence, model_features, reassemble_word_predictions


class BertExtractor:
    def __init__(self, model_dir, label_names, work_dir, max_length=MAX_LENGTH):
        import torch
        from transformers import (
            AutoModelForTokenClassification,
            AutoTokenizer,
            DataCollatorForTokenClassification,
            Trainer,
            TrainingArguments,
        )

        model_dir = Path(model_dir)
        if not torch.cuda.is_available():
            raise RuntimeError("Select a CUDA GPU runtime for the recorded BERT FP16 inference path.")
        self.labels = label_names
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, local_files_only=True, use_fast=True, trust_remote_code=False,
        )
        if not self.tokenizer.is_fast or self.tokenizer.padding_side != "right":
            raise ValueError("Expected the fast BERT tokenizer with right padding.")
        model, loading_info = AutoModelForTokenClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, output_loading_info=True,
        )
        if model.config.id2label != dict(enumerate(label_names)):
            raise ValueError("BERT label order differs from the frozen label mapping.")
        if any(loading_info.get(key) for key in (
            "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs",
        )):
            raise ValueError(f"Incomplete BERT checkpoint load: {loading_info}")
        args = TrainingArguments(
            output_dir=str(work_dir), per_device_eval_batch_size=16,
            fp16=True, bf16=False, fp16_full_eval=False, bf16_full_eval=False,
            torch_compile=False, dataloader_num_workers=0, dataloader_drop_last=False,
            eval_strategy="no", save_strategy="no", report_to="none", seed=42,
        )

        def reduce_logits(logits, _labels):
            if isinstance(logits, tuple):
                logits = logits[0]
            return logits.argmax(dim=-1)

        self.trainer = Trainer(
            model=model, args=args, processing_class=self.tokenizer,
            data_collator=DataCollatorForTokenClassification(self.tokenizer, label_pad_token_id=-100),
            preprocess_logits_for_metrics=reduce_logits,
        )
        if self.trainer.model.device.type != "cuda":
            raise RuntimeError("Trainer did not place BERT on a CUDA GPU.")

    def predict_rows(self, rows):
        """Return one raw tag per original word, in the same order as the input rows."""
        from datasets import Dataset

        chunks = []
        for index, row in enumerate(rows):
            encoded, _ = encode_sentence(row, index, self.tokenizer, self.labels, self.max_length)
            chunks.extend(encoded)
        features = Dataset.from_list([model_features(chunk, self.tokenizer) for chunk in chunks])
        prediction = self.trainer.predict(features).predictions
        word_ids = reassemble_word_predictions(
            chunks, prediction, [len(row["tokens"]) for row in rows], len(self.labels),
        )
        return [[self.labels[tag] for tag in sentence] for sentence in word_ids]

    def extract_entities(self, text):
        """Extract entities from one raw sentence. Offsets are Python character indices [start, end)."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        pretokenizer = self.tokenizer.backend_tokenizer.pre_tokenizer
        # Pretokenize the original string so spacing and punctuation offsets stay intact.
        pieces = pretokenizer.pre_tokenize_str(text)
        normalizer = self.tokenizer.backend_tokenizer.normalizer
        offsets = [(start, end) for _, (start, end) in pieces
                   if normalizer.normalize_str(text[start:end]).strip()]
        if not offsets:
            return []
        words = [text[start:end] for start, end in offsets]
        # Placeholder O labels satisfy the shared alignment and collator contract.
        row = {"id": "raw-text", "tokens": words, "ner_tags": [self.labels.index("O")] * len(words)}
        tags, _ = canonicalize_predictions(self.predict_rows([row]))
        entities = []
        for first, last, label in sorted(entity_spans(tags[0])):
            start, end = offsets[first][0], offsets[last - 1][1]
            entities.append({"text": text[start:end], "type": label, "start": start, "end": end})
        return entities
