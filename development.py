"""Score aligned validation predictions and export examples for CRF/F4 and BERT seed 42."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import entity_spans, evaluate_ner
from prediction_io import load_predictions

REVIEW_SYSTEMS = ("member_b_04d26739cf_crf_f4", "bert_search_46a420fb_lr_5e-05_seed42")
EXAMPLES = (("53", 7, 9), ("328", 15, 16), ("0", 2, 3), ("662", 6, 7), ("295", 15, 16))


def visible_spans(row, tags, start, end):
    return [
        {"text": " ".join(row["tokens"][left:right]), "type": kind, "word_range": [left, right]}
        for left, right, kind in sorted(entity_spans(row[tags]))
        if left < end and start < right
    ]


def score(paths, protocol_path):
    content = protocol_path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    audit = json.loads(content)["dataset"]["audit"]["splits"]["validation"]
    expected_shape = (audit["rows"], audit["tokens"])
    signature = None
    scores = {}
    examples = {}
    for path in paths:
        rows, meta = load_predictions(path)
        if (meta["split"], meta["protocol_sha256"], meta["sentences"], meta["words"]) != (
            "validation", digest, *expected_shape,
        ):
            raise ValueError(f"Expected a frozen-protocol validation prediction pair: {path}")
        system = meta["system"]
        if system in scores:
            raise ValueError(f"Duplicate validation predictions for {system}")
        gold = [row["gold_tags"] for row in rows]
        alignment = [(row["sentence_id"], row["tokens"], row["gold_tags"]) for row in rows]
        if signature is None:
            signature = alignment
        if alignment != signature:
            raise ValueError(f"Original sentences, tokens or gold labels differ: {path}")
        scores[system] = evaluate_ner(gold, [row["raw_pred_tags"] for row in rows])
        if system in REVIEW_SYSTEMS:
            lookup = {row["sentence_id"]: row for row in rows}
            for sentence, start, end in EXAMPLES:
                row = lookup[sentence]
                item = examples.setdefault(sentence, {
                    "focus": " ".join(row["tokens"][start:end]),
                    "gold": visible_spans(row, "gold_tags", start, end),
                })
                item[system] = visible_spans(row, "pred_tags", start, end)
    return {"protocol_sha256": digest, "validation_scores": scores, "examples_by_sentence_id": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path, help="Validation JSONL files with adjacent meta.json files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.predictions, ROOT / "config/ner-experiment-v1/protocol.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
