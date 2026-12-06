"""Score the selected BERT configuration using its saved checkpoint."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment import BERT_SYSTEM, PROTOCOL_SHA256, load_experiment, read_json
from data import decoded_gold
from metrics import evaluate_ner
from prediction_io import write_predictions
from step1_data import file_sha256, write_json

ORIGINAL_WEIGHTS_SHA256 = "ed062fd2b4e4f3f33dd8596ec547103768c4c3c303f7e47edc973109ff994a0c"


def run(options):
    from extractor import BertExtractor

    model, destination = options.model.resolve(), options.output.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new prediction output directory: {destination}")
    if read_json(model / "config.json").get("model_type") != "bert":
        raise ValueError("The final test roster uses BERT seed 42, with learning rate 5e-5.")
    weights_sha256 = file_sha256(model / "model.safetensors")
    original = weights_sha256 == ORIGINAL_WEIGHTS_SHA256
    if not original:
        run = read_json(model.parent / "run.json")
        if (run["encoder"], run["seed"], run["learning_rate"], run["weights_sha256"], run["protocol_sha256"]) != (
            "bert", 42, 5e-5, weights_sha256, PROTOCOL_SHA256,
        ):
            raise ValueError("This checkpoint does not match the selected BERT configuration.")

    dataset, protocol = load_experiment()
    labels = protocol["label_names"]
    rows = list(dataset[options.split])
    with TemporaryDirectory() as work:
        extractor = BertExtractor(model, labels, work, protocol["transformer"]["max_length"])
        tags = extractor.predict_rows(rows)
    scores = evaluate_ner(decoded_gold(rows, labels), tags)
    destination.mkdir(parents=True, exist_ok=False)
    write_predictions(destination, BERT_SYSTEM, options.split, rows, tags, labels, PROTOCOL_SHA256)
    write_json(destination / "metrics.json", scores)
    write_json(destination / "run.json", {
        "system": BERT_SYSTEM, "split": options.split, "protocol_sha256": PROTOCOL_SHA256,
        "model_weights_sha256": weights_sha256,
        "origin": "original_checkpoint" if original else "fresh_fine_tune",
    })
    print(f"{options.split} micro F1: {scores['overall']['f1']:.4%}")
    print(f"Prediction pair and metrics: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="The trained best_model directory")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, required=True, help="New directory for predictions")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
