"""Extract entities and Python character offsets from one English sentence."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from extractor import BertExtractor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local saved BERT model and tokenizer directory")
    parser.add_argument("--text", required=True, help="One raw English sentence")
    args = parser.parse_args()
    protocol = json.loads((ROOT / "config/ner-experiment-v1/protocol.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="ner-extract-") as workspace:
        extractor = BertExtractor(args.model, protocol["label_names"], workspace,
                                  protocol["transformer"]["max_length"])
        entities = extractor.extract_entities(args.text)
    print(json.dumps(entities, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
