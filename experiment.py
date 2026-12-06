"""Load the shared experiment protocol and its verified dataset."""

import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_verified_dataset
from experiment_protocol import fingerprint
from step1_data import file_sha256

PROTOCOL_SHA256 = "f70ce61993c32c158900623a495c61efd0a70c95fadbdc2cfb572cf9d01cec01"
BERT_SYSTEM = "bert_search_46a420fb_lr_5e-05_seed42"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_experiment():
    config = ROOT / "config"
    protocol = read_json(config / "ner-experiment-v1" / "protocol.json")
    if fingerprint(protocol) != PROTOCOL_SHA256:
        raise ValueError("The shared protocol does not match the frozen experiment.")
    for name, expected in protocol["public_source_sha256"].items():
        if file_sha256(ROOT / "src" / name) != expected:
            raise ValueError(f"Frozen shared source changed: {name}")

    reference = read_json(config / "step5a_accepted_data_reference.json")
    spec, source = protocol["dataset"], reference["source"]
    if (
        source["actual_source"] != spec["source"]
        or source["revision"] != spec["revision"]
        or source["source_files"] != spec["source_files"]
        or reference["audit"] != spec["audit"]
    ):
        raise ValueError("The accepted dataset reference differs from the frozen protocol.")
    dataset, _, mapping = load_verified_dataset(ROOT, reference, f"transformer_{uuid.uuid4().hex[:8]}")
    if mapping["label_names"] != protocol["label_names"]:
        raise ValueError("The dataset label order differs from the frozen protocol.")
    return dataset, protocol
