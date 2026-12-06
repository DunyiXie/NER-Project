"""Prepare CoNLL-2003, run EDA and reproduce the frozen memory baseline."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'config'
FROZEN_PROTOCOL = CONFIG / 'ner-experiment-v1'
sys.path.insert(0, str(ROOT / 'src'))

import experiment_protocol
import metrics
import step2_eda
import step5a_memory
from data import load_verified_dataset
from step1_data import file_sha256

PROTOCOL_SHA256 = 'f70ce61993c32c158900623a495c61efd0a70c95fadbdc2cfb572cf9d01cec01'
MEMORY_CODE_SHA256 = 'e315878f9737f4305ce4c16091ba88ab73a1cf677cf722f30392dc8cca34520d'
MEMORY_CONTRACT_SHA256 = '8bcaedf7c4f6ada7d1b3250e2e145ca823e2290be22504027eb5c3de7db79acb'
MEMORY_PREDICTIONS_SHA256 = {
    'validation': 'e8fa2615acd81c1ad402c34754ede6040ca11a4cc45252ac76dc01cdbe9c3830',
    'test': '0ea9a19adee61782ad80645a35da91f6cee076aa129aec23d68950b5158a4abe',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_inputs(run_id):
    protocol_file = FROZEN_PROTOCOL / 'protocol.json'
    if file_sha256(protocol_file) != PROTOCOL_SHA256:
        raise ValueError('The locked experiment protocol has changed.')
    protocol = read_json(protocol_file)
    source_hashes = {**protocol['public_source_sha256'], 'step5a_memory.py': MEMORY_CODE_SHA256}
    for name, digest in source_hashes.items():
        if file_sha256(ROOT / 'src' / name) != digest:
            raise ValueError(f'The locked source has changed: src/{name}')

    accepted = read_json(CONFIG / 'step5a_accepted_data_reference.json')
    dataset_contract = protocol['dataset']
    pinned_source = {key: value for key, value in accepted['source'].items() if key != 'recorded_at_utc'}
    if (pinned_source['actual_source'], pinned_source['revision'], pinned_source['source_files'], accepted['audit']) != (
        dataset_contract['source'], dataset_contract['revision'], dataset_contract['source_files'], dataset_contract['audit']
    ):
        raise ValueError('The accepted dataset differs from the frozen protocol.')

    latest = CONFIG / 'dataset_latest.json'
    if latest.is_file():
        cache = read_json(latest)
        cached_source = {key: value for key, value in cache['source'].items() if key != 'recorded_at_utc'}
        cached_name = Path(cache['saved_data']['path']).name
        if cached_source == pinned_source and cache['audit'] == accepted['audit'] and cached_name.startswith('conll2003_'):
            accepted = {**accepted, 'saved_data': cache['saved_data']}

    dataset, record, mapping = load_verified_dataset(ROOT, accepted, run_id)
    labels = mapping['label_names']
    if labels != protocol['label_names'] or metrics.METRIC_CONTRACT != protocol['metric_contract']:
        raise ValueError('Label order or evaluation policy differs from the protocol.')
    train = list(dataset['train'])
    for name, digest in protocol['fold_plan_sha256'].items():
        fold_file = FROZEN_PROTOCOL / f'{name}.json'
        if file_sha256(fold_file) != digest:
            raise ValueError(f'The locked cross-validation plan has changed: {name}')
        experiment_protocol.verify_fold_plan(read_json(fold_file), train)
    print('Verified row counts:', {split: len(dataset[split]) for split in dataset}, flush=True)
    print('Verified Arrow data:', Path(record['saved_data']['path']).relative_to(ROOT), flush=True)
    return dataset, record, labels, source_hashes


def run_memory(dataset, record, labels, source_hashes):
    model = step5a_memory.MemoryBaseline.fit(dataset['train'], labels)
    receipt = step5a_memory.freeze_model(ROOT, model, PROTOCOL_SHA256, source_hashes, record['source'])
    if receipt['contract_sha256'] != MEMORY_CONTRACT_SHA256:
        raise ValueError('The regenerated memory dictionary/dataset contract differs from the accepted run.')
    for split, digest in MEMORY_PREDICTIONS_SHA256.items():
        result, evaluation = step5a_memory.evaluate_cached(ROOT, receipt, split, list(dataset[split]), labels)
        if evaluation['prediction_sha256'] != digest:
            raise ValueError(f'The regenerated memory predictions differ on {split}.')
        print(f"{split}: micro entity F1 {result['metrics']['overall']['f1']:.4%}", flush=True)
        print(f"{split} predictions: {Path(evaluation['prediction_path']).relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'eda', 'memory', 'all'), help=(
        'Each stage verifies the dataset first. all produces EDA and the memory baseline.'))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.exit(2, 'The core requirements use Python 3.12.\n')

    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8]
    dataset, record, labels, source_hashes = load_inputs(run_id)
    if args.stage in ('eda', 'all'):
        os.environ.setdefault('MPLBACKEND', 'Agg')
        report = step2_eda.analyze(dataset, labels)
        step2_eda.write_tables(report, ROOT / 'results' / f'step2_{run_id}')
        step2_eda.plot_report(report, ROOT / 'figures' / f'step2_{run_id}')
        print(f'EDA tables and plots saved under results/step2_{run_id} and figures/step2_{run_id}.', flush=True)
    if args.stage in ('memory', 'all'):
        run_memory(dataset, record, labels, source_hashes)


if __name__ == '__main__':
    main()
