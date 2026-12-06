"""Reproduce CRF/F4 from the public inputs and the frozen development setting."""

import argparse
import gzip
import importlib.metadata
import json
import platform
import shutil
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from member_b import ROOT, fit_pipeline, predict_pipeline
from data import decoded_gold, load_verified_dataset
from experiment_protocol import fingerprint
from metrics import evaluate_ner
from prediction_io import write_predictions
from step1_data import file_sha256, write_json

GLOVE_URL = (
    'https://github.com/RaRe-Technologies/gensim-data/releases/download/'
    'glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz'
)
GLOVE_SHA256 = '5c55f98957aa9fed8d2ac5fb1dcff57af3b23c5a3ee7af3f7945f8d49198eb24'
SYSTEM = 'member_b_04d26739cf_crf_f4'
PROTOCOL_SHA256 = 'f70ce61993c32c158900623a495c61efd0a70c95fadbdc2cfb572cf9d01cec01'
PARAMS = {'c1': 0.01, 'c2': 0.1}
MODEL_NAME = 'crf_f4.joblib'
REFIT_RECORD = 'crf_f4_refit.json'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare_glove(path):
    if path.is_file():
        if file_sha256(path) != GLOVE_SHA256:
            raise ValueError(f'Existing GloVe SHA-256 differs from the recorded release: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix='.glove-') as work:
        staged = Path(work) / path.name
        with urlopen(GLOVE_URL, timeout=120) as response, staged.open('wb') as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        if file_sha256(staged) != GLOVE_SHA256:
            raise ValueError('Downloaded GloVe SHA-256 differs from the recorded release.')
        staged.replace(path)


def load_dataset(protocol, run_id):
    reference = read_json(ROOT / 'config/step5a_accepted_data_reference.json')
    spec = protocol['dataset']
    source = reference['source']
    if (reference['audit'] != spec['audit'] or source['source_files'] != spec['source_files']
            or source['actual_source'] != spec['source'] or source['revision'] != spec['revision']):
        raise ValueError('The accepted data reference differs from the frozen protocol.')
    dataset, _, mapping = load_verified_dataset(ROOT, reference, run_id)
    labels = mapping['label_names']
    if labels != protocol['label_names']:
        raise ValueError('The dataset label order differs from the frozen protocol.')
    return dataset, labels


def refit(protocol, glove_path, model_dir):
    import joblib
    import numpy as np

    if model_dir.exists():
        raise FileExistsError(f'Choose a new model directory: {model_dir}')
    prepare_glove(glove_path)
    dataset, labels = load_dataset(protocol, f'classical_refit_{uuid.uuid4().hex[:8]}')
    train, validation = list(dataset['train']), list(dataset['validation'])
    # Match the saved pipeline's unlabeled train/development vector lookup.
    wanted = {word.lower() for split in (train, validation) for row in split for word in row['tokens']}
    vectors = {}
    with gzip.open(glove_path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            word, _, values = line.strip().partition(' ')
            if word in wanted:
                vectors[word] = np.fromstring(values, sep=' ', dtype=np.float32)
    if {len(vector) for vector in vectors.values()} != {50}:
        raise ValueError('Expected non-empty 50-dimensional GloVe vectors.')

    pipe = fit_pipeline('crf', 4, PARAMS, train, decoded_gold(train, labels), vectors)
    pipe['label_names'] = labels
    gold = decoded_gold(validation, labels)
    predicted = predict_pipeline(pipe, validation)
    report = evaluate_ner(gold, predicted)
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_dir.parent, prefix='.classical-refit-') as temporary:
        output = Path(temporary) / 'refit'
        output.mkdir()
        model = output / MODEL_NAME
        joblib.dump(pipe, model, compress=3)
        if predict_pipeline(joblib.load(model), validation) != predicted:
            raise ValueError('Refitted CRF/F4 predictions changed after serialization.')
        validation_predictions = write_predictions(
            output, SYSTEM, 'validation', validation, predicted, labels, PROTOCOL_SHA256,
        )
        write_json(output / REFIT_RECORD, {
            'origin': 'local_source_refit',
            'system': SYSTEM,
            'params': PARAMS,
            'model_sha256': file_sha256(model),
            'protocol_sha256': PROTOCOL_SHA256,
            'glove_url': GLOVE_URL,
            'glove_sha256': GLOVE_SHA256,
            'validation': report,
            'validation_predictions_sha256': validation_predictions['sha256'],
            'validation_roundtrip_passed': True,
            'python': platform.python_version(),
            'platform': platform.platform(),
            'versions': {name: importlib.metadata.version(name) for name in (
                'scikit-learn', 'sklearn-crfsuite', 'python-crfsuite', 'numpy', 'datasets', 'joblib',
            )},
        })
        output.rename(model_dir)
    print(f"Saved regenerated CRF/F4 to {model_dir}. Development micro F1: {report['overall']['f1']:.4%}")


def predict_test(protocol, model_dir, destination):
    import joblib

    if destination.exists():
        raise FileExistsError(f'Choose a new output directory: {destination}')
    record = read_json(model_dir / REFIT_RECORD)
    model = model_dir / MODEL_NAME
    if (record['origin'] != 'local_source_refit' or record['system'] != SYSTEM
            or record['params'] != PARAMS or record['protocol_sha256'] != PROTOCOL_SHA256
            or record['model_sha256'] != file_sha256(model) or not record['validation_roundtrip_passed']):
        raise ValueError('The checkpoint does not match the local CRF/F4 refit receipt.')
    dataset, labels = load_dataset(protocol, f'classical_test_{uuid.uuid4().hex[:8]}')
    pipe = joblib.load(model)
    if (pipe['method'], pipe['level'], pipe['label_names']) != ('crf', 4, labels):
        raise ValueError('The refit checkpoint is not the expected CRF/F4 pipeline.')
    test_rows = list(dataset['test'])
    raw = predict_pipeline(pipe, test_rows)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix='.classical-test-') as temporary:
        output = Path(temporary) / 'test'
        result = write_predictions(output, SYSTEM, 'test', test_rows, raw, labels, PROTOCOL_SHA256)
        write_json(output / 'crf_f4_test_run.json', {
            'origin': record['origin'],
            'system': SYSTEM,
            'params': PARAMS,
            'model_sha256': record['model_sha256'],
            'protocol_sha256': PROTOCOL_SHA256,
            'test_predictions_sha256': result['sha256'],
            'sentences': result['sentences'],
            'words': result['words'],
        })
        output.rename(destination)
    print(f'Exported {len(test_rows):,} test sentences to {destination}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare-glove', 'refit', 'test'))
    parser.add_argument('--glove', type=Path, default=ROOT / 'data/glove-wiki-gigaword-50.gz')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'artifacts/classical')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/classical_test')
    args = parser.parse_args()
    if args.stage == 'prepare-glove':
        prepare_glove(args.glove)
        print(f'Verified 50-dimensional GloVe archive: {args.glove}')
        return
    protocol = read_json(ROOT / 'config/ner-experiment-v1/protocol.json')
    if fingerprint(protocol) != PROTOCOL_SHA256:
        raise ValueError('The protocol fingerprint differs from the project specification.')
    if args.stage == 'refit':
        refit(protocol, args.glove, args.model_dir)
    else:
        predict_test(protocol, args.model_dir, args.output)


if __name__ == '__main__':
    main()
