"""Score the three frozen test systems from saved prediction pairs."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_DIR = Path(__file__).resolve().parents[2]
SOURCE_DIR = PROJECT_DIR / 'src'
GATE1_DIR = PROJECT_DIR / 'NER_A_to_BC_Gate1_20261104' / 'project'
PROTOCOL_SHA256 = 'f70ce61993c32c158900623a495c61efd0a70c95fadbdc2cfb572cf9d01cec01'
BASELINE_SHA256 = '0ea9a19adee61782ad80645a35da91f6cee076aa129aec23d68950b5158a4abe'
BASELINE_SYSTEM = 'memory_8bcaedf7c4f6ada7d1b3'
CRF_SYSTEM = 'member_b_04d26739cf_crf_f4'
BERT_SYSTEM = 'bert_search_46a420fb_lr_5e-05_seed42'
SYSTEM_LABELS = {
    BASELINE_SYSTEM: 'Memory baseline',
    CRF_SYSTEM: 'CRF/F4',
    BERT_SYSTEM: 'BERT seed 42',
}

sys.path.insert(0, str(SOURCE_DIR))

from metrics import bootstrap_ci, TYPES
from prediction_io import compare_prediction_files, load_predictions


def read_protocol(path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != PROTOCOL_SHA256:
        raise ValueError(f'{path} does not match the frozen v1 protocol.')
    protocol = json.loads(content)
    for filename in ('metrics.py', 'prediction_io.py'):
        source = SOURCE_DIR / filename
        if hashlib.sha256(source.read_bytes()).hexdigest() != protocol['public_source_sha256'][filename]:
            raise ValueError(f'{source} does not match the frozen v1 source.')
    return protocol


def read_test_predictions(path, system, protocol, expected_rows=None):
    if path.name != f'{system}_test.jsonl':
        raise ValueError(f'Expected {system}_test.jsonl, got {path.name}.')
    rows, metadata = load_predictions(path, expected_rows, protocol['label_names'])
    if metadata.get('split') != 'test' or metadata.get('system') != system:
        raise ValueError(f'{path.name} sidecar has the wrong split or system.')
    if metadata['protocol_sha256'] != PROTOCOL_SHA256:
        raise ValueError(f'{path.name} sidecar does not match the frozen v1 protocol.')
    test_audit = protocol['dataset']['audit']['splits']['test']
    if (metadata['sentences'], metadata['words']) != (test_audit['rows'], test_audit['tokens']):
        raise ValueError(f'{path.name} does not have the official test split counts.')
    if system == BASELINE_SYSTEM and metadata['sha256'] != BASELINE_SHA256:
        raise ValueError(f'{path.name} differs from the accepted Step 5a test predictions.')
    return rows, metadata


def collect_test_report(protocol_path, baseline_path, crf_path, bert_path):
    protocol = read_protocol(protocol_path)
    baseline, baseline_metadata = read_test_predictions(baseline_path, BASELINE_SYSTEM, protocol)
    label_to_id = {label: index for index, label in enumerate(protocol['label_names'])}
    expected_rows = [
        {'id': row['sentence_id'], 'tokens': row['tokens'],
         'ner_tags': [label_to_id[tag] for tag in row['gold_tags']]}
        for row in baseline
    ]
    crf, crf_metadata = read_test_predictions(crf_path, CRF_SYSTEM, protocol, expected_rows)
    bert, bert_metadata = read_test_predictions(bert_path, BERT_SYSTEM, protocol, expected_rows)
    options = {key: protocol['uncertainty'][key] for key in ('n_resamples', 'confidence', 'seed')}
    gold = [row['gold_tags'] for row in baseline]
    models = [
        {
            'model': SYSTEM_LABELS[metadata['system']],
            'prediction_input': metadata,
            'bootstrap': bootstrap_ci(gold, [row['raw_pred_tags'] for row in rows], **options),
        }
        for rows, metadata in ((baseline, baseline_metadata), (crf, crf_metadata), (bert, bert_metadata))
    ]
    paired = compare_prediction_files(crf_path, bert_path, **options)
    if paired['prediction_file_sha256'] != {'a': crf_metadata['sha256'], 'b': bert_metadata['sha256']}:
        raise ValueError('Paired comparison inputs changed during report generation.')

    return {
        'split': 'test',
        'dataset': {key: protocol['dataset'][key] for key in ('source', 'revision')},
        'protocol_sha256': PROTOCOL_SHA256,
        'metric_contract': protocol['metric_contract'],
        'models': models,
        'paired_comparison': paired,
    }


def table_rows(report):
    for model in report['models']:
        bootstrap = model['bootstrap']
        point = bootstrap['point']
        for group, scores in [('overall', point['overall']), *point['per_type'].items()]:
            interval = bootstrap['intervals'][group]['f1']
            yield {'model': model['model'], 'entity_type': group, **scores,
                   'f1_ci_low': interval['low'], 'f1_ci_high': interval['high']}


def write_report(report, destination):
    rows = list(table_rows(report))
    first_point = report['models'][0]['bootstrap']['point']
    paired = report['paired_comparison']
    delta = paired['intervals']['overall']['f1']
    lines = [
        '# CoNLL-2003 test results', '',
        f"{first_point['sentences']:,} sentences, {first_point['words']:,} words, "
        f"{first_point['overall']['support']:,} gold entities. Entity boundaries and types match exactly "
        'under strict IOB2. Scores and confidence limits are percentages.', '',
        '| Model | Type | Gold entities | P | R | F1 | 95% F1 CI |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    lines.extend(
        f"| {row['model']} | {row['entity_type']} | {row['support']:,} | "
        f"{row['precision']:.4%} | {row['recall']:.4%} | {row['f1']:.4%} | "
        f"[{row['f1_ci_low']:.4%}, {row['f1_ci_high']:.4%}] |"
        for row in rows
    )
    lines.extend([
        '',
        f"The paired BERT seed 42 minus CRF/F4 micro F1 difference is {100 * delta['estimate']:+.4f} "
        f"percentage points (95% CI [{100 * delta['low']:+.4f}, {100 * delta['high']:+.4f}]).",
        '',
        f"Intervals use {paired['n_resamples']:,} original-sentence bootstrap resamples (seed {paired['seed']}) "
        'and reflect sentence-sampling variability conditional on the fixed checkpoints.',
    ])

    if destination.exists():
        raise FileExistsError(f'Choose a new output directory. {destination} already exists.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        staged = Path(temp_dir) / 'report'
        staged.mkdir()
        with (staged / 'test_results.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (staged / 'test_results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        (staged / 'test_results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--crf', type=Path, required=True, help='CRF/F4 test JSONL')
    parser.add_argument('--bert', type=Path, required=True, help='BERT seed 42 test JSONL')
    parser.add_argument('--output', type=Path, required=True, help='New directory for the test report')
    parser.add_argument('--protocol', type=Path, default=GATE1_DIR / 'config/ner-experiment-v1/protocol.json')
    parser.add_argument('--baseline', type=Path,
                        default=GATE1_DIR / 'results/predictions' / f'{BASELINE_SYSTEM}_test.jsonl')
    args = parser.parse_args()
    try:
        report = collect_test_report(args.protocol, args.baseline, args.crf, args.bert)
        write_report(report, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Test report failed. {error}\n')
    print(f'Wrote test report to {args.output.resolve()}')


if __name__ == '__main__':
    main()
