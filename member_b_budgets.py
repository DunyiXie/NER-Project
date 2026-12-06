"""Compare deployable models under matched, nested training budgets."""
import argparse
import json
from pathlib import Path
import uuid

import numpy as np

from member_b import ROOT, dump, fit_predict
from data import decoded_gold, load_verified_dataset
from metrics import evaluate_ner

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('validation_json', type=Path)
    args = parser.parse_args()
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    results = read(args.validation_json)
    params = {model: next(value['best']['params'] for key, value in results.items()
                          if key.endswith(f'_{model}_f2'))
              for model in ('lr', 'svm', 'crf')}
    run = 'member_b_budgets_' + uuid.uuid4().hex[:10]
    output = ROOT/'results'/run
    output.mkdir(parents=True)
    ds, _, mapping = load_verified_dataset(ROOT,read(ROOT/'config/step5a_accepted_data_reference.json'),run)
    train, dev = list(ds['train']), list(ds['validation'])
    labels = mapping['label_names']
    gold, dev_gold = decoded_gold(train,labels), decoded_gold(dev,labels)
    docs = sorted({r['document_id'] for r in train})
    records = []
    for seed in (42,52,62):
        order = np.random.default_rng(seed).permutation(docs)
        for fraction in (.10,.25,.50,1.):
            if fraction == 1 and seed != 42:
                continue
            chosen = set(order[:max(1,round(len(docs)*fraction))])
            ids = [i for i,r in enumerate(train) if r['document_id'] in chosen]
            for model, settings in params.items():
                pred = fit_predict(model,2,settings,[train[i] for i in ids],[gold[i] for i in ids],dev)
                scores = evaluate_ner(dev_gold,pred)
                records.append(dict(seed=seed,model=model,document_fraction=fraction,
                                    train_sentences=len(ids),train_documents=len(chosen),scores=scores))
                dump(output/'scores.json',records)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    for model in params:
        fractions = (.10,.25,.50,1.)
        groups = [[r['scores']['overall']['f1'] for r in records
                   if r['model']==model and r['document_fraction']==f] for f in fractions]
        ax.errorbar(fractions,[np.mean(g) for g in groups],
                    yerr=[np.std(g,ddof=1) if len(g)>1 else 0 for g in groups],marker='o',label=model)
    ax.set(xlabel='Fraction of training documents',ylabel='Validation micro entity F1')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/'learning_curve.png',dpi=160)

if __name__ == '__main__':
    main()
