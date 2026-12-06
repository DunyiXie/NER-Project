"""Member B: frozen-fold classical NER, validation only."""
import argparse
import gzip
import json
import statistics
import sys
import time
import uuid
from itertools import chain, product
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from data import load_verified_dataset, decoded_gold
from experiment_protocol import verify_fold_plan, fingerprint
from metrics import evaluate_ner
from prediction_io import write_predictions

def features(row, level):
    words = row['tokens']
    for i, w in enumerate(words):
        x = dict(word=w.lower(), upper=w.isupper(), title=w.istitle(),
                 digit=w.isdigit(), prefix=w[:3].lower(), suffix=w[-3:].lower())
        if level >= 2:
            for j in (-2, -1, 1, 2):
                x[f'context{j}'] = words[i+j].lower() if 0 <= i+j < len(words) else '<boundary>'
        if level == 3:
            x.update(pos=str(row['pos_tags'][i]), chunk=str(row['chunk_tags'][i]))
        yield x

def transform_rows(rows, level, vectors=None, clusters=None):
    sentences = [list(features(r, level)) for r in rows]
    if level in (4, 5):
        zero = np.zeros(len(next(iter(vectors.values()))))
        for x in chain.from_iterable(sentences):
            w = x['word']
            x.update({f'emb{i}':float(v) for i,v in enumerate(vectors.get(w, zero))})
            if level == 5:
                x['cluster'] = str(clusters.get(w, 'unknown'))
    return sentences

def fit_pipeline(method, level, params, train, gold, vectors=None):
    km, clusters, vec, svd = None, {}, None, None
    if level == 5:
        vocabulary = sorted({w.lower() for r in train for w in r['tokens']} & vectors.keys())
        km = KMeans(n_clusters=32, n_init=10, random_state=42)
        clusters = dict(zip(vocabulary, km.fit_predict([vectors[w] for w in vocabulary])))
    a = transform_rows(train, level, vectors, clusters)
    if method == 'crf':
        from sklearn_crfsuite import CRF
        model = CRF(algorithm='lbfgs', max_iterations=60, **params)
        model.fit(a, gold)
    else:
        vec = DictVectorizer()
        x = vec.fit_transform(chain.from_iterable(a))
        if level == 6:
            svd = TruncatedSVD(n_components=min(64,x.shape[1]-1), random_state=42)
            x = svd.fit_transform(x)
        model = (LogisticRegression(solver='saga', max_iter=300, random_state=42, **params)
                 if method == 'lr' else LinearSVC(random_state=42, **params))
        model.fit(x, list(chain.from_iterable(gold)))
    return dict(method=method,level=level,model=model,vectorizer=vec,svd=svd,
                kmeans=km,clusters=clusters,vectors=vectors if level in (4,5) else None)

def predict_pipeline(pipeline, rows):
    p = pipeline
    b = transform_rows(rows,p['level'],p['vectors'],p['clusters'])
    if p['method']=='crf':
        return [list(sentence) for sentence in p['model'].predict(b)]
    z = p['vectorizer'].transform(chain.from_iterable(b))
    if p['svd'] is not None:
        z = p['svd'].transform(z)
    flat = iter(p['model'].predict(z).tolist())
    return [[next(flat) for _ in sent] for sent in b]

def fit_predict(method, level, params, train, gold, valid, vectors=None):
    return predict_pipeline(fit_pipeline(method,level,params,train,gold,vectors),valid)

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--glove', type=Path, help='Unzipped GloVe text vectors')
    p.add_argument('--skip-embeddings', action='store_true')
    p.add_argument('--embeddings-only', action='store_true')
    args = p.parse_args()
    if args.embeddings_only and not args.glove:
        p.error('--embeddings-only requires --glove')
    if not args.glove and not args.skip_embeddings:
        p.error('Supply --glove or explicitly use --skip-embeddings')
    run = 'member_b_' + uuid.uuid4().hex[:10]
    out = ROOT/'results'/run
    out.mkdir(parents=True)
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    cfg = ROOT/'config'
    proto = cfg/'ner-experiment-v1'
    protocol = read(proto/'protocol.json')
    digest = fingerprint(protocol)
    ds, _, mapping = load_verified_dataset(ROOT, read(cfg/'step5a_accepted_data_reference.json'), run)
    train, dev = list(ds['train']), list(ds['validation'])
    labels = mapping['label_names']
    gold, dev_gold = decoded_gold(train,labels), decoded_gold(dev,labels)
    def folds(n):
        name = f'train_{n}fold'
        plan = read(proto/(name+'.json'))
        if fingerprint(plan) != protocol['fold_plan_sha256'][name]:
            raise ValueError('Fold hash mismatch')
        verify_fold_plan(plan, train)
        return plan['folds']
    five = folds(5)
    vectors = None
    if args.glove:
        wanted = {w.lower() for r in chain(train,dev) for w in r['tokens']}
        vectors = {}
        opener = gzip.open if args.glove.suffix == '.gz' else open
        with opener(args.glove, 'rt', encoding='utf-8') as stream:
            for line in stream:
                word, _, values = line.strip().partition(' ')
                if word in wanted:
                    vectors[word] = np.fromstring(values, sep=' ', dtype=np.float32)
    linear = [{'C':c} for c in (.1,1.,3.)]
    grid = sorted(product((.01,.05,.1,.3,1.), repeat=2), key=lambda pair: (-sum(pair),pair))
    chosen = np.random.default_rng(42).choice(len(grid),10,replace=False)
    crf = [dict(zip(('c1','c2'),grid[i])) for i in sorted(chosen)]
    levels = [1,2,3,6] if vectors is None else list(range(1,7))
    jobs = [(m,k,linear) for m in ('lr','svm') for k in (1,2,3)]
    jobs += [('crf',k,crf) for k in levels if k != 6] + [('lr',6,linear)]
    if args.embeddings_only:
        jobs = [job for job in jobs if job[1] in (4,5)]
    dump(out/'search_plan.json',dict(protocol=digest,jobs=jobs,seed=42,skipped_embeddings=vectors is None))
    start = time.monotonic()
    pilot = train[:1500]
    fit_predict('crf',2,crf[0],pilot,gold[:len(pilot)],pilot[:25])
    estimate = (time.monotonic()-start)*len(five)*len(crf)*len(five[0]['train_indices'])/len(pilot)
    crf_folds = folds(3) if estimate > 14400 else five
    dump(out/'timing.json',dict(estimated_seconds=estimate,crf_folds=len(crf_folds)))
    results = {}
    for method, level, grid in jobs:
        key = f'{run}_{method}_f{level}'
        scores = []
        plan = crf_folds if method == 'crf' else five
        for params in grid:
            fs = []
            for fold in plan:
                t,v = fold['train_indices'],fold['validation_indices']
                pick = lambda rows, ix: [rows[i] for i in ix]
                pred = fit_predict(method,level,params,pick(train,t),pick(gold,t),pick(train,v),vectors)
                fs.append(evaluate_ner(pick(gold,v),pred)['overall']['f1'])
            scores.append(dict(params=params,fold_f1=fs,mean=statistics.mean(fs),std=statistics.stdev(fs)))
            dump(out/(key+'_cv.json'),scores)
        best = max(scores,key=lambda s:s['mean'])
        pred = fit_predict(method,level,best['params'],train,gold,dev,vectors)
        write_predictions(ROOT/'results'/'predictions',key,'validation',dev,pred,labels,digest)
        results[key] = dict(best=best,validation=evaluate_ner(dev_gold,pred))
        dump(out/'validation.json',results)
        print(key,results[key]['validation']['overall']['f1'],flush=True)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9,5))
    ax.barh([k.removeprefix(run+'_') for k in results],
            [r['validation']['overall']['f1'] for r in results.values()])
    ax.set(xlabel='Validation micro entity F1',xlim=(0,1))
    fig.tight_layout()
    fig.savefig(out/'validation_f1.png',dpi=160)

if __name__ == '__main__':
    main()

