"""Step 7: descriptive clustering of contextual entity-start representations."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from member_b import ROOT
from data import load_verified_dataset
from step1_data import file_sha256
import uuid

def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    args = p.parse_args()
    run = 'member_b_repr_' + uuid.uuid4().hex[:10]
    out = ROOT/'results'/run
    out.mkdir(parents=True)
    ref = json.loads((ROOT/'config/step5a_accepted_data_reference.json').read_text(encoding='utf-8'))
    ds, _, mapping = load_verified_dataset(ROOT,ref,run)
    names = mapping['label_names']
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModel.from_pretrained(args.checkpoint).to(device).eval()
    dev = ds['validation']
    indices = np.random.default_rng(42).permutation(len(dev))[:800]
    vectors, labels = [], []
    with torch.inference_mode():
        for start in range(0,len(indices),16):
            rows = [dev[int(i)] for i in indices[start:start+16]]
            enc = tokenizer([r['tokens'] for r in rows],is_split_into_words=True,
                            padding=True,truncation=True,max_length=256,return_tensors='pt')
            hidden = model(**{k:v.to(device) for k,v in enc.items()}).last_hidden_state.cpu().numpy()
            for i,row in enumerate(rows):
                last = None
                for j,w in enumerate(enc.word_ids(i)):
                    if w is not None and w != last:
                        tag = names[row['ner_tags'][w]]
                        if tag.startswith('B-'):
                            vectors.append(hidden[i,j])
                            labels.append(tag[2:])
                    last = w
    x = np.asarray(vectors)
    pca = PCA(n_components=min(50,len(x),x.shape[1]),random_state=42)
    z = pca.fit_transform(x)
    clusters = KMeans(n_clusters=4,n_init=10,random_state=42).fit_predict(z)
    purity = contingency_matrix(labels,clusters).max(axis=0).sum()/len(z)
    metrics = dict(checkpoint=args.checkpoint,split='validation',seed=42,entity_starts=len(z),
                   sampled_sentences=len(indices), weights_sha256=file_sha256(Path(args.checkpoint)/'model.safetensors') if Path(args.checkpoint).is_dir() else None,
                   purity=float(purity),ari=float(adjusted_rand_score(labels,clusters)),
                   silhouette=float(silhouette_score(z,clusters,sample_size=min(2000,len(z)),random_state=42)))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    fig,axes = plt.subplots(1,3,figsize=(15,4))
    tsne = TSNE(perplexity=min(30,len(z)-1),random_state=42,init='pca').fit_transform(z)
    y = np.asarray(labels)
    for tag in sorted(set(labels)):
        axes[0].scatter(*z[y==tag,:2].T,s=8,alpha=.4,label=tag)
        axes[2].scatter(*tsne[y==tag].T,s=8,alpha=.4,label=tag)
    axes[0].legend()
    axes[0].set(xlabel='PC1',ylabel='PC2',title='Validation entity starts')
    axes[1].plot(np.arange(1,len(pca.explained_variance_ratio_)+1),np.cumsum(pca.explained_variance_ratio_))
    axes[1].set(xlabel='Components',ylabel='Cumulative explained variance')
    axes[2].set(title='t-SNE of validation entity starts',xlabel='Dimension 1',ylabel='Dimension 2')
    fig.tight_layout()
    fig.savefig(out/'representation.png',dpi=160)

if __name__ == '__main__':
    main()

