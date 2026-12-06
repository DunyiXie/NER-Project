# Classical models

Run from the unzipped project root in the project's Python 3.12 CPU environment. The requirements reproduce Member B's direct dependency versions. The frozen original checkpoint was fitted under Windows Python 3.12.14 and reloaded on Colab Linux Python 3.12.13 for the accepted test run.

```bash
python -m pip install -r classical/requirements.txt
python -m pip check
python classical/run_classical.py refit
python classical/run_classical.py test
```

The refit uses the frozen CRF/F4 setting `c1=0.01`, `c2=0.1` with training labels only. It reads the pinned CoNLL-2003 splits and verifies their recorded order. The GloVe lookup follows the original train/development vocabulary policy and returns zeros for out-of-lookup words. The refit creates `artifacts/classical/crf_f4.joblib` and a run record with development metrics and a post-serialization parity check. The test step creates `results/classical_test/member_b_04d26739cf_crf_f4_test.jsonl`, its `.meta.json` sidecar and a run record identifying the checkpoint as a local refit. Platform or dependency differences can affect regenerated model bytes and predictions.

The refit downloads the exact GloVe archive to `data/glove-wiki-gigaword-50.gz` and verifies SHA-256 `5c55f98957aa9fed8d2ac5fb1dcff57af3b23c5a3ee7af3f7945f8d49198eb24`. To download or check it separately, run `python classical/run_classical.py prepare-glove`. The public archive is [Gensim's `glove-wiki-gigaword-50.gz` release asset](https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz).

## Development experiments

```bash
python classical/run_classical.py prepare-glove
python classical/member_b.py --glove data/glove-wiki-gigaword-50.gz
python classical/member_b_budgets.py results/member_b_<run-id>/validation.json
```

Replace `<run-id>` with the identifier from the CV run. The original CV code uses document-safe train folds, chooses configurations by mean fold entity F1 and writes per-fold results and development predictions under `results/`. The runtime-based CRF fallback is recorded in each run's `timing.json`. Use `--skip-embeddings` for the non-GloVe variants. F3 uses research-only gold POS/chunk features. The budget script fits and evaluates the selected F2 setups on nested training-document subsets.

## Contextual representation analysis

In the BERT environment, install `matplotlib==3.10.0` and use a regenerated or separately retained BERT seed-42 checkpoint directory containing `model.safetensors` and the tokenizer files.

```bash
python -m pip install matplotlib==3.10.0
python classical/member_b_step7.py /path/to/bert/checkpoint
```

The output is the development-only PCA/t-SNE/cluster analysis under `results/member_b_repr_<run-id>/`.
