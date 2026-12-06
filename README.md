# Group 14 · English Named Entity Recognition

This project uses CoNLL-2003 to train and evaluate English NER systems and to extract named entities from a raw sentence. The final test comparison uses a training-only memory baseline, CRF/F4, and BERT seed 42. Entity precision, recall, and F1 use strict IOB2, with exact boundaries and types. The code also reproduces the development experiments for classical feature variants, RoBERTa, and frozen BERT features (F7).

Run the commands below from the extracted `ProjectGroup_14_Code/` directory in Google Colab Enterprise. Use Python 3.12 for the CPU stages and a Python 3.13 NVIDIA GPU runtime for the Transformer stages. The recorded final runs used Python 3.12.13 for CRF and Python 3.13.15 with a Tesla T4 for BERT. Use separate virtual environments for the different dependency locks. The commands can be run in a Colab `%%bash` cell after setting the working directory to the extracted project root.

## Dataset and preprocessing

- **Download source.** [CoNLL-2003, `tomaarsen/conll2003` at the pinned Parquet revision](https://huggingface.co/datasets/tomaarsen/conll2003/tree/3a0c0677d3177b6122fceed3239dda7a5de6a514). The loader downloads `train-00000-of-00001.parquet`, `validation-00000-of-00001.parquet`, `test-00000-of-00001.parquet`, and their source card. Consult the dataset card for access and redistribution terms.
- **Preparation command.** After installing `requirements-core.txt`, run `.venv-core/bin/python run_core.py prepare`. This verifies the original file hashes, 14,041/3,250/3,453 sentence counts, original split and sentence order, label metadata, and the locked document-safe training folds. It writes Arrow data and verifies that it can read it back. CoNLL tokens and labels retain their original form. The Transformer scripts call `src/step3_alignment.py` to perform first-subword alignment and whole-word chunking at 256 subwords, then reassemble complete original sentences for evaluation.
- **Data location.** Leave `data/` empty on extraction. The scripts create the directories below. For CRF/F4 or the GloVe feature experiments, `classical/run_classical.py prepare-glove` downloads and checks the public [Gensim `glove-wiki-gigaword-50` archive](https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz). A manual download goes at the same path.

```text
ProjectGroup_14_Code/
├── config/                             Label mapping, frozen protocol, data audit and fold indices
├── src/                                Shared data, alignment, metrics, baseline and extractor
├── data/                               Empty in this ZIP
│   ├── hf_cache/hub/                    Downloaded Parquet and source card
│   ├── hf_cache/arrow/                  Hugging Face processing cache
│   ├── conll2003_<run-id>/              Verified Arrow dataset (train/validation/test)
│   ├── tokenizer_cache/                 Pinned tokenizer files, downloaded by Transformer jobs
│   └── glove-wiki-gigaword-50.gz        Verified GloVe input, downloaded for classical jobs
├── classical/                          Classical model training, evaluation and representation analysis
├── transformer/                        BERT/RoBERTa training, test prediction and F7
├── evaluation/                         Development error analysis and final test statistics
├── tools/extract.py                     Raw-sentence extraction command
├── artifacts/                          Locally trained checkpoints, written at run time
└── results/                            Predictions, metrics and analysis, written at run time
```

## 1. Data audit, EDA and memory baseline · Python 3.12 CPU

```bash
python -m venv --without-pip .venv-core
python -m pip --isolated --python .venv-core/bin/python install --index-url https://pypi.org/simple pip
.venv-core/bin/python -m pip install -r requirements-core.txt
.venv-core/bin/python -m pip check
.venv-core/bin/python run_core.py all
```

`all` verifies the data, writes EDA tables and figures and fits the dictionary on train only. It exports development and final test predictions to `results/predictions/` and checks that their digests match the accepted baseline. `eda` and `memory` run the individual stages.

## 2. CRF/F4 · Python 3.12 CPU

```bash
python -m venv --without-pip .venv-classical
python -m pip --isolated --python .venv-classical/bin/python install --index-url https://pypi.org/simple pip
.venv-classical/bin/python -m pip install -r classical/requirements.txt
.venv-classical/bin/python -m pip check
.venv-classical/bin/python classical/run_classical.py refit
.venv-classical/bin/python classical/run_classical.py test
```

The refit uses the frozen setting `c1=0.01, c2=0.1` and saves a model, validation predictions and provenance in `artifacts/classical/`. Test predictions and their sidecar go in `results/classical_test/`. See [the classical model instructions](classical/README.md) for the LR/SVM/CRF feature comparisons, training-budget experiment and PCA/t-SNE/clustering.

## 3. BERT seed 42 · Python 3.13 NVIDIA GPU

```bash
python -m venv --without-pip .venv-transformer
python -m pip --isolated --python .venv-transformer/bin/python install --index-url https://pypi.org/simple pip
.venv-transformer/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 -r transformer/torch-constraint.txt
.venv-transformer/bin/python -m pip install -c transformer/torch-constraint.txt -r transformer/requirements.txt
.venv-transformer/bin/python -m pip check
.venv-transformer/bin/python transformer/train.py --output artifacts/bert
.venv-transformer/bin/python transformer/predict.py --model artifacts/bert/best_model --split test --output results/bert_test
```

The training command downloads the pinned `google-bert/bert-base-cased` model, trains for three epochs on the training split with learning rate `5e-5` and seed `42`, and stores the checkpoint selected by development micro F1 in `artifacts/bert/best_model/`. The test stage uses that local checkpoint. A separately retained original BERT seed-42 checkpoint and tokenizer may also be supplied with `--model`. Each run writes provenance so regenerated scores can be distinguished from the accepted results. Regenerated CRF or BERT model bytes and scores can vary by platform or runtime.

For the development comparison, `transformer/train.py --encoder roberta` uses the pinned `FacebookAI/roberta-base` source. For either encoder, use `--learning-rate 2e-5 --seed 42` for the other candidate, and `--learning-rate 5e-5 --seed 52` or `--seed 62` for the seed repeats. Give each run a different `--output` directory. For F7, run `.venv-transformer/bin/python transformer/f7.py`. It extracts the frozen encoder's original-word features into `results/f7_frozen_bert_v1/feature_cache/`, selects the linear classifier on the fixed five training folds, and exports validation metrics and predictions.

## 4. Evaluation and raw-text extraction

Use the generated JSONL and adjacent `.meta.json` files. If the two model stages ran on different Colab runtimes, bring the prediction pairs together in the paths below before scoring. The evaluation commands run in the Python 3.12 core environment.

```bash
.venv-core/bin/python evaluation/development.py \
  results/predictions/memory_8bcaedf7c4f6ada7d1b3_validation.jsonl \
  artifacts/classical/member_b_04d26739cf_crf_f4_validation.jsonl \
  artifacts/bert/bert_search_46a420fb_lr_5e-05_seed42_validation.jsonl \
  --output results/development.json

.venv-core/bin/python evaluation/final_metrics/summarize_test.py \
  --protocol config/ner-experiment-v1/protocol.json \
  --baseline results/predictions/memory_8bcaedf7c4f6ada7d1b3_test.jsonl \
  --crf results/classical_test/member_b_04d26739cf_crf_f4_test.jsonl \
  --bert results/bert_test/bert_search_46a420fb_lr_5e-05_seed42_test.jsonl \
  --output results/final_test
```

The final summary checks original sentence IDs, tokens and gold labels. It computes overall and per-type results and uses 2,000 sentence bootstrap draws (seed 2026) for 95% confidence intervals and the BERT-minus-CRF difference.

Use the GPU environment and a trained BERT checkpoint to extract entities from an English sentence. Output entries contain `text`, `type`, `start`, and `end`. The zero-based character range `[start, end)` indexes the original input string.

```bash
.venv-transformer/bin/python tools/extract.py --model artifacts/bert/best_model \
  --text 'I study at City University of Hong Kong.'
```

The ZIP contains source and configuration. Downloaded data, GloVe vectors, fitted checkpoints, and raw predictions are generated in the named runtime directories.
