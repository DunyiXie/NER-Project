# English Named Entity Recognition on CoNLL-2003

**City University of Hong Kong · CS 5489 · Group 14**

This project finds people, organizations, locations, and miscellaneous named entities in English text. We compared a training-only dictionary baseline, a conditional random field (CRF), and fine-tuned BERT. The Python command-line demo takes a raw sentence and returns entity text, type, and character offsets as JSON.

## Contributions

**Dunyi Xie — data, preprocessing, and evaluation**

- Ran the CoNLL-2003 data audit and exploratory analysis in Colab Enterprise, prepared first-subword label alignment for BERT and RoBERTa, and ran the dictionary baseline using entities from the training split. [Data analysis](step2_eda.py) · [Subword alignment](step3_alignment.py) · [Dictionary baseline](step5a_memory.py)
- Coordinated the shared strict IOB2 evaluation, validated teammates’ prediction exports, analyzed boundary and type errors, and consolidated the held-out results with paired bootstrap confidence intervals. [Evaluation metrics](metrics.py) · [Final test summary code](summarize_test.py)

**Teammates** handled classical feature engineering and LR/SVM/CRF experiments, plus BERT and RoBERTa fine-tuning and checkpoint selection. The final test comparison and raw-text extraction demo were team deliverables. [Classical models](run_classical.py) · [Transformer training](train.py) · [Extraction CLI](extract.py)

## Final test results

The held-out CoNLL-2003 test split contains **3,453 sentences** and **5,648 annotated entities**. Precision, recall, and F1 are micro-averaged at entity level. A prediction counts as correct when its span and type both match.

| Model | Precision | Recall | Micro-F1 |
| --- | ---: | ---: | ---: |
| Training-only dictionary | 72.10% | 46.76% | 56.73% |
| CRF with GloVe features (F4) | 84.11% | 81.82% | 82.95% |
| Fine-tuned BERT (seed 42) | 90.64% | 91.68% | **91.15%** |

BERT scored **8.21 percentage points** above CRF in micro-F1. The paired 95% confidence interval was **+7.26 to +9.15 points**, based on 2,000 sentence-level bootstrap resamples. RoBERTa and the other model variants were evaluated on the development split. [Final test roster](final_scope.json)

## Example output

For `I study at City University of Hong Kong.`, the saved BERT checkpoint returned:

```json
[
  {"text": "City University of Hong Kong", "type": "ORG", "start": 11, "end": 39}
]
```

Offsets index the original string from zero, with an exclusive end.

## Run the project

Use a Linux or Colab runtime. The course submission archive `ProjectGroup_14_Code.zip` contains the expected directory layout. If starting from this repository, run the following from the clone root to assemble the same layout in a separate folder.

<details>
<summary>Set up the directory layout from a GitHub clone</summary>

```bash
mkdir -p ProjectGroup_14_Code/{src,config/ner-experiment-v1,classical,transformer,evaluation/final_metrics,tools,data}
cp run_core.py requirements-core.txt ProjectGroup_14_Code/
cp data.py experiment_protocol.py extractor.py local_backup.py metrics.py prediction_io.py \
  step1_data.py step2_eda.py step3_alignment.py step5a_memory.py ProjectGroup_14_Code/src/
cp final_scope.json label_mapping.json step5a_accepted_data_reference.json ProjectGroup_14_Code/config/
cp protocol.json train_3fold.json train_5fold.json ProjectGroup_14_Code/config/ner-experiment-v1/
cp member_b.py member_b_budgets.py member_b_step7.py run_classical.py requirements.txt ProjectGroup_14_Code/classical/
cp 'README (1).md' ProjectGroup_14_Code/classical/README.md
cp train.py predict.py experiment.py f7.py torch-constraint.txt ProjectGroup_14_Code/transformer/
cp 'requirements (2).txt' ProjectGroup_14_Code/transformer/requirements.txt
cp development.py ProjectGroup_14_Code/evaluation/
cp summarize_test.py ProjectGroup_14_Code/evaluation/final_metrics/
cp extract.py ProjectGroup_14_Code/tools/
cd ProjectGroup_14_Code
```

</details>

### BERT and text extraction

Use a Python 3.13 NVIDIA GPU environment. Run these commands from `ProjectGroup_14_Code/`. The training step creates the checkpoint and tokenizer used by the extraction command. If you have a compatible saved checkpoint, you can point `--model` to that directory.

```bash
python -m venv --without-pip .venv-transformer
python -m pip --isolated --python .venv-transformer/bin/python install --index-url https://pypi.org/simple pip
.venv-transformer/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 -r transformer/torch-constraint.txt
.venv-transformer/bin/python -m pip install -c transformer/torch-constraint.txt -r transformer/requirements.txt
.venv-transformer/bin/python -m pip check
.venv-transformer/bin/python transformer/train.py --output artifacts/bert
.venv-transformer/bin/python tools/extract.py --model artifacts/bert/best_model \
  --text 'I study at City University of Hong Kong.'
```

### Baseline and final comparison

The CPU stages use Python 3.12. Use separate environments for the core and classical dependencies. The scripts download the pinned CoNLL-2003 data and the CRF stage downloads the required GloVe vectors. [Dataset revision](https://huggingface.co/datasets/tomaarsen/conll2003/tree/3a0c0677d3177b6122fceed3239dda7a5de6a514)

```bash
python -m venv --without-pip .venv-core
python -m pip --isolated --python .venv-core/bin/python install --index-url https://pypi.org/simple pip
.venv-core/bin/python -m pip install -r requirements-core.txt
.venv-core/bin/python -m pip check
.venv-core/bin/python run_core.py all

python -m venv --without-pip .venv-classical
python -m pip --isolated --python .venv-classical/bin/python install --index-url https://pypi.org/simple pip
.venv-classical/bin/python -m pip install -r classical/requirements.txt
.venv-classical/bin/python -m pip check
.venv-classical/bin/python classical/run_classical.py refit
.venv-classical/bin/python classical/run_classical.py test
```

Generate BERT test predictions in the GPU environment, then bring the prediction files and their `.meta.json` sidecars together for scoring in the core environment.

```bash
.venv-transformer/bin/python transformer/predict.py --model artifacts/bert/best_model \
  --split test --output results/bert_test

.venv-core/bin/python evaluation/final_metrics/summarize_test.py \
  --protocol config/ner-experiment-v1/protocol.json \
  --baseline results/predictions/memory_8bcaedf7c4f6ada7d1b3_test.jsonl \
  --crf results/classical_test/member_b_04d26739cf_crf_f4_test.jsonl \
  --bert results/bert_test/bert_search_46a420fb_lr_5e-05_seed42_test.jsonl \
  --output results/final_test
```

The reported scores come from the team’s recorded Colab runs. Retraining can produce different results across runtimes.
