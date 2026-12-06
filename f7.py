"""Reproduce the frozen-BERT F7 development experiment from the original notebook cells."""

import argparse


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from experiment import ROOT, load_experiment

    PROJECT_ROOT = ROOT
    dataset, f7_protocol = load_experiment()
    from experiment_protocol import fingerprint

    # These names came from the shared data loader in the original notebook.
    ROBERTA_PROTOCOL_SHA256 = fingerprint(f7_protocol)
    ROBERTA_LABEL_NAMES = f7_protocol["label_names"]
    roberta_train_rows = list(dataset["train"])
    roberta_valid_rows = list(dataset["validation"])

    # Member C notebook cell 109
    import json
    from pathlib import Path
    from experiment_protocol import fingerprint, verify_fold_plan

    f7_config_dir = Path(PROJECT_ROOT) / "config" / "ner-experiment-v1"
    f7_protocol = json.loads(
        (f7_config_dir / "protocol.json").read_text(encoding="utf-8")
    )
    f7_fold_plan = json.loads(
        (f7_config_dir / "train_5fold.json").read_text(encoding="utf-8")
    )

    F7_PROTOCOL_SHA256 = fingerprint(f7_protocol)
    assert F7_PROTOCOL_SHA256 == ROBERTA_PROTOCOL_SHA256
    assert fingerprint(f7_fold_plan) == (
        f7_protocol["fold_plan_sha256"]["train_5fold"]
    )

    f7_train_rows = roberta_train_rows
    f7_valid_rows = roberta_valid_rows
    F7_LABEL_NAMES = list(f7_protocol["label_names"])

    assert F7_LABEL_NAMES == ROBERTA_LABEL_NAMES
    assert len(f7_train_rows) == 14041
    assert len(f7_valid_rows) == 3250

    f7_fold_audit = verify_fold_plan(f7_fold_plan, f7_train_rows)
    assert f7_fold_audit["n_splits"] == 5

    print("Training sentences:", len(f7_train_rows))
    print("Validation sentences:", len(f7_valid_rows))
    print("CV folds:", f7_fold_audit["n_splits"])
    print("Shared documents across fold boundaries:",
          f7_fold_audit["shared_documents"])
    print("F7 data and folds ready.")

    # Member C notebook cell 110
    import json
    from pathlib import Path
    from importlib.metadata import version
    from experiment_protocol import fingerprint

    f7_protocol = json.loads(
        (Path(PROJECT_ROOT) / "config/ner-experiment-v1/protocol.json")
        .read_text(encoding="utf-8")
    )
    assert fingerprint(f7_protocol) == ROBERTA_PROTOCOL_SHA256

    F7_RUN_DIR = Path(PROJECT_ROOT) / "results" / "f7_frozen_bert_v1"

    f7_plan = {
        "version": "f7-frozen-bert-v1",
        "protocol_sha256": fingerprint(f7_protocol),
        "fold_plan_sha256": f7_protocol["fold_plan_sha256"]["train_5fold"],
        "data_sha256": {
            split: f7_protocol["dataset"]["audit"]["splits"][split][
                "ordered_core_sha256"
            ]
            for split in ("train", "validation")
        },
        "label_names": f7_protocol["label_names"],
        "encoder": {
            "source": "google-bert/bert-base-cased",
            "revision": "cd5ef92a9fb2f889e972770a36d4ed042daf221e",
            "frozen": True, "eval_mode": True, "autocast": False,
            "dtype": "float32", "cache_dtype": "float32",
            "layer": "last_hidden_state", "dimension": 768,
            "word_pooling": "first_subword", "include_all_words": True,
            "max_length": 256, "batch_size": 16,
            "padding_side": "right",
            "chunking": "A whole-word chunks; no dropped words",
        },
        "scaler": {
            "type": "StandardScaler",
            "with_mean": True, "with_std": True,
            "fit_scope": "training portion of each CV fold",
        },
        "logistic_regression": {
            "C_grid": [0.1, 1.0, 3.0],
            "solver": "lbfgs", "penalty": "l2",
            "max_iter": 2000, "tol": 1e-4,
            "class_weight": None, "fit_intercept": True,
            "warm_start": False,
        },
        "cv": {
            "folds": 5, "selection": "mean fold micro entity F1",
            "tie_break": "first C in registered grid", "std_ddof": 1,
            "convergence_policy": "record warnings and n_iter_; stop if unconverged",
        },
        "seed": 42,
        "sklearn_version": version("scikit-learn"),
        "test_policy": "deferred until final settings are frozen",
    }

    F7_RUN_DIR.mkdir(parents=True, exist_ok=True)
    f7_plan_path = F7_RUN_DIR / "search_plan.json"

    if f7_plan_path.exists():
        assert json.loads(f7_plan_path.read_text(encoding="utf-8")) == f7_plan, (
            "A different F7 plan exists. Keep it and inspect the difference."
        )
    else:
        f7_plan_path.write_text(
            json.dumps(f7_plan, indent=2, allow_nan=False), encoding="utf-8"
        )

    print("Plan:", f7_plan_path)
    print("Logistic regression C grid:", f7_plan["logistic_regression"]["C_grid"])
    print("F7 search plan saved and verified.")

    # Member C notebook cell 111
    import torch
    from transformers import AutoModel
    from step3_alignment import load_tokenizer

    f7_encoder_ready = False
    assert torch.cuda.is_available(), "Connect a GPU runtime first."

    f7_spec = f7_plan["encoder"]
    f7_tokenizer, f7_tokenizer_record = load_tokenizer(
        "bert_base_cased", PROJECT_ROOT
    )
    assert f7_tokenizer_record["repo_id"] == f7_spec["source"]
    assert f7_tokenizer_record["revision"] == f7_spec["revision"]

    f7_encoder, f7_loading_info = AutoModel.from_pretrained(
        f7_spec["source"],
        revision=f7_spec["revision"],
        dtype=torch.float32,
        add_pooling_layer=False,
        output_loading_info=True,
        trust_remote_code=False,
    )

    for issue in ("missing_keys", "mismatched_keys", "error_msgs"):
        assert not f7_loading_info.get(issue), (
            issue, f7_loading_info.get(issue)
        )

    f7_encoder.requires_grad_(False)
    f7_encoder.eval()
    f7_encoder.to("cuda")

    assert f7_encoder.config.hidden_size == f7_spec["dimension"]
    assert not f7_encoder.training
    assert next(f7_encoder.parameters()).dtype == torch.float32

    f7_trainable_parameters = sum(
        p.numel() for p in f7_encoder.parameters() if p.requires_grad
    )
    assert f7_trainable_parameters == 0

    f7_encoder_ready = True
    print("Model device:", next(f7_encoder.parameters()).device)
    print("Feature dimension:", f7_encoder.config.hidden_size)
    print("Trainable parameters:", f7_trainable_parameters)
    print("Frozen pretrained BERT ready.")

    # Member C notebook cell 113
    import torch
    from step3_alignment import encode_sentence, validate_chunks

    assert f7_encoder_ready
    assert not f7_encoder.training
    assert not any(p.requires_grad for p in f7_encoder.parameters())

    F7_LABEL_NAMES = list(f7_plan["label_names"])
    f7_train_rows = roberta_train_rows
    f7_valid_rows = roberta_valid_rows
    f7_check_rows = f7_train_rows[:3]
    f7_check_chunks = []

    for index, row in enumerate(f7_check_rows):
        chunks, _ = encode_sentence(
            row, index, f7_tokenizer, F7_LABEL_NAMES,
            max_length=f7_spec["max_length"],
        )
        f7_check_chunks.extend(chunks)

    f7_check_audit = validate_chunks(
        f7_check_chunks, f7_check_rows, len(F7_LABEL_NAMES),
        max_length=f7_spec["max_length"],
    )
    assert f7_check_audit["gold_roundtrip_passed"]
    assert len(f7_check_chunks) <= f7_spec["batch_size"]

    f7_check_inputs = [
        {key: chunk[key] for key in f7_tokenizer.model_input_names
         if key in chunk}
        for chunk in f7_check_chunks
    ]
    f7_check_batch = f7_tokenizer.pad(
        f7_check_inputs, padding=True, return_tensors="pt"
    )
    f7_check_batch = {
        key: value.to("cuda") for key, value in f7_check_batch.items()
    }

    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        f7_check_hidden = f7_encoder(**f7_check_batch).last_hidden_state

    f7_check_vectors = []
    for index, chunk in enumerate(f7_check_chunks):
        words = chunk["word_ids"]
        positions = [
            pos for pos, word in enumerate(words)
            if word >= 0 and (pos == 0 or word != words[pos - 1])
        ]
        f7_check_vectors.append(f7_check_hidden[index, positions].cpu())

    f7_check_vectors = torch.cat(f7_check_vectors)
    f7_expected_words = sum(len(row["tokens"]) for row in f7_check_rows)

    assert tuple(f7_check_vectors.shape) == (f7_expected_words, 768)
    assert f7_check_vectors.dtype == torch.float32
    assert torch.isfinite(f7_check_vectors).all().item()

    print("Original words:", f7_expected_words)
    print("Feature shape:", tuple(f7_check_vectors.shape))
    print("F7 word alignment and feature checks passed.")

    # Member C notebook cell 115
    import numpy as np
    from step3_alignment import (
        encode_sentence, validate_chunks, records_sha256,
    )

    f7_alignment_ready = False
    f7_rows_by_split = {
        "train": f7_train_rows,
        "validation": f7_valid_rows,
    }
    f7_chunks = {}
    f7_offsets = {}
    f7_alignment_audits = {}

    for f7_split, f7_rows in f7_rows_by_split.items():
        chunks = []

        for index, row in enumerate(f7_rows):
            encoded, _ = encode_sentence(
                row, index, f7_tokenizer, F7_LABEL_NAMES,
                max_length=f7_spec["max_length"],
            )
            chunks.extend(encoded)

            if (index + 1) % 5000 == 0:
                print(f"{f7_split}: aligned {index + 1}/{len(f7_rows)} sentences")

        audit = validate_chunks(
            chunks, f7_rows, len(F7_LABEL_NAMES),
            max_length=f7_spec["max_length"],
        )

        offsets = np.zeros(len(f7_rows) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(
            [len(row["tokens"]) for row in f7_rows], dtype=np.int64
        )

        expected = f7_protocol["dataset"]["audit"]["splits"][f7_split]
        assert len(f7_rows) == expected["rows"]
        assert audit["original_words"] == expected["tokens"]
        assert offsets[-1] == audit["original_words"]
        assert audit["dropped_words"] == audit["duplicated_words"] == 0

        f7_chunks[f7_split] = chunks
        f7_offsets[f7_split] = offsets
        f7_alignment_audits[f7_split] = {
            **audit,
            "sentences": len(f7_rows),
            "chunks": len(chunks),
            "chunks_sha256": records_sha256(chunks),
        }

        print(
            f"{f7_split}: {len(f7_rows)} sentences, "
            f"{audit['original_words']} words, {len(chunks)} chunks"
        )

    f7_alignment_ready = True
    print("F7 full alignment checks passed.")

    # Member C notebook cell 117
    import time
    import numpy as np
    import torch
    from pathlib import Path

    def f7_write_feature_arrays(split, folder):
        assert split in ("train", "validation")
        assert f7_alignment_ready and f7_encoder_ready
        assert not f7_encoder.training
        assert not any(p.requires_grad for p in f7_encoder.parameters())

        parameter = next(f7_encoder.parameters())
        assert parameter.device.type == "cuda"
        assert parameter.dtype == torch.float32

        folder = Path(folder)
        assert folder.is_dir() and not any(folder.iterdir()), (
            "Use a new empty staging directory."
        )

        started = time.perf_counter()
        chunks = f7_chunks[split]
        offsets = f7_offsets[split]
        total = int(offsets[-1])
        dimension = f7_spec["dimension"]
        batch_size = f7_spec["batch_size"]

        features = np.lib.format.open_memmap(
            folder / "features.npy", mode="w+",
            dtype=np.float32, shape=(total, dimension),
        )
        seen = np.zeros(total, dtype=bool)

        try:
            for start in range(0, len(chunks), batch_size):
                part = chunks[start:start + batch_size]
                inputs = [
                    {key: chunk[key] for key in f7_tokenizer.model_input_names
                     if key in chunk}
                    for chunk in part
                ]
                batch = f7_tokenizer.pad(
                    inputs, padding=True, return_tensors="pt"
                )
                batch = {key: value.to("cuda") for key, value in batch.items()}

                batch_rows, positions, targets = [], [], []
                for index, chunk in enumerate(part):
                    previous = -1
                    for position, word in enumerate(chunk["word_ids"]):
                        if word >= 0 and word != previous:
                            batch_rows.append(index)
                            positions.append(position)
                            targets.append(
                                int(offsets[chunk["sentence_index"]]) + word
                            )
                        previous = word

                targets = np.asarray(targets, dtype=np.int64)
                assert len(np.unique(targets)) == len(targets)
                assert np.all((targets >= 0) & (targets < total))
                assert not seen[targets].any()

                with torch.inference_mode(), torch.autocast("cuda", enabled=False):
                    hidden = f7_encoder(**batch).last_hidden_state
                    values = hidden[batch_rows, positions].cpu().numpy()

                assert values.shape == (len(targets), dimension)
                assert values.dtype == np.float32
                assert np.isfinite(values).all()

                features[targets] = values
                seen[targets] = True

                done = min(start + batch_size, len(chunks))
                if start == 0 or done % (batch_size * 100) == 0 or done == len(chunks):
                    print(f"{split}: {done}/{len(chunks)} chunks")

            assert seen.all(), "Some original words have no feature."
        finally:
            features.flush()
            del features

        labels = np.fromiter(
            (tag for row in f7_rows_by_split[split] for tag in row["ner_tags"]),
            dtype=np.int64, count=total,
        )
        np.save(folder / "labels.npy", labels)
        np.save(folder / "offsets.npy", offsets)

        return {"extraction_and_write_seconds": time.perf_counter() - started}

    print("F7 feature extraction function ready.")

    # Member C notebook cell 119
    import json
    from importlib.metadata import version
    from step1_data import file_sha256

    def f7_cache_descriptor(split):
        assert split in ("train", "validation")
        source_hash = file_sha256(encode_sentence.__code__.co_filename)
        assert source_hash == (
            f7_protocol["public_source_sha256"]["step3_alignment.py"]
        )
        return {
            "schema": "f7-features-v1",
            "split": split,
            "protocol_sha256": f7_plan["protocol_sha256"],
            "encoder": dict(f7_plan["encoder"]),
            "tokenizer_sha256": fingerprint(f7_tokenizer_record),
            "data_sha256": f7_plan["data_sha256"][split],
            "chunks_sha256": f7_alignment_audits[split]["chunks_sha256"],
            "alignment_source_sha256": source_hash,
            "label_names": list(F7_LABEL_NAMES),
            "sentences": len(f7_rows_by_split[split]),
            "words": int(f7_offsets[split][-1]),
            "runtime": {
                name: version(name)
                for name in ("torch", "transformers", "tokenizers", "numpy")
            },
        }

    def f7_load_feature_cache(split, folder):
        folder = Path(folder)
        manifest = json.loads(
            (folder / "manifest.json").read_text(encoding="utf-8")
        )
        descriptor = f7_cache_descriptor(split)
        assert manifest["complete"] is True
        assert manifest["descriptor"] == descriptor, (
            "Cache configuration differs. Keep the existing files."
        )

        total = descriptor["words"]
        expected = {
            "features": ((total, descriptor["encoder"]["dimension"]), "float32"),
            "labels": ((total,), "int64"),
            "offsets": ((descriptor["sentences"] + 1,), "int64"),
        }
        assert set(manifest["files"]) == {
            f"{name}.npy" for name in expected
        }

        arrays = {}
        for name, (shape, dtype) in expected.items():
            path = folder / f"{name}.npy"
            info = manifest["files"][path.name]
            assert file_sha256(path) == info["sha256"], path.name
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            assert array.shape == shape and str(array.dtype) == dtype
            assert info["shape"] == list(shape) and info["dtype"] == dtype
            arrays[name] = array

        current_labels = np.fromiter(
            (tag for row in f7_rows_by_split[split] for tag in row["ner_tags"]),
            dtype=np.int64,
        )
        assert np.array_equal(arrays["labels"], current_labels)
        assert np.array_equal(arrays["offsets"], f7_offsets[split])

        return arrays, manifest

    print("F7 cache validation functions ready.")

    # Member C notebook cell 121
    import json
    import tempfile
    import numpy as np
    from pathlib import Path
    from step1_data import file_sha256

    def f7_get_feature_cache(split):
        assert split in ("train", "validation")
        descriptor = f7_cache_descriptor(split)

        cache_root = F7_RUN_DIR / "feature_cache"
        cache_root.mkdir(parents=True, exist_ok=True)
        destination = cache_root / split

        if destination.exists():
            result = f7_load_feature_cache(split, destination)
            print(f"Reused verified {split} cache:", destination)
            return result

        staging = Path(tempfile.mkdtemp(
            prefix=f".{split}_", dir=str(cache_root)
        ))
        print("Extracting into:", staging)
        metrics = f7_write_feature_arrays(split, staging)

        files = {}
        for name in ("features", "labels", "offsets"):
            path = staging / f"{name}.npy"
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            files[path.name] = {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": file_sha256(path),
            }
            del array

        manifest = {
            "complete": True,
            "descriptor": descriptor,
            "files": files,
            "metrics": metrics,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False),
            encoding="utf-8",
        )

        checked_arrays, checked_manifest = f7_load_feature_cache(split, staging)
        del checked_arrays, checked_manifest

        assert not destination.exists(), "Destination appeared; keep both folders."
        staging.rename(destination)

        result = f7_load_feature_cache(split, destination)
        print("Feature cache saved and verified:", destination)
        return result

    f7_train_cache_ready = False
    f7_train_cache, f7_train_cache_manifest = f7_get_feature_cache("train")
    f7_train_cache_ready = True

    print("Training features:", f7_train_cache["features"].shape)
    print("Training labels:", f7_train_cache["labels"].shape)
    print("F7 training feature cache ready.")

    # Member C notebook cell 123
    assert f7_train_cache_ready, "Finish F7-08 first."

    f7_valid_cache_ready = False
    f7_valid_cache, f7_valid_cache_manifest = f7_get_feature_cache("validation")
    f7_valid_cache_ready = True

    print("Validation features:", f7_valid_cache["features"].shape)
    print("Validation labels:", f7_valid_cache["labels"].shape)
    print("F7 validation feature cache ready.")

    # Member C notebook cell 125
    import json
    import os
    import numpy as np
    from importlib.metadata import version
    from experiment_protocol import fingerprint, verify_fold_plan
    from step1_data import write_json

    f7_cv_ready = False
    assert f7_train_cache_ready and f7_valid_cache_ready
    assert version("scikit-learn") == f7_plan["sklearn_version"]

    f7_cv_plan = json.loads(
        (Path(PROJECT_ROOT) / "config/ner-experiment-v1/train_5fold.json")
        .read_text(encoding="utf-8")
    )
    assert fingerprint(f7_cv_plan) == f7_plan["fold_plan_sha256"]
    f7_cv_audit = verify_fold_plan(f7_cv_plan, f7_train_rows)
    assert f7_cv_audit["n_splits"] == 5

    def f7_word_indices(sentence_indices):
        offsets = f7_train_cache["offsets"]
        return np.concatenate([
            np.arange(offsets[index], offsets[index + 1], dtype=np.int64)
            for index in sentence_indices
        ])

    f7_fold_words = {}
    f7_total_words = len(f7_train_cache["labels"])

    for fold in f7_cv_plan["folds"]:
        indices = {
            "train": f7_word_indices(fold["train_indices"]),
            "validation": f7_word_indices(fold["validation_indices"]),
        }
        combined = np.concatenate([indices["train"], indices["validation"]])
        assert np.array_equal(np.sort(combined), np.arange(f7_total_words))
        f7_fold_words[fold["fold"]] = indices
        print(
            f"Fold {fold['fold'] + 1}: "
            f"{len(indices['train'])} fit words, "
            f"{len(indices['validation'])} held-out words"
        )

    F7_CV_THREADS = min(4, os.cpu_count() or 1)
    f7_cv_context = {
        "schema": "f7-cv-v1",
        "search_plan_sha256": fingerprint(f7_plan),
        "train_cache_descriptor": f7_train_cache_manifest["descriptor"],
        "train_cache_files": f7_train_cache_manifest["files"],
        "fold_plan_sha256": fingerprint(f7_cv_plan),
        "blas_threads": F7_CV_THREADS,
        "versions": {
            name: version(name)
            for name in ("scikit-learn", "scipy", "joblib", "threadpoolctl")
        },
    }
    F7_CV_SHA256 = fingerprint(f7_cv_context)
    F7_CV_DIR = F7_RUN_DIR / "cv_results"
    F7_CV_DIR.mkdir(parents=True, exist_ok=True)
    f7_context_path = F7_CV_DIR / "cv_context.json"

    if f7_context_path.exists():
        assert json.loads(f7_context_path.read_text()) == f7_cv_context
    else:
        write_json(f7_context_path, f7_cv_context)

    f7_cv_ready = True
    print("F7 fixed-fold CV setup ready.")

    # Member C notebook cell 127
    import json
    import time
    import warnings
    import numpy as np
    import metrics as f7_metrics

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    from step1_data import file_sha256, write_json

    assert f7_cv_ready, "Run F7-10 first."
    assert file_sha256(f7_metrics.__file__) == (
        f7_protocol["public_source_sha256"]["metrics.py"]
    )

    def f7_run_cv_fold(C, fold_id):
        C, fold_id = float(C), int(fold_id)
        assert f7_cv_ready
        assert C in f7_plan["logistic_regression"]["C_grid"]
        assert fold_id in range(5)

        identity = {
            "schema": "f7-fold-v1",
            "cv_sha256": F7_CV_SHA256,
            "C": C,
            "fold": fold_id,
        }
        output = F7_CV_DIR / f"C_{C:g}_fold{fold_id}.json"
        failed_path = output.with_suffix(".failed.json")

        if output.exists():
            result = json.loads(output.read_text(encoding="utf-8"))
            assert result["identity"] == identity
            assert result["complete"] is True and result["converged"] is True
            score = result["metrics"]["overall"]["f1"]
            assert np.isfinite(score) and 0 <= score <= 1
            print(f"Reused C={C:g}, fold {fold_id + 1}: F1={score:.6f}")
            return result

        if failed_path.exists():
            failed = json.loads(failed_path.read_text(encoding="utf-8"))
            assert failed["identity"] == identity
            raise RuntimeError("A failed fit is recorded. Inspect it before retrying.")

        fold = f7_cv_plan["folds"][fold_id]
        indices = f7_fold_words[fold_id]
        X = f7_train_cache["features"]
        y = f7_train_cache["labels"]

        scaler = StandardScaler(
            with_mean=f7_plan["scaler"]["with_mean"],
            with_std=f7_plan["scaler"]["with_std"],
        )
        parameters = {
            key: value
            for key, value in f7_plan["logistic_regression"].items()
            if key != "C_grid"
        }
        classifier = LogisticRegression(C=C, **parameters)
        pipeline = make_pipeline(scaler, classifier)

        print(f"Starting C={C:g}, fold {fold_id + 1}/5")
        started = time.perf_counter()
        with threadpool_limits(limits=F7_CV_THREADS):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                pipeline.fit(X[indices["train"]], y[indices["train"]])

        fit_seconds = time.perf_counter() - started
        converged = bool(
            not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            and np.isfinite(classifier.coef_).all()
            and np.isfinite(classifier.intercept_).all()
        )
        result = {
            "identity": identity,
            "complete": False,
            "converged": converged,
            "n_iter": classifier.n_iter_.tolist(),
            "classifier_params": classifier.get_params(),
            "scaler_params": scaler.get_params(),
            "fit_words": len(indices["train"]),
            "held_out_words": len(indices["validation"]),
            "pipeline_fit_seconds": fit_seconds,
            "warnings": [
                {"category": w.category.__name__, "message": str(w.message)}
                for w in caught
            ],
        }

        if not converged:
            write_json(failed_path, result)
            raise RuntimeError(
                f"Fit did not converge. Diagnostics saved: {failed_path}"
            )

        started = time.perf_counter()
        with threadpool_limits(limits=F7_CV_THREADS):
            predictions = pipeline.predict(X[indices["validation"]])
        result["pipeline_predict_seconds"] = time.perf_counter() - started

        rows = [f7_train_rows[i] for i in fold["validation_indices"]]
        lengths = [len(row["tokens"]) for row in rows]
        assert sum(lengths) == len(predictions) == len(indices["validation"])

        sentences = np.split(predictions, np.cumsum(lengths)[:-1])
        gold = [
            [F7_LABEL_NAMES[int(tag)] for tag in row["ner_tags"]]
            for row in rows
        ]
        predicted = [
            [F7_LABEL_NAMES[int(tag)] for tag in sentence]
            for sentence in sentences
        ]
        result["metrics"] = f7_metrics.evaluate_ner(gold, predicted)
        score = result["metrics"]["overall"]["f1"]
        assert np.isfinite(score) and 0 <= score <= 1

        result["complete"] = True
        write_json(output, result)
        print(f"C={C:g}, fold {fold_id + 1}: F1={score:.6f}")
        print("Iterations:", result["n_iter"])
        print("Saved:", output)
        return result

    f7_first_cv_record = f7_run_cv_fold(0.1, 0)
    print("F7 first CV fold completed.")

    # Member C notebook cell 129
    import pandas as pd

    assert f7_cv_ready
    f7_cv_complete = False
    f7_cv_records = []

    for C in f7_plan["logistic_regression"]["C_grid"]:
        for fold in f7_cv_plan["folds"]:
            record = f7_run_cv_fold(C, fold["fold"])
            f7_cv_records.append(record)

    assert len(f7_cv_records) == 15
    assert all(
        record["complete"] is True and record["converged"] is True
        for record in f7_cv_records
    )

    f7_cv_fold_table = pd.DataFrame([
        {
            "C": record["identity"]["C"],
            "fold": record["identity"]["fold"] + 1,
            "entity_f1": record["metrics"]["overall"]["f1"],
            "iterations": max(record["n_iter"]),
            "fit_seconds": record["pipeline_fit_seconds"],
        }
        for record in f7_cv_records
    ])

    f7_cv_fold_table.to_csv(
        F7_CV_DIR / "fold_scores.csv", index=False
    )

    f7_cv_complete = True
    print(f7_cv_fold_table.to_string(index=False))
    print("F7 all 15 CV fits completed.")

    # Member C notebook cell 131
    import json
    import numpy as np
    import pandas as pd
    from statistics import mean, stdev
    from step1_data import write_json

    f7_selection_ready = False
    assert f7_cv_ready
    assert fingerprint(f7_plan) == f7_cv_context["search_plan_sha256"]

    f7_summary_rows = []
    f7_scores_by_C = {}

    for C in f7_plan["logistic_regression"]["C_grid"]:
        scores = []

        for fold_id in range(5):
            path = F7_CV_DIR / f"C_{C:g}_fold{fold_id}.json"
            record = json.loads(path.read_text(encoding="utf-8"))

            assert record["identity"] == {
                "schema": "f7-fold-v1",
                "cv_sha256": F7_CV_SHA256,
                "C": float(C),
                "fold": fold_id,
            }
            assert record["complete"] is True
            assert record["converged"] is True

            score = float(record["metrics"]["overall"]["f1"])
            assert np.isfinite(score) and 0 <= score <= 1
            scores.append(score)

        f7_scores_by_C[float(C)] = scores
        f7_summary_rows.append({
            "C": float(C),
            "cv_mean_f1": mean(scores),
            "cv_std_f1": stdev(scores),
        })

    f7_best_cv = max(f7_summary_rows, key=lambda row: row["cv_mean_f1"])

    f7_selected_config = {
        "schema": "f7-selected-v1",
        **f7_best_cv,
        "cv_sha256": F7_CV_SHA256,
        "search_plan_sha256": fingerprint(f7_plan),
        "n_folds": 5,
        "std_ddof": 1,
        "fold_ids": list(range(5)),
        "fold_f1s": f7_scores_by_C[f7_best_cv["C"]],
        "selection_frozen": True,
    }

    f7_selected_path = F7_RUN_DIR / "selected_config.json"
    if f7_selected_path.exists():
        assert json.loads(
            f7_selected_path.read_text(encoding="utf-8")
        ) == f7_selected_config, "A different selection exists. Keep it."
    else:
        write_json(f7_selected_path, f7_selected_config)

    f7_cv_summary = pd.DataFrame(f7_summary_rows)
    f7_cv_summary.to_csv(F7_RUN_DIR / "cv_summary.csv", index=False)

    f7_selection_ready = True
    print(f7_cv_summary.to_string(index=False))
    print("Selected C:", f7_selected_config["C"])
    print(
        f"Training CV F1 (%): {f7_best_cv['cv_mean_f1'] * 100:.2f}"
        f" ± {f7_best_cv['cv_std_f1'] * 100:.2f} (sample SD, 5 folds)"
    )
    print("F7 C selection saved.")

    # Member C notebook cell 133
    import json
    import time
    import warnings
    import tempfile
    import joblib
    import numpy as np

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    from step1_data import write_json, file_sha256

    f7_full_model_ready = False
    f7_selected_config = json.loads(
        (F7_RUN_DIR / "selected_config.json").read_text(encoding="utf-8")
    )
    assert f7_selected_config["selection_frozen"] is True
    assert f7_selected_config["cv_sha256"] == F7_CV_SHA256
    assert f7_selected_config["search_plan_sha256"] == fingerprint(f7_plan)

    f7_lr_params = {
        key: value for key, value in f7_plan["logistic_regression"].items()
        if key != "C_grid"
    }
    f7_lr_params["C"] = f7_selected_config["C"]
    f7_scaler_params = {
        key: f7_plan["scaler"][key] for key in ("with_mean", "with_std")
    }
    f7_fit_identity = {
        "schema": "f7-final-fit-v1",
        "cv_sha256": F7_CV_SHA256,
        "selection_sha256": fingerprint(f7_selected_config),
        "classifier_params": f7_lr_params,
        "scaler_params": f7_scaler_params,
    }
    F7_MODEL_DIR = F7_RUN_DIR / "final_model"

    if not F7_MODEL_DIR.exists():
        f7_staging = Path(tempfile.mkdtemp(
            prefix=".final_model_", dir=str(F7_RUN_DIR)
        ))
        f7_pipeline = make_pipeline(
            StandardScaler(**f7_scaler_params),
            LogisticRegression(**f7_lr_params),
        )

        print("Fitting the selected pipeline on all training words...")
        started = time.perf_counter()
        with threadpool_limits(limits=F7_CV_THREADS):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                f7_pipeline.fit(
                    f7_train_cache["features"], f7_train_cache["labels"]
                )

        f7_classifier = f7_pipeline.named_steps["logisticregression"]
        converged = bool(
            not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            and np.isfinite(f7_classifier.coef_).all()
            and np.isfinite(f7_classifier.intercept_).all()
        )
        f7_fit_record = {
            "identity": f7_fit_identity,
            "complete": False,
            "converged": converged,
            "training_sentences": len(f7_train_rows),
            "training_words": len(f7_train_cache["labels"]),
            "n_iter": f7_classifier.n_iter_.tolist(),
            "pipeline_fit_seconds": time.perf_counter() - started,
            "warnings": [
                {"category": w.category.__name__, "message": str(w.message)}
                for w in caught
            ],
        }

        if not converged:
            write_json(f7_staging / "failed_fit.json", f7_fit_record)
            raise RuntimeError(f"Fit did not converge. Diagnostics: {f7_staging}")

        joblib.dump(f7_pipeline, f7_staging / "pipeline.joblib", compress=3)
        f7_fit_record["pipeline_sha256"] = file_sha256(
            f7_staging / "pipeline.joblib"
        )
        f7_fit_record["complete"] = True
        write_json(f7_staging / "fit_record.json", f7_fit_record)

        assert not F7_MODEL_DIR.exists()
        f7_staging.rename(F7_MODEL_DIR)

    f7_fit_record = json.loads(
        (F7_MODEL_DIR / "fit_record.json").read_text(encoding="utf-8")
    )
    assert f7_fit_record["identity"] == f7_fit_identity
    assert f7_fit_record["complete"] is True
    assert f7_fit_record["converged"] is True
    assert file_sha256(F7_MODEL_DIR / "pipeline.joblib") == (
        f7_fit_record["pipeline_sha256"]
    )

    f7_pipeline = joblib.load(F7_MODEL_DIR / "pipeline.joblib")
    assert f7_pipeline.named_steps["logisticregression"].C == (
        f7_selected_config["C"]
    )
    assert f7_pipeline.n_features_in_ == f7_spec["dimension"]
    assert int(f7_pipeline.named_steps["standardscaler"].n_samples_seen_) == (
        len(f7_train_cache["labels"])
    )

    f7_full_model_ready = True
    print("Selected C:", f7_selected_config["C"])
    print("Training words:", f7_fit_record["training_words"])
    print("Iterations:", f7_fit_record["n_iter"])
    print("Saved classifier:", F7_MODEL_DIR)
    print("F7 full-training classifier ready.")

    # Member C notebook cell 135
    import time
    import joblib
    import numpy as np
    import pandas as pd
    from data import decoded_gold
    from prediction_io import write_predictions, load_predictions
    from step1_data import write_json, file_sha256

    f7_validation_ready = False
    assert f7_full_model_ready and f7_valid_cache_ready
    assert file_sha256(F7_MODEL_DIR / "pipeline.joblib") == (
        f7_fit_record["pipeline_sha256"]
    )

    f7_pipeline = joblib.load(F7_MODEL_DIR / "pipeline.joblib")

    started = time.perf_counter()
    with threadpool_limits(limits=F7_CV_THREADS):
        f7_validation_pred_ids = f7_pipeline.predict(
            f7_valid_cache["features"]
        )
    f7_validation_predict_seconds = time.perf_counter() - started

    assert f7_validation_pred_ids.shape == f7_valid_cache["labels"].shape
    assert np.issubdtype(f7_validation_pred_ids.dtype, np.integer)
    assert np.all(
        (f7_validation_pred_ids >= 0)
        & (f7_validation_pred_ids < len(F7_LABEL_NAMES))
    )

    f7_prediction_sentences = np.split(
        f7_validation_pred_ids, f7_valid_cache["offsets"][1:-1]
    )
    f7_raw_tags = [
        [F7_LABEL_NAMES[int(tag)] for tag in sentence]
        for sentence in f7_prediction_sentences
    ]
    f7_gold_tags = decoded_gold(f7_valid_rows, F7_LABEL_NAMES)
    f7_validation_metrics = f7_metrics.evaluate_ner(f7_gold_tags, f7_raw_tags)

    f7_system_name = (
        f"{F7_RUN_DIR.name}_C{f7_selected_config['C']:g}"
    ).replace(".", "p")
    f7_prediction_dir = Path(PROJECT_ROOT) / "results" / "predictions"
    f7_prediction_path = (
        f7_prediction_dir / f"{f7_system_name}_validation.jsonl"
    )

    if not (
        f7_prediction_path.exists()
        or f7_prediction_path.with_suffix(".meta.json").exists()
    ):
        write_predictions(
            f7_prediction_dir, f7_system_name, "validation",
            f7_valid_rows, f7_raw_tags, F7_LABEL_NAMES,
            f7_plan["protocol_sha256"],
        )

    f7_prediction_records, f7_prediction_meta = load_predictions(
        f7_prediction_path, f7_valid_rows, F7_LABEL_NAMES
    )
    assert f7_prediction_meta["system"] == f7_system_name
    assert f7_prediction_meta["split"] == "validation"
    assert f7_prediction_meta["protocol_sha256"] == f7_plan["protocol_sha256"]
    assert [
        row["raw_pred_tags"] for row in f7_prediction_records
    ] == f7_raw_tags

    write_json(F7_RUN_DIR / "validation_metrics.json", f7_validation_metrics)
    f7_validation_table = pd.DataFrame([
        {"scope": "overall", **f7_validation_metrics["overall"]},
        *[
            {"scope": kind, **scores}
            for kind, scores in f7_validation_metrics["per_type"].items()
        ],
    ])[["scope", "precision", "recall", "f1", "support"]]
    f7_validation_table.to_csv(
        F7_RUN_DIR / "validation_scores.csv", index=False
    )

    f7_validation_ready = True
    print("Validation sentences:", len(f7_valid_rows))
    print(f7_validation_table.to_string(index=False))
    print("Prediction file:", f7_prediction_path)
    print("F7 validation metrics and predictions saved.")

    # Member C notebook cell 137
    import json
    import math
    import time
    import joblib
    import numpy as np
    from importlib.metadata import version
    from prediction_io import load_predictions
    from step1_data import file_sha256, write_json

    f7_reload_verified = False

    f7_saved_records, f7_saved_meta = load_predictions(
        f7_prediction_path, f7_valid_rows, F7_LABEL_NAMES
    )
    assert f7_saved_meta["system"] == f7_system_name
    assert f7_saved_meta["split"] == "validation"
    assert f7_saved_meta["protocol_sha256"] == f7_plan["protocol_sha256"]

    f7_saved_metrics = json.loads(
        (F7_RUN_DIR / "validation_metrics.json").read_text(encoding="utf-8")
    )
    f7_saved_fit = json.loads(
        (F7_MODEL_DIR / "fit_record.json").read_text(encoding="utf-8")
    )
    assert f7_saved_fit["complete"] is True
    assert f7_saved_fit["converged"] is True
    assert f7_saved_fit["identity"]["selection_sha256"] == (
        fingerprint(f7_selected_config)
    )
    assert file_sha256(F7_MODEL_DIR / "pipeline.joblib") == (
        f7_saved_fit["pipeline_sha256"]
    )

    f7_reloaded_pipeline = joblib.load(F7_MODEL_DIR / "pipeline.joblib")
    started = time.perf_counter()
    with threadpool_limits(limits=F7_CV_THREADS):
        f7_reloaded_ids = f7_reloaded_pipeline.predict(
            f7_valid_cache["features"]
        )
    f7_reload_predict_seconds = time.perf_counter() - started

    f7_label2id = {tag: index for index, tag in enumerate(F7_LABEL_NAMES)}
    f7_saved_ids = np.asarray([
        f7_label2id[tag]
        for row in f7_saved_records
        for tag in row["raw_pred_tags"]
    ], dtype=np.int64)

    f7_raw_identical = bool(np.array_equal(f7_reloaded_ids, f7_saved_ids))
    f7_reloaded_tags = [
        [F7_LABEL_NAMES[int(tag)] for tag in sentence]
        for sentence in np.split(
            f7_reloaded_ids, f7_valid_cache["offsets"][1:-1]
        )
    ]
    f7_reloaded_metrics = f7_metrics.evaluate_ner(
        [row["gold_tags"] for row in f7_saved_records],
        f7_reloaded_tags,
    )
    f7_expected_f1 = float(f7_saved_metrics["overall"]["f1"])
    f7_reloaded_f1 = float(f7_reloaded_metrics["overall"]["f1"])

    f7_verification = {
        "schema": "f7-reload-verification-v1",
        "expected_validation_f1": f7_expected_f1,
        "reloaded_validation_f1": f7_reloaded_f1,
        "raw_predictions_identical": f7_raw_identical,
        "matches": bool(f7_raw_identical and math.isclose(
            f7_expected_f1, f7_reloaded_f1, rel_tol=0, abs_tol=1e-12
        )),
        "absolute_tolerance": 1e-12,
        "protocol_sha256": f7_plan["protocol_sha256"],
        "selection_sha256": fingerprint(f7_selected_config),
        "pipeline_sha256": f7_saved_fit["pipeline_sha256"],
        "prediction_sha256": f7_saved_meta["sha256"],
        "validation_cache_descriptor_sha256": fingerprint(
            f7_valid_cache_manifest["descriptor"]
        ),
        "validation_cache_files": f7_valid_cache_manifest["files"],
        "runtime": {
            name: version(name)
            for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
        },
        "scope": "Saved classifier on cached development BERT features",
        "fresh_environment_tested": False,
        "raw_text_features_recomputed": False,
    }

    if not f7_verification["matches"]:
        write_json(F7_RUN_DIR / "reload_verification_failed.json", f7_verification)
        raise AssertionError("Reloaded predictions differ. Inspect the saved check.")

    f7_verification_path = F7_RUN_DIR / "reload_verification.json"
    if f7_verification_path.exists():
        previous = json.loads(f7_verification_path.read_text(encoding="utf-8"))
        assert all(previous[key] == value for key, value in f7_verification.items())
    else:
        write_json(f7_verification_path, {
            **f7_verification,
            "timing": {
                "validation_predict_seconds": f7_validation_predict_seconds,
                "reload_predict_seconds": f7_reload_predict_seconds,
            },
        })

    f7_reload_verified = True
    print("Recorded F1:", f7_expected_f1)
    print("Reloaded F1:", f7_reloaded_f1)
    print("Raw predictions identical:", f7_raw_identical)
    print("F1 reproduction check passed:", f7_verification["matches"])
    print("F7 reload verification saved.")


if __name__ == "__main__":
    main()
