#!/usr/bin/env python3
"""Evaluate the released PTCM checkpoints on the three Table II tasks."""

import argparse
from itertools import islice
import json
from pathlib import Path

import numpy as np

from evaluation.metrics import BoundaryScores, CitationMetrics, citation_spans, factor_metrics
from evaluation.windows import build_window_inputs, plan_windows, special_layout, validate_tokenizer_layout

BACKBONE = "Qwen/Qwen3.5-4B-Base"
SECTIONS = ("header", "fact", "reason", "decision")
FACTOR_NAMES = (
    "confession", "self_surrender", "forgiveness", "repentance", "repeat_offense",
    "serious_circumstance", "major_role", "minor_role", "probation_applicable",
)
VARIANTS = (
    "a-direct", "a-prelearned",
    "b-direct", "b-prelearned",
    "c-direct", "c-prelearned",
)
TEST_DOCUMENTS = 4194


def batches(rows, size):
    remaining = iter(rows)
    while batch := list(islice(remaining, size)):
        yield batch


def report_progress(documents):
    for index, doc in enumerate(documents, 1):
        if index % 250 == 0:
            print(f"Reading document {index:,}/{len(documents):,}", flush=True)
        yield doc


def segmentation_windows(documents, tokenizer):
    for doc in documents:
        parts = [doc["text"][name] for name in SECTIONS]
        scores = BoundaryScores(list(map(len, parts)))
        tokens = tokenizer(
            "".join(parts), max_length=768, stride=256, padding="max_length", truncation=True,
            return_overflowing_tokens=True, return_offsets_mapping=True,
        )
        windows = list(zip(tokens["input_ids"], tokens["attention_mask"], tokens["offset_mapping"]))
        for index, (ids, masks, offsets) in enumerate(windows):
            yield ids, masks, offsets, scores, index + 1 == len(windows)


def segmentation_metrics(documents, tokenizer, predict):
    errors = []
    for batch in batches(segmentation_windows(documents, tokenizer), 2):
        ids, masks, offsets, accumulators, final = zip(*batch)
        logits = predict(ids, masks)
        for window_logits, spans, attention, accumulator, last in zip(logits, offsets, masks, accumulators, final):
            accumulator.update(window_logits, spans, attention)
            if last:
                errors.extend(accumulator.errors())
    errors = np.asarray(errors)
    return {
        "doc_boundary_abs_error_mean": float(errors.mean()),
        "doc_boundary_hit_at_32": float((errors <= 32).mean()),
    }


def citation_metrics(documents, tokenizer, predict):
    validate_tokenizer_layout(tokenizer)
    capacity = 768 - tokenizer.num_special_tokens_to_add(pair=False)
    metric = CitationMetrics()
    for doc in documents:
        reason = doc["text"]["reason"]
        encoded = tokenizer(
            reason, add_special_tokens=False, truncation=False, padding=False, return_offsets_mapping=True,
        )
        ids = encoded["input_ids"]
        windows, owners = plan_windows(len(ids), capacity, 256)
        labels = []
        for index, (start, end) in enumerate(windows):
            window = build_window_inputs(tokenizer, ids[start:end])
            positions, size = special_layout(tokenizer, end - start)
            if len(window) != size:
                raise ValueError("Unexpected tokenizer special-token layout")
            scores = predict([window], [[1] * size])[0]
            labels.extend(int(scores[pos].argmax()) for offset, pos in enumerate(positions, start)
                          if owners[offset] == index)
        if len(labels) != len(ids):
            raise RuntimeError("Every document token must receive exactly one BIO label")
        prediction = citation_spans(labels, encoded["offset_mapping"])
        reference = {(span["type"], span["start"], span["end"]) for span in doc["phase2"]["task2_citation"]["spans"]}
        metric.update(prediction, reference)
    return metric.result()


def judgment_metrics(documents, tokenizer, predict_factors):
    predicted, reference = [], []
    for batch in batches(documents, 2):
        tokens = tokenizer(
            [doc["text"]["reason"] for doc in batch], max_length=384, padding="max_length", truncation=True,
        )
        predicted.extend(predict_factors(tokens["input_ids"], tokens["attention_mask"]))
        reference.extend([doc["phase2"]["task3_factors"][name] for name in FACTOR_NAMES] for doc in batch)
    return factor_metrics(np.asarray(predicted, dtype=bool), np.asarray(reference, dtype=bool))


def evaluate(args):
    import torch
    from transformers import AutoTokenizer
    from evaluation.inference import PTCMInference, load_decoder

    paths = sorted(args.test_dir.glob("*.json"))
    if not paths or (args.limit is None and len(paths) != TEST_DOCUMENTS):
        raise ValueError(f"Expected {TEST_DOCUMENTS:,} test documents, found {len(paths):,}")

    files = paths[:args.limit]
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    if any(not all(doc["text"][section] for section in SECTIONS) for doc in documents):
        raise ValueError("Missing section text in the test documents")
    tokenizer = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for character offsets")
    if str(args.device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    decoder = load_decoder(args.backbone, args.device)
    results = {}
    variants = VARIANTS if args.variant == "all" else (args.variant,)
    for variant in variants:
        print(f"Evaluating {variant} on {len(documents):,} documents", flush=True)
        checkpoint = args.weights_dir / f"ptcm-{variant}.safetensors"
        model = PTCMInference.from_checkpoint(decoder, checkpoint, variant, args.device)

        def predict(ids, masks, threshold=False):
            with torch.inference_mode():
                logits = model(torch.tensor(ids, dtype=torch.long, device=args.device),
                               torch.tensor(masks, dtype=torch.long, device=args.device)).float()
                return (torch.sigmoid(logits) >= 0.5 if threshold else logits).cpu().numpy()

        inputs = report_progress(documents)
        if variant.startswith("a-"):
            metrics = segmentation_metrics(inputs, tokenizer, predict)
        elif variant.startswith("b-"):
            metrics = citation_metrics(inputs, tokenizer, predict)
        else:
            metrics = judgment_metrics(inputs, tokenizer, lambda ids, masks: predict(ids, masks, threshold=True))
        report = dict(documents=len(documents), **metrics)
        results[variant] = report
        print(json.dumps({variant: report}, indent=2), flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        del model
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("all", *VARIANTS), default="all")
    parser.add_argument("--backbone", default=BACKBONE, help="Hugging Face repository or local backbone path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, help="Process a small prefix for a smoke test")
    parser.add_argument("--output", type=Path, help="Write metrics to a JSON file")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
