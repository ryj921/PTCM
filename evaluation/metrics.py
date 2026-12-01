"""Character-level decoding and document-level evaluation metrics."""

import numpy as np


def constrained_decode_boundaries(scores: np.ndarray, min_seg: int = 1) -> list[int]:
    """Find b1,b2,b3 maximizing a monotonic four-section segmentation.

    score = sum header scores [0,b1) + fact [b1,b2) + reason [b2,b3) + decision [b3,N)
    O(N) DP with a minimum segment length.
    """
    n = int(scores.shape[0])
    if n <= 3:
        return [max(0, n // 4), max(0, n // 2), max(0, 3 * n // 4)]
    min_seg = max(1, int(min_seg))
    if n < 4 * min_seg:
        min_seg = 1
    prefix = np.zeros((n + 1, 4), dtype=np.float64)
    prefix[1:] = np.cumsum(scores.astype(np.float64), axis=0)

    best_a_val = -1e100
    best_a_b1 = min_seg
    best_b_val = -1e100
    best_b_pair = (min_seg, 2 * min_seg)
    best_val = -1e100
    best_triplet = (min_seg, 2 * min_seg, 3 * min_seg)

    # Iterate b3. Update possible b2 and b1 lazily.
    # Boundaries are in [0,n], and each segment must have at least min_seg chars.
    for b3 in range(3 * min_seg, n - min_seg + 1):
        b2 = b3 - min_seg
        # update best A for current b2: b1 <= b2-min_seg
        b1_candidate = b2 - min_seg
        if b1_candidate >= min_seg:
            a_val = prefix[b1_candidate, 0] - prefix[b1_candidate, 1]
            if a_val > best_a_val:
                best_a_val = float(a_val)
                best_a_b1 = int(b1_candidate)
        if best_a_val > -1e90:
            b_val = best_a_val + prefix[b2, 1] - prefix[b2, 2]
            if b_val > best_b_val:
                best_b_val = float(b_val)
                best_b_pair = (int(best_a_b1), int(b2))
        if best_b_val > -1e90:
            val = best_b_val + prefix[b3, 2] - prefix[b3, 3] + prefix[n, 3]
            if val > best_val:
                best_val = float(val)
                best_triplet = (int(best_b_pair[0]), int(best_b_pair[1]), int(b3))
    return list(best_triplet)


def _f1(true_positive, predicted, reference):
    return 2 * true_positive / (predicted + reference) if predicted + reference else 0.0


class BoundaryScores:
    def __init__(self, section_lengths):
        self.gold = np.cumsum(section_lengths)[:3]
        chars = sum(section_lengths)
        self.score_sum = np.zeros((chars, 4), dtype=np.float32)
        self.score_count = np.zeros(chars, dtype=np.float32)

    def update(self, logits, offsets, attention):
        for score, (start, end), valid in zip(logits, offsets, attention):
            if valid and end > start:
                self.score_sum[start:end] += score
                self.score_count[start:end] += 1

    def errors(self):
        divisor = np.maximum(self.score_count, 1)
        scores = self.score_sum / divisor[:, None]
        prediction = constrained_decode_boundaries(scores)
        return np.abs(prediction - self.gold)


def citation_spans(labels, offsets):
    """Decode global BIO labels into exact typed spans."""
    id_to_type = {1: "LAW_NAME", 2: "LAW_NAME", 3: "ARTICLE", 4: "ARTICLE"}
    spans = set()
    current = None
    for label, (start, end) in zip(labels, offsets):
        kind = id_to_type.get(label) if start != end else None
        if kind is not None and label in (2, 4) and current and current[0] == kind:
            current = (kind, current[1], end)
            continue
        if current:
            spans.add(current)
        current = (kind, start, end) if kind is not None else None
    if current:
        spans.add(current)
    return spans


class CitationMetrics:
    def __init__(self):
        self.tallies = {group: np.zeros(3, dtype=np.int64) for group in ("all", "LAW_NAME", "ARTICLE")}
        self.documents = 0
        self.matches = 0

    def update(self, prediction, reference):
        correct = prediction & reference
        for group, counts in self.tallies.items():
            if group == "all":
                counts += (len(correct), len(prediction), len(reference))
            else:
                counts += [sum(span[0] == group for span in spans) for spans in (correct, prediction, reference)]
        self.documents += 1
        self.matches += prediction == reference

    def result(self):
        tp, pred, gold = self.tallies["all"]
        return {
            "span_precision": float(tp / pred) if pred else 0.0,
            "span_recall": float(tp / gold) if gold else 0.0,
            "span_f1": _f1(tp, pred, gold),
            "law_f1": _f1(*self.tallies["LAW_NAME"]),
            "article_f1": _f1(*self.tallies["ARTICLE"]),
            "exact_match": self.matches / self.documents,
        }


def factor_metrics(prediction, reference):
    tp = (prediction & reference).sum(axis=0)
    pred = prediction.sum(axis=0)
    gold = reference.sum(axis=0)
    return {
        "macro_f1": float(np.mean([_f1(*counts) for counts in zip(tp, pred, gold)])),
        "micro_f1": _f1(tp.sum(), pred.sum(), gold.sum()),
        "exact_match": float((prediction == reference).all(axis=1).mean()),
    }
