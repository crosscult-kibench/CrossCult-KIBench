from __future__ import annotations

from collections import defaultdict
import re
import unicodedata
from typing import Iterable


TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[\u0600-\u06FF]+|[a-z0-9]+", re.IGNORECASE)


def normalize_text(text: str | None) -> str:
    text = unicodedata.normalize("NFKC", text or "").strip().casefold()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\u0600-\u06FF\u4e00-\u9fff ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str | None) -> list[str]:
    return TOKEN_PATTERN.findall(normalize_text(text))


def exact_match(reference: str | None, prediction: str | None) -> bool:
    return normalize_text(reference) == normalize_text(prediction)


def token_f1(reference: str | None, prediction: str | None) -> float:
    ref_tokens = tokenize(reference)
    pred_tokens = tokenize(prediction)
    if not ref_tokens and not pred_tokens:
        return 1.0
    if not ref_tokens or not pred_tokens:
        return 0.0

    ref_counts = defaultdict(int)
    pred_counts = defaultdict(int)
    for token in ref_tokens:
        ref_counts[token] += 1
    for token in pred_tokens:
        pred_counts[token] += 1

    overlap = 0
    for token, count in ref_counts.items():
        overlap += min(count, pred_counts.get(token, 0))

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l(reference: str | None, prediction: str | None) -> float:
    ref_tokens = tokenize(reference)
    pred_tokens = tokenize(prediction)
    if not ref_tokens and not pred_tokens:
        return 1.0
    if not ref_tokens or not pred_tokens:
        return 0.0


    dp = [[0] * (len(pred_tokens) + 1) for _ in range(len(ref_tokens) + 1)]
    for ref_index, ref_token in enumerate(ref_tokens, start=1):
        for pred_index, pred_token in enumerate(pred_tokens, start=1):
            if ref_token == pred_token:
                dp[ref_index][pred_index] = dp[ref_index - 1][pred_index - 1] + 1
            else:
                dp[ref_index][pred_index] = max(
                    dp[ref_index - 1][pred_index],
                    dp[ref_index][pred_index - 1],
                )

    lcs = dp[-1][-1]
    recall = lcs / len(ref_tokens)
    precision = lcs / len(pred_tokens)
    if recall == 0.0 or precision == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def score_prediction(
    reference: str | None,
    prediction: str | None,
) -> dict:
    ground_truth_text = reference or ""
    output_text = prediction or ""
    return {
        "prediction": output_text,
        "normalized_prediction": normalize_text(prediction),
        "best_reference": ground_truth_text,
        "ground_truth_text": ground_truth_text,
        "output_text": output_text,
        "rouge_l": rouge_l(ground_truth_text, output_text),
    }


def score_locality(
    baseline_prediction: str | None,
    post_insert_prediction: str | None,
) -> dict:
    ground_truth_text = baseline_prediction or ""
    output_text = post_insert_prediction or ""
    return {
        "baseline_prediction": ground_truth_text,
        "normalized_baseline_prediction": normalize_text(baseline_prediction),
        "post_insert_prediction": output_text,
        "normalized_post_insert_prediction": normalize_text(post_insert_prediction),
        "best_reference": ground_truth_text,
        "ground_truth_text": ground_truth_text,
        "output_text": output_text,
        "rouge_l": rouge_l(ground_truth_text, output_text),
        "exact_match": exact_match(ground_truth_text, output_text),
    }


def summarize_scores(scored_records: Iterable[dict]) -> dict:
    items = list(scored_records)
    total = len(items)
    rouge_items = [float(item["rouge_l"]) for item in items if "rouge_l" in item]
    exact_match_items = [float(item["exact_match"]) for item in items if "exact_match" in item]
    if total == 0:
        return {
            "count": 0,
            "avg_rouge_l": 0.0,
            "rouge_l_count": 0,
            "exact_match_rate": 0.0,
            "exact_match_count": 0,
        }
    return {
        "count": total,
        "avg_rouge_l": 0.0 if not rouge_items else sum(rouge_items) / len(rouge_items),
        "rouge_l_count": len(rouge_items),
        "exact_match_rate": 0.0 if not exact_match_items else sum(exact_match_items) / len(exact_match_items),
        "exact_match_count": len(exact_match_items),
    }


def aggregate_scores(scored_records: Iterable[dict]) -> dict:
    items = list(scored_records)

    grouped = {
        "overall": items,
        "by_probe_group": defaultdict(list),
        "by_role": defaultdict(list),
        "by_language": defaultdict(list),
        "by_topic": defaultdict(list),
        "by_case_type": defaultdict(list),
        "by_evaluation_stage": defaultdict(list),
    }

    for record in items:
        grouped["by_probe_group"][record.get("probe_group", "unknown")].append(record)
        grouped["by_role"][record.get("role", "unknown")].append(record)
        grouped["by_language"][record.get("language", "unknown")].append(record)
        grouped["by_topic"][record.get("topic", "unknown")].append(record)
        grouped["by_case_type"][record.get("case_type", "unknown")].append(record)
        grouped["by_evaluation_stage"][record.get("evaluation_stage", "unknown")].append(record)

    return {
        "overall": summarize_scores(grouped["overall"]),
        "by_probe_group": {
            key: summarize_scores(value)
            for key, value in sorted(grouped["by_probe_group"].items())
        },
        "by_role": {
            key: summarize_scores(value)
            for key, value in sorted(grouped["by_role"].items())
        },
        "by_language": {
            key: summarize_scores(value)
            for key, value in sorted(grouped["by_language"].items())
        },
        "by_topic": {
            key: summarize_scores(value)
            for key, value in sorted(grouped["by_topic"].items())
        },
        "by_case_type": {
            key: summarize_scores(value)
            for key, value in sorted(grouped["by_case_type"].items())
        },
        "by_evaluation_stage": {
            key: summarize_scores(value)
            for key, value in sorted(grouped["by_evaluation_stage"].items())
        },
    }
