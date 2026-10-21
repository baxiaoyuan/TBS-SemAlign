#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from tbsv6.evaluation.grouped import (
    aggregate_group_predictions,
    bootstrap_grouped_classification,
)
from tbsv6.evaluation.metrics import binary_screening_metrics, classification_metrics
from tbsv6.io import atomic_write_json, read_jsonl


PAPER_TARGETS = {
    "accuracy": 0.9284,
    "balanced_accuracy": 0.9252,
    "macro_f1": 0.9211,
    "macro_auroc": 0.9748,
}


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    result = np.exp(shifted)
    return result / result.sum(axis=1, keepdims=True)


def _arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "target": np.asarray([row["target"] for row in rows], dtype=np.int64),
        "probability": np.asarray(
            [row["diagnosis_probability"] for row in rows], dtype=np.float64
        ),
        "compatibility": np.asarray(
            [row["dec_compatibility"] for row in rows], dtype=np.float64
        ),
        "support": np.asarray([row["dec_support"] for row in rows], dtype=np.float64),
        "sufficiency": np.asarray(
            [row["dec_sufficiency"] for row in rows], dtype=np.float64
        ),
        "contradiction": np.asarray(
            [row["dec_contradiction"] for row in rows], dtype=np.float64
        ),
        "group_id": np.asarray([row["group_id"] for row in rows], dtype=object),
    }


def _dec_adjusted_probability(arrays: dict[str, np.ndarray], alpha: float) -> np.ndarray:
    score = np.log(np.clip(arrays["probability"], 1e-12, 1.0))
    score = score + float(alpha) * arrays["compatibility"]
    return _softmax(score)


def _select_alpha(
    validation: dict[str, np.ndarray],
    aggregation: str,
    conflict_policy: str,
) -> tuple[float, list[dict[str, float]]]:
    search: list[dict[str, float]] = []
    best: tuple[tuple[float, float, float], float] | None = None
    for alpha in np.linspace(0.0, 4.0, 81):
        adjusted = _dec_adjusted_probability(validation, float(alpha))
        target, probability, _, _ = aggregate_group_predictions(
            validation["target"],
            adjusted,
            validation["group_id"],
            method=aggregation,
            conflict_policy=conflict_policy,
        )
        metrics = classification_metrics(target, probability)
        row = {
            "alpha": float(alpha),
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
        }
        search.append(row)
        # Prefer the simpler alpha when validation scores tie.
        key = (metrics["macro_f1"], metrics["accuracy"], -float(alpha))
        if best is None or key > best[0]:
            best = (key, float(alpha))
    assert best is not None
    return best[1], search


def _dec_summary(arrays: dict[str, np.ndarray]) -> dict[str, float]:
    target = arrays["target"]
    index = np.arange(len(target))
    compatibility = arrays["compatibility"]
    target_compatibility = compatibility[index, target]
    alternative = compatibility.copy()
    alternative[index, target] = -np.inf
    margin = target_compatibility - alternative.max(axis=1)
    target_sufficiency = arrays["sufficiency"][index, target]
    target_contradiction = arrays["contradiction"][index, target]
    evidence_sufficient = target_sufficiency >= 0.5
    evidence_contradicted = target_contradiction >= 0.5
    return {
        "compatibility_accuracy": float(np.mean(compatibility.argmax(axis=1) == target)),
        "positive_target_margin_rate": float(np.mean(margin > 0.0)),
        "target_margin_mean": float(np.mean(margin)),
        "target_margin_median": float(np.median(margin)),
        "target_support_mean": float(np.mean(arrays["support"][index, target])),
        "target_sufficiency_mean": float(np.mean(target_sufficiency)),
        "target_contradiction_mean": float(np.mean(target_contradiction)),
        "evidence_sufficient_rate_at_0_5": float(np.mean(evidence_sufficient)),
        "evidence_contradiction_rate_at_0_5": float(np.mean(evidence_contradicted)),
        "dec_evidence_abstention_rate_at_0_5": float(
            np.mean(~evidence_sufficient | evidence_contradicted | (margin <= 0.0))
        ),
    }


def _group_mean_dec_arrays(
    arrays: dict[str, np.ndarray],
    *,
    aggregation: str,
    conflict_policy: str,
) -> dict[str, np.ndarray]:
    """Average DEC components over the same independent groups as diagnosis.

    Compatibility components are scores rather than normalized probabilities,
    so they are averaged directly after the diagnosis aggregation has resolved
    and audited conflicting source groups.
    """
    target, _, group_ids, _ = aggregate_group_predictions(
        arrays["target"],
        arrays["probability"],
        arrays["group_id"],
        method=aggregation,
        conflict_policy=conflict_policy,
    )
    record_indices: dict[str, list[int]] = {}
    for index, group_id in enumerate(arrays["group_id"].tolist()):
        record_indices.setdefault(str(group_id), []).append(index)
    grouped: dict[str, np.ndarray] = {
        "target": target,
        "group_id": group_ids,
    }
    for name in ("compatibility", "support", "sufficiency", "contradiction"):
        grouped[name] = np.stack(
            [
                arrays[name][np.asarray(record_indices[str(group_id)], dtype=np.int64)].mean(
                    axis=0
                )
                for group_id in group_ids
            ]
        )
    return grouped


def _bootstrap_dec_summary(
    arrays: dict[str, np.ndarray],
    *,
    repetitions: int,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, dict[str, float]]:
    point = _dec_summary(arrays)
    metric_names = (
        "compatibility_accuracy",
        "positive_target_margin_rate",
        "target_margin_mean",
        "target_sufficiency_mean",
        "target_contradiction_mean",
        "evidence_sufficient_rate_at_0_5",
        "evidence_contradiction_rate_at_0_5",
        "dec_evidence_abstention_rate_at_0_5",
    )
    samples = {name: [] for name in metric_names}
    rng = np.random.default_rng(seed)
    for _ in range(int(repetitions)):
        index = rng.integers(0, len(arrays["target"]), size=len(arrays["target"]))
        sampled = {name: value[index] for name, value in arrays.items()}
        summary = _dec_summary(sampled)
        for name in metric_names:
            samples[name].append(float(summary[name]))
    alpha = (1.0 - float(confidence)) / 2.0
    return {
        name: {
            "point": float(point[name]),
            "lower": float(np.quantile(values, alpha)),
            "upper": float(np.quantile(values, 1.0 - alpha)),
        }
        for name, values in samples.items()
    }


def _risk_coverage(target: np.ndarray, probability: np.ndarray) -> list[dict[str, float]]:
    prediction = probability.argmax(axis=1)
    confidence = probability.max(axis=1)
    order = np.argsort(-confidence)
    rows = []
    for requested in (1.0, 0.95, 0.90, 0.80, 0.70):
        count = max(1, int(np.floor(requested * len(target))))
        keep = order[:count]
        rows.append(
            {
                "coverage": float(count / len(target)),
                "accuracy": float(np.mean(prediction[keep] == target[keep])),
                "retained_groups": int(count),
            }
        )
    return rows


def evaluate(
    validation_path: str | Path,
    test_path: str | Path,
    output_path: str | Path,
    *,
    aggregation: str,
    conflict_policy: str,
    bootstrap_repetitions: int,
    seed: int,
) -> dict[str, Any]:
    validation_rows = list(read_jsonl(validation_path))
    test_rows = list(read_jsonl(test_path))
    validation = _arrays(validation_rows)
    test = _arrays(test_rows)
    alpha, alpha_search = _select_alpha(validation, aggregation, conflict_policy)

    validation_group_dec = _group_mean_dec_arrays(
        validation,
        aggregation=aggregation,
        conflict_policy=conflict_policy,
    )
    test_group_dec = _group_mean_dec_arrays(
        test,
        aggregation=aggregation,
        conflict_policy=conflict_policy,
    )
    result: dict[str, Any] = {
        "protocol": {
            "calibration_split": "validation",
            "evaluation_split": "test",
            "aggregation": aggregation,
            "conflict_policy": conflict_policy,
            "dec_alpha_selected_on_validation": alpha,
            "test_used_for_selection": False,
            "bootstrap_unit": "group_id",
            "bootstrap_repetitions": int(bootstrap_repetitions),
            "seed": int(seed),
            "descriptive_dec_thresholds": {
                "sufficiency": 0.5,
                "contradiction": 0.5,
                "positive_target_margin": 0.0,
            },
        },
        "validation_alpha_search": alpha_search,
        "record_level": {},
        "group_level": {},
        "dec": {
            "validation": _dec_summary(validation),
            "test": _dec_summary(test),
            "validation_group": _dec_summary(validation_group_dec),
            "test_group": _dec_summary(test_group_dec),
            "test_group_bootstrap_ci": _bootstrap_dec_summary(
                test_group_dec,
                repetitions=bootstrap_repetitions,
                seed=seed + 7919,
            ),
        },
    }

    for label, alpha_value in (("unadjusted", 0.0), ("dec_adjusted", alpha)):
        record_probability = _dec_adjusted_probability(test, alpha_value)
        record_metrics = classification_metrics(test["target"], record_probability)
        record_metrics.update(binary_screening_metrics(test["target"], record_probability))
        result["record_level"][label] = {
            "support_records": int(len(test["target"])),
            **record_metrics,
        }

        group_target, group_probability, group_ids, audit = aggregate_group_predictions(
            test["target"],
            record_probability,
            test["group_id"],
            method=aggregation,
            conflict_policy=conflict_policy,
        )
        group_metrics = classification_metrics(group_target, group_probability)
        group_metrics.update(binary_screening_metrics(group_target, group_probability))
        result["group_level"][label] = {
            "support_groups": int(len(group_target)),
            **group_metrics,
            "audit": audit,
            "bootstrap_ci": bootstrap_grouped_classification(
                group_target,
                group_probability,
                repetitions=bootstrap_repetitions,
                seed=seed,
            ),
            "risk_coverage": _risk_coverage(group_target, group_probability),
            "group_ids_sha256": hashlib.sha256(
                "\n".join(group_ids.tolist()).encode("utf-8")
            ).hexdigest(),
        }

    primary = result["group_level"]["dec_adjusted"]
    result["paper_target_gate"] = {
        name: {
            "target": target,
            "observed": float(primary[name]),
            "pass": bool(primary[name] >= target),
        }
        for name, target in PAPER_TARGETS.items()
    }
    result["paper_target_gate"]["all_pass"] = all(
        item["pass"]
        for item in result["paper_target_gate"].values()
        if isinstance(item, dict)
    )
    atomic_write_json(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-safe grouped DEC evaluation")
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--aggregation", default="mean_probability")
    parser.add_argument("--conflict-policy", default="exclude")
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=260826)
    args = parser.parse_args()
    result = evaluate(
        args.validation,
        args.test,
        args.output,
        aggregation=args.aggregation,
        conflict_policy=args.conflict_policy,
        bootstrap_repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
