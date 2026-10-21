#!/usr/bin/env python3
"""Paired comparison of model predictions under the historical test protocol.

The script deliberately operates on saved predictions rather than training logs.  It
recomputes group-level discrimination and calibration metrics after mean-probability
aggregation and exclusion of label-conflict groups.  Inference is paired only when
every model has the same seed, evaluated group identifiers, and group targets.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import binomtest

from tbsv6.evaluation.grouped import aggregate_group_predictions
from tbsv6.evaluation.metrics import (
    binary_screening_metrics,
    calibration_metrics,
    classification_metrics,
)
from tbsv6.io import atomic_write_json, read_jsonl


DIAGNOSTIC_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "macro_auroc")
CALIBRATION_METRICS = (
    "top_label_ece_15bin",
    "multiclass_brier",
    "multiclass_nll",
)
BINARY_METRICS = ("binary_accuracy", "sensitivity", "specificity", "binary_auroc")
CLASS_RECALL_METRICS = tuple(f"class_{index}_recall" for index in range(4))
OUTPUT_STEM = "historical_test_paired_comparison"


@dataclass(frozen=True)
class GroupedRun:
    model: str
    seed: int
    path: Path
    targets: np.ndarray
    probabilities: np.ndarray
    group_ids: np.ndarray
    metrics: dict[str, float]
    binary_metrics: dict[str, float]
    class_recall: dict[str, float]
    calibration: dict[str, float]
    audit: dict[str, Any]


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("Cannot summarize an empty metric sequence")
    return {
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
    }


def _metric_values(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    values = classification_metrics(targets, probabilities)
    values.update(binary_screening_metrics(targets, probabilities))
    values.update(calibration_metrics(targets, probabilities, bins=15))
    return values


def _bootstrap_metric_values(
    targets: np.ndarray, probabilities: np.ndarray
) -> dict[str, float]:
    """Compute the four bootstrap metrics without repeated sklearn setup."""
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    prediction = probabilities.argmax(axis=1)
    class_count = probabilities.shape[1]
    confusion = np.bincount(
        targets * class_count + prediction,
        minlength=class_count * class_count,
    ).reshape(class_count, class_count)
    true_positive = np.diag(confusion).astype(np.float64)
    true_support = confusion.sum(axis=1).astype(np.float64)
    predicted_support = confusion.sum(axis=0).astype(np.float64)

    present_true = true_support > 0
    recall = np.divide(
        true_positive,
        true_support,
        out=np.zeros_like(true_positive),
        where=present_true,
    )
    f1_denominator = true_support + predicted_support
    f1 = np.divide(
        2.0 * true_positive,
        f1_denominator,
        out=np.zeros_like(true_positive),
        where=f1_denominator > 0,
    )
    present_union = f1_denominator > 0

    auc_values: list[float] = []
    for class_index in range(class_count):
        positive = targets == class_index
        positive_count = int(positive.sum())
        negative_count = len(targets) - positive_count
        if positive_count == 0 or negative_count == 0:
            auc_values = []
            break
        scores = probabilities[:, class_index]
        order = np.argsort(scores, kind="mergesort")
        sorted_scores = scores[order]
        sorted_positive = positive[order]
        _, first_indices, counts = np.unique(
            sorted_scores,
            return_index=True,
            return_counts=True,
        )
        average_ranks = first_indices + (counts + 1.0) / 2.0
        ranks = np.repeat(average_ranks, counts)
        positive_rank_sum = float(ranks[sorted_positive].sum())
        auc_values.append(
            (
                positive_rank_sum
                - positive_count * (positive_count + 1.0) / 2.0
            )
            / (positive_count * negative_count)
        )

    return {
        "accuracy": float(np.mean(prediction == targets)),
        "balanced_accuracy": float(np.mean(recall[present_true])),
        "macro_f1": float(np.mean(f1[present_union])),
        "macro_auroc": float(np.mean(auc_values)) if auc_values else float("nan"),
    }


def load_grouped_run(model: str, seed: int, path: str | Path) -> GroupedRun:
    """Load, validate, and aggregate one saved record-level prediction file."""
    prediction_path = Path(path)
    rows = list(read_jsonl(prediction_path))
    if not rows:
        raise ValueError(f"Prediction file is empty: {prediction_path}")
    required = {"group_id", "target", "diagnosis_probability"}
    for line_number, row in enumerate(rows, start=1):
        missing = required.difference(row)
        if missing:
            raise ValueError(
                f"Missing {sorted(missing)} at {prediction_path}:{line_number}"
            )
    targets = np.asarray([row["target"] for row in rows], dtype=np.int64)
    probabilities = np.asarray(
        [row["diagnosis_probability"] for row in rows], dtype=np.float64
    )
    group_ids = np.asarray([str(row["group_id"]) for row in rows], dtype=object)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError(
            f"diagnosis_probability must be a rectangular [records, classes] array: "
            f"{prediction_path}"
        )
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError(f"Probabilities must be finite and non-negative: {prediction_path}")
    if np.any(probabilities.sum(axis=1) <= 0.0):
        raise ValueError(f"Each probability row must have positive mass: {prediction_path}")
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    grouped_target, grouped_probability, grouped_ids, audit = aggregate_group_predictions(
        targets,
        probabilities,
        group_ids,
        method="mean_probability",
        conflict_policy="exclude",
    )
    if len(grouped_target) == 0:
        raise ValueError(f"No evaluable groups remain in {prediction_path}")
    values = _metric_values(grouped_target, grouped_probability)
    return GroupedRun(
        model=model,
        seed=int(seed),
        path=prediction_path.resolve(),
        targets=grouped_target,
        probabilities=grouped_probability,
        group_ids=grouped_ids,
        metrics={name: float(values[name]) for name in DIAGNOSTIC_METRICS},
        binary_metrics={name: float(values[name]) for name in BINARY_METRICS},
        class_recall={name: float(values[name]) for name in CLASS_RECALL_METRICS},
        calibration={name: float(values[name]) for name in CALIBRATION_METRICS},
        audit=audit,
    )


def discover_runs(
    results_root: str | Path, external_models: Sequence[str] = ()
) -> dict[str, dict[int, Path]]:
    """Discover native result directories and optional external path templates.

    Native inputs are exactly ``<results-root>/<model>_seed<seed>/test_predictions.jsonl``.
    External specifications use ``name=path/containing_seed{seed}/predictions.jsonl``;
    relative external paths are interpreted from the current working directory.
    """
    root = Path(results_root)
    runs: dict[str, dict[int, Path]] = {}
    directory_pattern = re.compile(r"^(?P<model>.+)_seed(?P<seed>\d+)$")
    for path in sorted(root.glob("*_seed*/test_predictions.jsonl")):
        match = directory_pattern.fullmatch(path.parent.name)
        if match is None:
            continue
        model = match.group("model")
        seed = int(match.group("seed"))
        runs.setdefault(model, {})[seed] = path

    for specification in external_models:
        if "=" not in specification:
            raise ValueError(
                "--external-model must have NAME=PATH_WITH_{seed} syntax: "
                f"{specification!r}"
            )
        model, template = specification.split("=", 1)
        model = model.strip()
        template = template.strip()
        if not model or "{seed}" not in template:
            raise ValueError(
                "--external-model requires a non-empty name and a literal {seed} placeholder"
            )
        if model in runs:
            raise ValueError(f"Duplicate model name from native and external inputs: {model}")
        template_path = Path(template)
        if not template_path.is_absolute():
            template_path = Path.cwd() / template_path
        template = str(template_path)
        pattern = glob.escape(template).replace(glob.escape("{seed}"), "*")
        regex = re.compile(
            "^"
            + re.escape(template).replace(re.escape("{seed}"), r"(?P<seed>\d+)")
            + "$"
        )
        found: dict[int, Path] = {}
        for candidate_text in sorted(glob.glob(pattern)):
            candidate = Path(candidate_text)
            match = regex.fullmatch(str(candidate))
            if match is None:
                continue
            seed = int(match.group("seed"))
            if seed in found:
                raise ValueError(f"Duplicate external run for {model} seed {seed}")
            found[seed] = candidate
        if not found:
            raise FileNotFoundError(
                f"No prediction files matched external model {model!r}: {template}"
            )
        runs[model] = found
    return runs


def _assert_exact_pair(reference: GroupedRun, candidate: GroupedRun) -> None:
    reference_ids = reference.group_ids.tolist()
    candidate_ids = candidate.group_ids.tolist()
    if reference_ids != candidate_ids:
        reference_set = set(reference_ids)
        candidate_set = set(candidate_ids)
        raise ValueError(
            f"Group mismatch for seed {reference.seed}: {candidate.model} versus "
            f"{reference.model}; missing={sorted(reference_set - candidate_set)[:5]}, "
            f"extra={sorted(candidate_set - reference_set)[:5]}, "
            f"order_equal={reference_ids == candidate_ids}"
        )
    if not np.array_equal(reference.targets, candidate.targets):
        mismatched = np.flatnonzero(reference.targets != candidate.targets)
        group = reference.group_ids[int(mismatched[0])]
        raise ValueError(
            f"Target mismatch for seed {reference.seed}, group {group}: "
            f"{candidate.model} versus {reference.model}"
        )
    if reference.probabilities.shape != candidate.probabilities.shape:
        raise ValueError(
            f"Class-count mismatch for seed {reference.seed}: {candidate.model} versus "
            f"{reference.model}"
        )


def _paired_seed_delta(reference: GroupedRun, candidate: GroupedRun) -> dict[str, float]:
    _assert_exact_pair(reference, candidate)
    return {
        name: float(candidate.metrics[name] - reference.metrics[name])
        for name in DIAGNOSTIC_METRICS
    }


def hierarchical_paired_bootstrap(
    paired_runs: Sequence[tuple[GroupedRun, GroupedRun]],
    *,
    repetitions: int = 2000,
    confidence: float = 0.95,
    seed: int = 260826,
) -> dict[str, dict[str, float | int | None]]:
    """Bootstrap paired differences by resampling seeds, then groups within seed.

    Each replicate samples ``S`` seeds with replacement.  For every sampled seed,
    its groups are sampled with replacement and the candidate-minus-reference metric
    is computed on identical sampled indices.  Per-seed differences are then averaged.
    """
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if not paired_runs:
        raise ValueError("At least one paired seed is required")
    for reference, candidate in paired_runs:
        _assert_exact_pair(reference, candidate)

    point_deltas = {
        name: float(
            statistics.fmean(
                _paired_seed_delta(reference, candidate)[name]
                for reference, candidate in paired_runs
            )
        )
        for name in DIAGNOSTIC_METRICS
    }
    samples: dict[str, list[float]] = {name: [] for name in DIAGNOSTIC_METRICS}
    rng = np.random.default_rng(seed)
    seed_count = len(paired_runs)
    for _ in range(repetitions):
        sampled_seed_indices = rng.integers(0, seed_count, size=seed_count)
        replicate: dict[str, list[float]] = {name: [] for name in DIAGNOSTIC_METRICS}
        for seed_index in sampled_seed_indices:
            reference, candidate = paired_runs[int(seed_index)]
            group_indices = rng.integers(
                0, len(reference.targets), size=len(reference.targets)
            )
            reference_values = _bootstrap_metric_values(
                reference.targets[group_indices], reference.probabilities[group_indices]
            )
            candidate_values = _bootstrap_metric_values(
                candidate.targets[group_indices], candidate.probabilities[group_indices]
            )
            for name in DIAGNOSTIC_METRICS:
                difference = candidate_values[name] - reference_values[name]
                if math.isfinite(difference):
                    replicate[name].append(float(difference))
        for name in DIAGNOSTIC_METRICS:
            if len(replicate[name]) == seed_count:
                samples[name].append(float(statistics.fmean(replicate[name])))

    alpha = (1.0 - confidence) / 2.0
    output: dict[str, dict[str, float | int | None]] = {}
    for name in DIAGNOSTIC_METRICS:
        values = samples[name]
        output[name] = {
            "point": point_deltas[name],
            "lower": float(np.quantile(values, alpha)) if values else None,
            "upper": float(np.quantile(values, 1.0 - alpha)) if values else None,
            "valid_repetitions": len(values),
            "requested_repetitions": int(repetitions),
        }
    return output


def exact_mcnemar(reference: GroupedRun, candidate: GroupedRun) -> dict[str, Any]:
    """Return the two-sided exact McNemar result for one paired seed."""
    _assert_exact_pair(reference, candidate)
    reference_correct = reference.probabilities.argmax(axis=1) == reference.targets
    candidate_correct = candidate.probabilities.argmax(axis=1) == candidate.targets
    candidate_only = int(np.sum(candidate_correct & ~reference_correct))
    reference_only = int(np.sum(reference_correct & ~candidate_correct))
    discordant = candidate_only + reference_only
    p_value = (
        float(
            binomtest(
                candidate_only,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant
        else 1.0
    )
    return {
        "seed": candidate.seed,
        "groups": int(len(candidate.targets)),
        "both_correct": int(np.sum(candidate_correct & reference_correct)),
        "candidate_only_correct": candidate_only,
        "reference_only_correct": reference_only,
        "both_wrong": int(np.sum(~candidate_correct & ~reference_correct)),
        "discordant": discordant,
        "exact_two_sided_p": p_value,
    }


def _hash_group_ids(group_ids: np.ndarray) -> str:
    return hashlib.sha256("\n".join(group_ids.tolist()).encode("utf-8")).hexdigest()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analyze(
    run_paths: Mapping[str, Mapping[int, Path]],
    *,
    reference_model: str = "conv_mil",
    repetitions: int = 2000,
    confidence: float = 0.95,
    bootstrap_seed: int = 260826,
) -> dict[str, Any]:
    """Run the strict common-seed, exact-common-group paired comparison."""
    if reference_model not in run_paths:
        raise ValueError(
            f"Reference model {reference_model!r} not found; available={sorted(run_paths)}"
        )
    if len(run_paths) < 2:
        raise ValueError("At least one candidate model and one reference model are required")
    matched_seeds = sorted(set.intersection(*(set(paths) for paths in run_paths.values())))
    if not matched_seeds:
        raise ValueError("Models have no seed in common")

    loaded: dict[str, dict[int, GroupedRun]] = {}
    for model, paths in sorted(run_paths.items()):
        loaded[model] = {
            seed: load_grouped_run(model, seed, paths[seed]) for seed in matched_seeds
        }
    for seed in matched_seeds:
        reference = loaded[reference_model][seed]
        for model in sorted(loaded):
            _assert_exact_pair(reference, loaded[model][seed])

    summaries: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    for model in sorted(loaded):
        runs = [loaded[model][seed] for seed in matched_seeds]
        summaries[model] = {
            "matched_seeds": matched_seeds,
            "groups_per_seed": [int(len(run.targets)) for run in runs],
            "diagnostic_metrics": {
                name: _mean_std([run.metrics[name] for run in runs])
                for name in DIAGNOSTIC_METRICS
            },
            "binary_metrics": {
                name: _mean_std([run.binary_metrics[name] for run in runs])
                for name in BINARY_METRICS
            },
            "class_recall": {
                name: _mean_std([run.class_recall[name] for run in runs])
                for name in CLASS_RECALL_METRICS
            },
            "calibration_metrics": {
                name: _mean_std([run.calibration[name] for run in runs])
                for name in CALIBRATION_METRICS
            },
        }
        if model == reference_model:
            continue
        pairs = [
            (loaded[reference_model][seed], loaded[model][seed])
            for seed in matched_seeds
        ]
        mcnemar_by_seed = [exact_mcnemar(reference, candidate) for reference, candidate in pairs]
        p_values = [row["exact_two_sided_p"] for row in mcnemar_by_seed]
        comparisons[model] = {
            "reference": reference_model,
            "matched_seeds": matched_seeds,
            "paired_difference_candidate_minus_reference": hierarchical_paired_bootstrap(
                pairs,
                repetitions=repetitions,
                confidence=confidence,
                seed=bootstrap_seed,
            ),
            "per_seed_difference": {
                str(seed): _paired_seed_delta(reference, candidate)
                for seed, (reference, candidate) in zip(matched_seeds, pairs)
            },
            "mcnemar_by_seed": mcnemar_by_seed,
            "mcnemar_descriptive_across_seeds": {
                "note": (
                    "Descriptive aggregation only; seeds reuse the same test groups, so no "
                    "pooled inferential McNemar p-value is reported."
                ),
                "candidate_only_correct_total": int(
                    sum(row["candidate_only_correct"] for row in mcnemar_by_seed)
                ),
                "reference_only_correct_total": int(
                    sum(row["reference_only_correct"] for row in mcnemar_by_seed)
                ),
                "exact_p_median": float(statistics.median(p_values)),
                "exact_p_min": float(min(p_values)),
                "exact_p_max": float(max(p_values)),
            },
        }

    run_audit = {
        model: {
            str(seed): {
                "prediction_path": str(run.path),
                "prediction_sha256": _hash_file(run.path),
                "input_records": int(run.audit["input_records"]),
                "input_groups": int(run.audit["input_groups"]),
                "evaluated_groups": int(run.audit["evaluated_groups"]),
                "excluded_conflict_groups": int(run.audit["excluded_conflict_groups"]),
                "group_ids_sha256": _hash_group_ids(run.group_ids),
            }
            for seed, run in sorted(seed_runs.items())
        }
        for model, seed_runs in sorted(loaded.items())
    }
    return {
        "title": "Historical test paired model comparison",
        "protocol": {
            "status": "historical_test_protocol",
            "warning": (
                "Retrospective comparison on the historical test set; it is not an "
                "independent confirmation or external validation result."
            ),
            "reference_model": reference_model,
            "models": sorted(loaded),
            "matched_seeds": matched_seeds,
            "seed_matching": "global exact intersection across every included model",
            "group_aggregation": "mean_probability",
            "group_conflict_policy": "exclude",
            "pairing_requirement": "exact ordered group IDs and identical group targets",
            "bootstrap": (
                "paired hierarchical percentile bootstrap: resample seeds, then paired "
                "groups within each sampled seed"
            ),
            "bootstrap_repetitions": int(repetitions),
            "bootstrap_confidence": float(confidence),
            "bootstrap_seed": int(bootstrap_seed),
            "calibration": (
                "recomputed from grouped predictions: 15-bin equal-width top-label ECE, "
                "unscaled multiclass Brier, and multiclass NLL"
            ),
            "mcnemar": "two-sided exact binomial McNemar test, reported separately per seed",
        },
        "discovered_seeds": {
            model: sorted(int(seed) for seed in paths) for model, paths in run_paths.items()
        },
        "unused_unmatched_seeds": {
            model: sorted(set(paths).difference(matched_seeds))
            for model, paths in run_paths.items()
        },
        "model_summaries": summaries,
        "paired_comparisons": comparisons,
        "run_audit": run_audit,
    }


def _format_percent(mean: float, std: float) -> str:
    return f"{100.0 * mean:.2f} ± {100.0 * std:.2f}"


def _format_difference(payload: Mapping[str, Any]) -> str:
    if payload["lower"] is None or payload["upper"] is None:
        return f"{100.0 * payload['point']:+.2f} [CI unavailable]"
    return (
        f"{100.0 * payload['point']:+.2f} "
        f"[{100.0 * payload['lower']:+.2f}, {100.0 * payload['upper']:+.2f}]"
    )


def render_markdown(result: Mapping[str, Any]) -> str:
    protocol = result["protocol"]
    summaries = result["model_summaries"]
    comparisons = result["paired_comparisons"]
    lines = [
        "# Historical test paired model comparison",
        "",
        "> **Protocol boundary:** Retrospective comparison on the historical test set. "
        "These results are not independent confirmation or external validation.",
        "",
        f"- Reference model: `{protocol['reference_model']}`",
        f"- Globally matched seeds: {', '.join(map(str, protocol['matched_seeds']))}",
        "- Grouping: record probabilities are averaged within `group_id`; conflicting-label "
        "groups are excluded.",
        "- Pairing: every included model must have exactly the same ordered groups and targets "
        "for each seed.",
        f"- Uncertainty: seed-then-group paired hierarchical bootstrap "
        f"({protocol['bootstrap_repetitions']} repetitions, "
        f"{100.0 * protocol['bootstrap_confidence']:.0f}% percentile CI).",
        "- Calibration: all ECE/Brier/NLL values are recomputed from the saved predictions.",
        "",
        "## Absolute diagnostic performance",
        "",
        "Values are mean ± sample SD across the globally matched seeds.",
        "",
        "| Model | Seeds | Groups/seed | Accuracy (%) | Balanced Accuracy (%) | "
        "Macro-F1 (%) | Macro-AUROC (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, summary in summaries.items():
        diagnostic = summary["diagnostic_metrics"]
        groups = summary["groups_per_seed"]
        group_text = str(groups[0]) if len(set(groups)) == 1 else ", ".join(map(str, groups))
        lines.append(
            f"| {model} | {len(summary['matched_seeds'])} | {group_text} | "
            + " | ".join(
                _format_percent(diagnostic[name]["mean"], diagnostic[name]["std"])
                for name in DIAGNOSTIC_METRICS
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## NILM-versus-positive screening",
            "",
            "| Model | Binary accuracy (%) | Sensitivity (%) | Specificity (%) | "
            "Binary AUROC (%) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for model, summary in summaries.items():
        binary = summary["binary_metrics"]
        lines.append(
            f"| {model} | "
            + " | ".join(
                _format_percent(binary[name]["mean"], binary[name]["std"])
                for name in BINARY_METRICS
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Per-class recall",
            "",
            "| Model | NILM (%) | LSIL (%) | HSIL (%) | SCC (%) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for model, summary in summaries.items():
        class_recall = summary["class_recall"]
        lines.append(
            f"| {model} | "
            + " | ".join(
                _format_percent(class_recall[name]["mean"], class_recall[name]["std"])
                for name in CLASS_RECALL_METRICS
            )
            + " |"
        )

    lines.extend(
        [
            "",
            f"## Paired differences versus `{protocol['reference_model']}`",
            "",
            "Differences are candidate minus reference in percentage points; brackets show "
            f"the {100.0 * protocol['bootstrap_confidence']:.0f}% paired hierarchical "
            "bootstrap CI.",
            "",
            "| Candidate | Seeds | Δ Accuracy (pp) | Δ Balanced Accuracy (pp) | "
            "Δ Macro-F1 (pp) | Δ Macro-AUROC (pp) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model, comparison in comparisons.items():
        difference = comparison["paired_difference_candidate_minus_reference"]
        lines.append(
            f"| {model} | {len(comparison['matched_seeds'])} | "
            + " | ".join(_format_difference(difference[name]) for name in DIAGNOSTIC_METRICS)
            + " |"
        )

    lines.extend(
        [
            "",
            "## Calibration on grouped predictions",
            "",
            "| Model | ECE15 | Multiclass Brier | NLL |",
            "|---|---:|---:|---:|",
        ]
    )
    for model, summary in summaries.items():
        calibration = summary["calibration_metrics"]
        lines.append(
            f"| {model} | "
            + " | ".join(
                f"{calibration[name]['mean']:.4f} ± {calibration[name]['std']:.4f}"
                for name in CALIBRATION_METRICS
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Exact McNemar comparisons",
            "",
            "Each p-value is a two-sided exact test within one seed. Seeds reuse the same "
            "historical test groups, so totals and the p-value range are descriptive only; "
            "no pooled inferential p-value is reported.",
            "",
            "| Candidate | Seed | Candidate only correct | Reference only correct | "
            "Discordant | Exact p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model, comparison in comparisons.items():
        for row in comparison["mcnemar_by_seed"]:
            lines.append(
                f"| {model} | {row['seed']} | {row['candidate_only_correct']} | "
                f"{row['reference_only_correct']} | {row['discordant']} | "
                f"{row['exact_two_sided_p']:.6g} |"
            )
        descriptive = comparison["mcnemar_descriptive_across_seeds"]
        lines.append(
            f"| {model} (descriptive total/range) | — | "
            f"{descriptive['candidate_only_correct_total']} | "
            f"{descriptive['reference_only_correct_total']} | — | "
            f"median {descriptive['exact_p_median']:.6g}; "
            f"range {descriptive['exact_p_min']:.6g}–{descriptive['exact_p_max']:.6g} |"
        )

    unused = result["unused_unmatched_seeds"]
    if any(unused.values()):
        lines.extend(["", "## Unmatched seeds excluded", ""])
        for model, seeds in unused.items():
            if seeds:
                lines.append(f"- `{model}`: {', '.join(map(str, seeds))}")
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "This table supports a matched retrospective comparison on the historical test "
            "cohort only. It must not be described as a newly untouched test, independent "
            "confirmation, external validation, or evidence-quality comparison.",
        ]
    )
    return "\n".join(lines) + "\n"


def _csv_rows(result: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    reference = result["protocol"]["reference_model"]
    for model, summary in result["model_summaries"].items():
        for name, values in summary["diagnostic_metrics"].items():
            yield {
                "row_type": "absolute_diagnostic",
                "model": model,
                "reference": reference,
                "seed": "",
                "metric": name,
                "value": values["mean"],
                "std": values["std"],
                "ci_lower": "",
                "ci_upper": "",
                "p_value": "",
                "candidate_only_correct": "",
                "reference_only_correct": "",
            }
        for name, values in summary["binary_metrics"].items():
            yield {
                "row_type": "binary_screening",
                "model": model,
                "reference": reference,
                "seed": "",
                "metric": name,
                "value": values["mean"],
                "std": values["std"],
                "ci_lower": "",
                "ci_upper": "",
                "p_value": "",
                "candidate_only_correct": "",
                "reference_only_correct": "",
            }
        for name, values in summary["class_recall"].items():
            yield {
                "row_type": "class_recall",
                "model": model,
                "reference": reference,
                "seed": "",
                "metric": name,
                "value": values["mean"],
                "std": values["std"],
                "ci_lower": "",
                "ci_upper": "",
                "p_value": "",
                "candidate_only_correct": "",
                "reference_only_correct": "",
            }
        for name, values in summary["calibration_metrics"].items():
            yield {
                "row_type": "calibration",
                "model": model,
                "reference": reference,
                "seed": "",
                "metric": name,
                "value": values["mean"],
                "std": values["std"],
                "ci_lower": "",
                "ci_upper": "",
                "p_value": "",
                "candidate_only_correct": "",
                "reference_only_correct": "",
            }
    for model, comparison in result["paired_comparisons"].items():
        for name, values in comparison["paired_difference_candidate_minus_reference"].items():
            yield {
                "row_type": "paired_difference",
                "model": model,
                "reference": reference,
                "seed": "",
                "metric": name,
                "value": values["point"],
                "std": "",
                "ci_lower": values["lower"] if values["lower"] is not None else "",
                "ci_upper": values["upper"] if values["upper"] is not None else "",
                "p_value": "",
                "candidate_only_correct": "",
                "reference_only_correct": "",
            }
        for row in comparison["mcnemar_by_seed"]:
            yield {
                "row_type": "mcnemar_exact",
                "model": model,
                "reference": reference,
                "seed": row["seed"],
                "metric": "classification_correctness",
                "value": "",
                "std": "",
                "ci_lower": "",
                "ci_upper": "",
                "p_value": row["exact_two_sided_p"],
                "candidate_only_correct": row["candidate_only_correct"],
                "reference_only_correct": row["reference_only_correct"],
            }


def write_outputs(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / f"{OUTPUT_STEM}.json"
    csv_path = output / f"{OUTPUT_STEM}.csv"
    markdown_path = output / f"{OUTPUT_STEM}.md"
    atomic_write_json(json_path, result)
    rows = list(_csv_rows(result))
    fieldnames = [
        "row_type",
        "model",
        "reference",
        "seed",
        "metric",
        "value",
        "std",
        "ci_lower",
        "ci_upper",
        "p_value",
        "candidate_only_correct",
        "reference_only_correct",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    markdown_path.write_text(render_markdown(result), encoding="utf-8")
    return {
        "json": str(json_path.resolve()),
        "csv": str(csv_path.resolve()),
        "markdown": str(markdown_path.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Strict paired model comparison using saved historical-test predictions"
        )
    )
    parser.add_argument(
        "--results-root",
        required=True,
        help="Directory containing <model>_seed<seed>/test_predictions.jsonl",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference", default="conv_mil")
    parser.add_argument(
        "--external-model",
        action="append",
        default=[],
        metavar="NAME=PATH_WITH_{seed}",
        help=(
            "Repeatable external prediction template, for example "
            "tbs_semalign=results/dec/group_balanced_seed{seed}/test_dec_predictions.jsonl"
        ),
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=260826)
    args = parser.parse_args()
    paths = discover_runs(args.results_root, args.external_model)
    result = analyze(
        paths,
        reference_model=args.reference,
        repetitions=args.bootstrap_repetitions,
        confidence=args.confidence,
        bootstrap_seed=args.bootstrap_seed,
    )
    outputs = write_outputs(result, args.output_dir)
    print(
        json.dumps(
            {
                "models": len(result["model_summaries"]),
                "matched_seeds": result["protocol"]["matched_seeds"],
                "outputs": outputs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
