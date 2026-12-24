"""Evaluation harness for FitCheck against sample test cases.

Usage:
    # Live evaluation against the real Gemini API (requires GEMINI_API_KEY in .env)
    python -m eval.evaluate --mode live

    # Offline deterministic sanity check of quote verification & Python scoring
    python -m eval.evaluate --mode offline

    # Save detailed JSON report
    python -m eval.evaluate --mode live --output eval/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from fitcheck.schemas import (
    FitCheckExtraction,
    Importance,
    RequirementAssessment,
    RequirementStatus,
    VerifiedRequirement,
    WeightingMode,
)
from fitcheck.scorer import calculate_score

DEFAULT_DATASET = Path(__file__).parent / "test_cases.json"
STATUS_ORDER = [
    RequirementStatus.MET,
    RequirementStatus.PARTIAL,
    RequirementStatus.MISSING,
]


def _match_extracted_requirement(
    expected: dict[str, Any],
    candidates: list[VerifiedRequirement],
    used_indices: set[int],
) -> Optional[int]:
    """Find the best unmatched extracted requirement using keyword overlap."""
    keywords = [kw.lower() for kw in expected.get("match_keywords", [])]
    if not keywords:
        return None

    best_idx: Optional[int] = None
    best_hits = 0

    for idx, candidate in enumerate(candidates):
        if idx in used_indices:
            continue
        haystack = f"{candidate.requirement} {candidate.category}".lower()
        hits = sum(1 for kw in keywords if kw in haystack)
        if hits > best_hits:
            best_hits = hits
            best_idx = idx

    return best_idx


def _compute_classification_metrics(
    pairs: list[tuple[RequirementStatus, RequirementStatus]]
) -> dict[str, Any]:
    """Compute overall accuracy and per-class precision/recall/F1 + macro-F1."""
    if not pairs:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class": {}}

    correct = sum(1 for gold, pred in pairs if gold == pred)
    accuracy = correct / len(pairs)

    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []

    for status in STATUS_ORDER:
        tp = sum(1 for gold, pred in pairs if gold == status and pred == status)
        fp = sum(1 for gold, pred in pairs if gold != status and pred == status)
        fn = sum(1 for gold, pred in pairs if gold == status and pred != status)
        support = sum(1 for gold, _ in pairs if gold == status)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        per_class[status.value] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "support": support,
        }
        if support > 0:
            f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return {
        "accuracy": round(accuracy, 3),
        "macro_f1": round(macro_f1, 3),
        "per_class": per_class,
    }


def _build_offline_extraction(case: dict[str, Any]) -> FitCheckExtraction:
    """Construct a synthetic FitCheckExtraction from the dataset labels for offline testing."""
    reqs: list[RequirementAssessment] = []
    for item in case["expected_requirements"]:
        reqs.append(
            RequirementAssessment(
                requirement=item["label"],
                category=item["category"],
                importance=Importance(item["importance"]),
                status=RequirementStatus(item["expected_status"]),
                evidence_quote=item.get("sample_quote"),
                reasoning="Offline label-derived assessment for pipeline verification.",
            )
        )
    return FitCheckExtraction(
        role_title=case["name"],
        summary="Synthetic offline extraction used to validate quote verification and scoring.",
        requirements=reqs,
    )


def _run_hallucination_probe() -> bool:
    """Confirm strict verification catches and downgrades a fabricated quote."""
    resume = "Experienced in Python and SQL analytics."
    extraction = FitCheckExtraction(
        role_title="Hallucination Probe",
        summary="Probe containing one fabricated quote.",
        requirements=[
            RequirementAssessment(
                requirement="Experience with Kubernetes",
                category="Tooling",
                importance=Importance.REQUIRED,
                status=RequirementStatus.MET,
                evidence_quote="Led Kubernetes cluster migrations across 50 nodes",
                reasoning="Simulated hallucinated claim.",
            )
        ],
    )
    report = calculate_score(extraction, resume, model_name="offline-probe", strict_verification=True)
    return (
        report.scores.unverified_quote_count == 1
        and report.scores.downgraded_count == 1
        and report.scores.overall_score == 0.0
    )


def run_evaluation(
    dataset_path: Path,
    mode: str = "live",
    model_name: Optional[str] = None,
    weighting_mode: WeightingMode = WeightingMode.WEIGHTED,
    strict_verification: bool = True,
) -> dict[str, Any]:
    """Run FitCheck evaluation over all cases in `dataset_path`."""
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    all_pairs: list[tuple[RequirementStatus, RequirementStatus]] = []
    total_expected = 0
    total_matched = 0
    total_non_missing_claims = 0
    total_verified_quotes = 0
    scores_in_range = 0
    case_results: list[dict[str, Any]] = []

    for case in cases:
        case_id = case["id"]
        print(f"\n=== Case: {case['name']} ({case_id}) ===")

        if mode == "live":
            from fitcheck.gemini_client import analyze_with_gemini

            extraction, used_model = analyze_with_gemini(
                resume_text=case["resume_text"],
                job_description=case["job_description"],
                model_name=model_name,
            )
        else:
            extraction = _build_offline_extraction(case)
            used_model = "offline-labels"

        report = calculate_score(
            extraction=extraction,
            resume_text=case["resume_text"],
            model_name=used_model,
            weighting_mode=weighting_mode,
            strict_verification=strict_verification,
        )

        low, high = case["expected_score_range"]
        in_range = low <= report.scores.overall_score <= high
        if in_range:
            scores_in_range += 1

        total_non_missing_claims += report.scores.claimed_non_missing_count
        total_verified_quotes += report.scores.verified_quote_count

        used_indices: set[int] = set()
        req_comparisons: list[dict[str, Any]] = []

        for expected in case["expected_requirements"]:
            total_expected += 1
            gold = RequirementStatus(expected["expected_status"])
            match_idx = _match_extracted_requirement(expected, report.requirements, used_indices)

            if match_idx is None:
                req_comparisons.append(
                    {
                        "label": expected["label"],
                        "expected": gold.value,
                        "predicted": None,
                        "matched": False,
                        "correct": False,
                    }
                )
                print(f"  [MISS]  {expected['label']} (expected={gold.value}, not extracted)")
                continue

            used_indices.add(match_idx)
            total_matched += 1
            matched_req = report.requirements[match_idx]
            pred = matched_req.verified_status
            is_correct = gold == pred
            all_pairs.append((gold, pred))

            marker = "OK" if is_correct else "DIFF"
            quote_tag = matched_req.verification.match_type.value
            print(
                f"  [{marker:4s}] {expected['label']} | "
                f"expected={gold.value}, pred={pred.value} | quote={quote_tag}"
            )
            req_comparisons.append(
                {
                    "label": expected["label"],
                    "matched_requirement": matched_req.requirement,
                    "expected": gold.value,
                    "predicted": pred.value,
                    "claimed": matched_req.claimed_status.value,
                    "downgraded": matched_req.downgraded,
                    "quote_match_type": quote_tag,
                    "matched": True,
                    "correct": is_correct,
                }
            )

        print(
            f"  Score: {report.scores.overall_score:.1f}% "
            f"(expected {low:.0f}-{high:.0f}%) -> {'PASS' if in_range else 'OUT OF RANGE'} | "
            f"Quotes verified: {report.scores.verified_quote_count}/{report.scores.claimed_non_missing_count}"
        )

        case_results.append(
            {
                "id": case_id,
                "name": case["name"],
                "model_name": used_model,
                "overall_score": report.scores.overall_score,
                "expected_score_range": case["expected_score_range"],
                "score_in_range": in_range,
                "quote_verification_rate": report.scores.quote_verification_rate,
                "unverified_quotes": report.scores.unverified_quote_count,
                "comparisons": req_comparisons,
            }
        )

    cls_metrics = _compute_classification_metrics(all_pairs)
    extraction_recall = total_matched / total_expected if total_expected > 0 else 0.0
    overall_quote_rate = (
        total_verified_quotes / total_non_missing_claims
        if total_non_missing_claims > 0
        else 1.0
    )
    hallucination_probe_passed = _run_hallucination_probe()

    summary = {
        "mode": mode,
        "cases_evaluated": len(cases),
        "extraction_recall": round(extraction_recall, 3),
        "matched_requirements": f"{total_matched}/{total_expected}",
        "status_accuracy": cls_metrics["accuracy"],
        "macro_f1": cls_metrics["macro_f1"],
        "per_class": cls_metrics["per_class"],
        "quote_verification_rate": round(overall_quote_rate * 100.0, 1),
        "score_in_range_rate": round((scores_in_range / len(cases)) * 100.0, 1) if cases else 0.0,
        "hallucination_probe_passed": hallucination_probe_passed,
        "cases": case_results,
    }

    print("\n================ EVALUATION SUMMARY ================")
    print(f"Mode:                     {mode}")
    print(f"Cases evaluated:          {len(cases)}")
    print(f"Extraction recall:        {extraction_recall * 100:.1f}% ({total_matched}/{total_expected})")
    print(f"Status accuracy:          {cls_metrics['accuracy'] * 100:.1f}%")
    print(f"Macro F1:                 {cls_metrics['macro_f1']:.3f}")
    print(f"Quote verification rate:  {overall_quote_rate * 100:.1f}% ({total_verified_quotes}/{total_non_missing_claims})")
    print(f"Scores in expected range: {scores_in_range}/{len(cases)}")
    print(f"Hallucination probe:      {'PASS' if hallucination_probe_passed else 'FAIL'}")
    print("Per-class metrics:")
    for status, vals in cls_metrics["per_class"].items():
        print(
            f"  {status:8s}: P={vals['precision']:.3f}  "
            f"R={vals['recall']:.3f}  F1={vals['f1']:.3f}  (n={vals['support']})"
        )

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate FitCheck on labelled test cases.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to JSON file of labelled test cases.",
    )
    parser.add_argument(
        "--mode",
        choices=["live", "offline"],
        default="live",
        help="'live' calls the Gemini API using .env; 'offline' validates verification & scoring deterministically.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional Gemini model override for live mode.",
    )
    parser.add_argument(
        "--weighting",
        choices=["weighted", "equal"],
        default="weighted",
        help="Python scoring weighting mode.",
    )
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="Disable downgrading unverified quotes to missing.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save full JSON evaluation results.",
    )
    args = parser.parse_args()

    try:
        summary = run_evaluation(
            dataset_path=args.dataset,
            mode=args.mode,
            model_name=args.model,
            weighting_mode=WeightingMode(args.weighting),
            strict_verification=not args.no_strict,
        )
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved detailed results to {args.output}")

    return 0 if summary["hallucination_probe_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
