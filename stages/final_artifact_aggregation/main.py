import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List

from pipeline.utils.reasoning_contract import (
    SCIENTIFIC_CONTEXT_REASONING_TASK_TYPE,
    available_evidence_ids,
    compose_target_response,
    format_evidence_for_prompt,
)


DEFAULT_OUTPUT_PATH = Path(
    "sample_data_gen_runs/v2/final.training_dataset.jsonl")
DEFAULT_FULL_OUTPUT_PATH = Path(
    "sample_data_gen_runs/v2/final.training_dataset.full.jsonl")
THINK_TAG_RE = re.compile(r"<\s*/?\s*think\s*>", flags=re.IGNORECASE)


def _iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def _load_questions(path: Path) -> Dict[str, Dict]:
    data: Dict[str, Dict] = {}
    for row in _iter_jsonl(path):
        question_id = str(row.get("question_id", "")).strip()
        if not question_id:
            continue
        data[question_id] = {
            "question_id": question_id,
            "doc_id": str(row.get("doc_id", "")).strip(),
            "claim": str(row.get("claim", "")).strip(),
            "question": str(row.get("question", "")).strip(),
        }
        for key in (
            "source_type",
            "cluster_id",
            "cluster_label",
            "source_doc_ids",
            "source_doc_titles",
            "question_family",
            "reasoning_task_type",
            "reasoning_requirements",
            "expected_evidence_ids",
            "answer_contract",
            "question_context_source",
        ):
            if key in row:
                data[question_id][key] = row[key]
    return data


def _load_evidence(path: Path) -> Dict[str, object]:
    data: Dict[str, object] = {}
    for row in _iter_jsonl(path):
        question_id = str(row.get("question_id", "")).strip()
        if not question_id:
            continue
        data[question_id] = row.get("evidence")
    return data


def _load_question_eval(path: Path) -> Dict[str, Dict]:
    data: Dict[str, Dict] = {}
    for row in _iter_jsonl(path):
        question_id = str(row.get("question_id", "")).strip()
        if not question_id:
            continue
        eval_payload = row.get("evaluation")
        if isinstance(eval_payload, dict):
            data[question_id] = eval_payload
    return data


def _load_cot_samples(path: Path) -> Dict[str, Dict]:
    grouped: Dict[str, Dict] = {}
    for row in _iter_jsonl(path):
        question_id = str(row.get("question_id", "")).strip()
        if not question_id:
            continue
        current = grouped.setdefault(
            question_id,
            {
                "samples": [],
                "agreement": {},
            },
        )

        sample_index = row.get("cot_sample_index")
        sample_response = row.get("cot_response")
        if sample_index is not None or sample_response is not None:
            current["samples"].append(
                {
                    "cot_sample_index": sample_index,
                    "cot_response": sample_response,
                    "reasoning_trace": row.get("reasoning_trace"),
                    "final_answer": row.get("final_answer"),
                    "reasoning_source": row.get("reasoning_source"),
                    "format_valid": row.get("format_valid"),
                    "cited_evidence_ids": row.get("cited_evidence_ids"),
                    "used_evidence_ids": row.get("used_evidence_ids"),
                    "discarded_evidence_ids": row.get("discarded_evidence_ids"),
                    "available_evidence_ids": row.get("available_evidence_ids"),
                    "missing_cited_evidence_ids": row.get("missing_cited_evidence_ids"),
                    "cited_evidence_ids_valid": row.get("cited_evidence_ids_valid"),
                    "leaked_think_tag": row.get("leaked_think_tag"),
                    "trace_quality_score": row.get("trace_quality_score"),
                    "trace_section_complete": row.get("trace_section_complete"),
                    "trace_missing_sections": row.get("trace_missing_sections"),
                    "trace_section_present": row.get("trace_section_present"),
                    "target_response": row.get("target_response"),
                }
            )

        agreement_fields = {
            "agreement_semantic_pair_fraction": row.get("agreement_semantic_pair_fraction"),
            "agreement_semantic_cluster_count": row.get("agreement_semantic_cluster_count"),
            "agreement_semantic_difficulty": row.get("agreement_semantic_difficulty"),
            "agreement_semantic_same_cluster_pairs": row.get("agreement_semantic_same_cluster_pairs"),
            "agreement_semantic_pair_count": row.get("agreement_semantic_pair_count"),
            "agreement_semantic_n_answers": row.get("agreement_semantic_n_answers"),
        }
        for key, value in agreement_fields.items():
            if value is not None:
                current["agreement"][key] = value

    for item in grouped.values():
        item["samples"] = sorted(
            item["samples"],
            key=lambda x: (x.get("cot_sample_index") is None,
                           x.get("cot_sample_index")),
        )
    return grouped


def _load_self_consistency(path: Path) -> Dict[str, Dict]:
    data: Dict[str, Dict] = {}
    for row in _iter_jsonl(path):
        question_id = str(row.get("question_id", "")).strip()
        if not question_id:
            continue
        payload = row.get("universal_self_consistency")
        if isinstance(payload, dict):
            data[question_id] = payload
    return data


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _evidence_stats(evidence: object, default_doc_id: str = "") -> Dict[str, int]:
    evidence_ids = available_evidence_ids(evidence)
    doc_ids = set()
    if isinstance(evidence, dict):
        for value in evidence.values():
            if not isinstance(value, dict):
                continue
            doc_id = _normalize_text(value.get("source_doc_id") or value.get("doc_id"))
            if doc_id:
                doc_ids.add(doc_id)
    if evidence_ids and not doc_ids and default_doc_id:
        doc_ids.add(default_doc_id)
    return {
        "evidence_item_count": len(evidence_ids),
        "evidence_doc_count": len(doc_ids),
    }


def _format_evidence_for_user(evidence: object) -> str:
    return format_evidence_for_prompt(evidence)

    if not isinstance(evidence, dict):
        return _normalize_text(evidence)

    parts: List[str] = []
    for key in sorted(evidence.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
        value = evidence[key]
        if isinstance(value, dict):
            evidence_id = _normalize_text(value.get("evidence_id")) or f"E{key}"
            header = [f"[{evidence_id}]"]
            doc_id = _normalize_text(value.get("source_doc_id") or value.get("doc_id"))
            section = _normalize_text(value.get("section_title"))
            if doc_id:
                header.append(f"Documento: {doc_id}")
            if section:
                header.append(f"Secção: {section}")
            text = _normalize_text(value.get("text"))
            if text:
                parts.append("\n".join(header) + f"\nTexto:\n{text}")
        else:
            text = _normalize_text(value)
            if text:
                parts.append(f"[E{key}]\nTexto:\n{text}")
    return "\n\n".join(parts).strip()


def _build_user_message(question: Dict, evidence: object) -> str:
    return (
        "EVIDÊNCIA:\n"
        f"{_format_evidence_for_user(evidence)}\n\n"
        "AFIRMAÇÃO CIENTÍFICA:\n"
        f"{_normalize_text(question.get('claim'))}\n\n"
        "PERGUNTA:\n"
        f"{_normalize_text(question.get('question'))}"
    ).strip()


def _compose_target_response(reasoning_trace: str, final_answer: str) -> str:
    return compose_target_response(reasoning_trace, final_answer)


def build_final_artifact(
    *,
    questions_path: Path,
    output_path: Path,
    full_output_path: Path | None = None,
    evidence_path: Path | None = None,
    question_eval_path: Path | None = None,
    cot_samples_path: Path | None = None,
    self_consistency_path: Path | None = None,
    min_trace_quality_score: float = 0.65,
) -> Dict[str, int]:
    questions = _load_questions(questions_path)
    evidence = _load_evidence(
        evidence_path) if evidence_path and evidence_path.exists() else {}
    qeval = _load_question_eval(
        question_eval_path) if question_eval_path and question_eval_path.exists() else {}
    cot = _load_cot_samples(
        cot_samples_path) if cot_samples_path and cot_samples_path.exists() else {}
    self_consistency = _load_self_consistency(
        self_consistency_path) if self_consistency_path and self_consistency_path.exists() else {}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if full_output_path is not None:
        full_output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered_written = 0
    full_written = 0
    skipped_missing_self_consistency = 0
    filtered_skipped_no_evidence = 0
    filtered_skipped_no_cot = 0
    filtered_skipped_non_groundable = 0
    filtered_skipped_invalid_reasoning = 0
    filtered_skipped_low_trace_quality = 0
    full_fh = full_output_path.open("w", encoding="utf-8") if full_output_path is not None else None
    with output_path.open("w", encoding="utf-8") as filtered_fh:
        for question_id in sorted(questions.keys()):
            eval_payload = qeval.get(question_id, {})
            groundability = str(eval_payload.get("groundability") or "").strip()

            selected = self_consistency.get(question_id, {})
            if not selected:
                skipped_missing_self_consistency += 1
                continue

            selected_reasoning_trace = str(
                selected.get("selected_reasoning_trace") or "").strip()
            selected_final_answer = str(
                selected.get("selected_final_answer") or "").strip()
            selected_cot_response = str(
                selected.get("selected_cot_response") or "").strip()
            selected_target_response = str(
                selected.get("selected_target_response") or "").strip()
            selected_format_valid = selected.get("selected_format_valid")
            selected_cited_evidence_ids = selected.get(
                "selected_cited_evidence_ids") or []
            selected_used_evidence_ids = selected.get(
                "selected_used_evidence_ids") or selected_cited_evidence_ids
            selected_discarded_evidence_ids = selected.get(
                "selected_discarded_evidence_ids") or []
            selected_available_evidence_ids = selected.get(
                "selected_available_evidence_ids") or []
            if not selected_available_evidence_ids:
                selected_available_evidence_ids = available_evidence_ids(
                    evidence.get(question_id, {})
                )
            selected_missing_cited_evidence_ids = selected.get(
                "selected_missing_cited_evidence_ids") or []
            selected_cited_evidence_ids_valid = selected.get(
                "selected_cited_evidence_ids_valid")
            if not selected_missing_cited_evidence_ids and selected_available_evidence_ids:
                selected_missing_cited_evidence_ids = [
                    eid for eid in selected_cited_evidence_ids
                    if eid not in selected_available_evidence_ids
                ]
            selected_trace_section_complete = selected.get(
                "selected_trace_section_complete")
            selected_trace_quality_score = selected.get(
                "selected_trace_quality_score")
            try:
                trace_quality_value = float(selected_trace_quality_score)
            except (TypeError, ValueError):
                trace_quality_value = 0.0
            has_leaked_think = bool(THINK_TAG_RE.search(
                f"{selected_reasoning_trace}\n{selected_final_answer}\n{selected_target_response}"))
            is_valid_reasoning = (
                bool(selected_reasoning_trace)
                and bool(selected_final_answer)
                and bool(selected_cited_evidence_ids)
                and not has_leaked_think
                and selected_format_valid is True
                and not selected_missing_cited_evidence_ids
                and selected_cited_evidence_ids_valid is not False
                and selected_trace_section_complete is True
            )
            base = dict(questions[question_id])
            evidence_payload = evidence.get(question_id, {})
            evidence_stats = _evidence_stats(evidence_payload, default_doc_id=_normalize_text(base.get("doc_id")))
            cot_payload = cot.get(question_id, {})
            cot_samples = cot_payload.get("samples", [])
            assistant_content = selected_target_response or _compose_target_response(
                selected_reasoning_trace,
                selected_final_answer,
            )
            base["task_type"] = SCIENTIFIC_CONTEXT_REASONING_TASK_TYPE
            base["messages"] = [
                {"role": "user", "content": _build_user_message(base, evidence_payload)},
                {"role": "assistant", "content": assistant_content},
            ]
            base["metadata"] = {
                "groundability": groundability,
                "reasoning_suitability": eval_payload.get("reasoning_suitability"),
                "question_family": base.get("question_family") or base.get("reasoning_task_type"),
                "selected_cot_sample_index": selected.get("selected_cot_sample_index"),
                "trace_quality_score": trace_quality_value,
                "trace_section_complete": selected_trace_section_complete,
                "missing_trace_sections": selected.get("selected_trace_missing_sections") or [],
                "cited_evidence_ids": selected_cited_evidence_ids,
                "used_evidence_ids": selected_used_evidence_ids,
                "discarded_evidence_ids": selected_discarded_evidence_ids,
                "missing_cited_evidence_ids": selected_missing_cited_evidence_ids,
                "cited_evidence_ids_valid": selected_cited_evidence_ids_valid is not False,
                "available_evidence_ids": selected_available_evidence_ids,
                "evidence_item_count": evidence_stats["evidence_item_count"],
                "evidence_doc_count": evidence_stats["evidence_doc_count"],
                "used_evidence_count": len(selected_used_evidence_ids),
                "discarded_evidence_count": len(selected_discarded_evidence_ids),
                "source_type": base.get("source_type"),
                "cluster_id": base.get("cluster_id"),
                "question_context_source": base.get("question_context_source"),
            }
            base["evidence"] = evidence_payload
            base["evaluation"] = eval_payload
            base["agreement"] = cot_payload.get("agreement", {})
            base["cot_samples"] = cot_samples
            base["self_consistency"] = selected
            base["reasoning_trace"] = selected_reasoning_trace
            base["final_answer"] = selected_final_answer
            base["selected_cot_response"] = selected_cot_response
            base["reasoning_source"] = selected.get("selected_reasoning_source")
            base["trace_format_valid"] = is_valid_reasoning
            base["cited_evidence_ids"] = selected_cited_evidence_ids
            base["used_evidence_ids"] = selected_used_evidence_ids
            base["discarded_evidence_ids"] = selected_discarded_evidence_ids
            base["available_evidence_ids"] = selected_available_evidence_ids
            base["missing_cited_evidence_ids"] = selected_missing_cited_evidence_ids
            base["trace_quality_score"] = trace_quality_value
            base["trace_section_complete"] = selected_trace_section_complete
            base["trace_missing_sections"] = selected.get(
                "selected_trace_missing_sections") or []

            if full_fh is not None:
                full_fh.write(json.dumps(base, ensure_ascii=False) + "\n")
                full_written += 1

            include_filtered = True
            if evidence_stats["evidence_item_count"] <= 0:
                filtered_skipped_no_evidence += 1
                include_filtered = False
            if not cot_samples:
                filtered_skipped_no_cot += 1
                include_filtered = False
            if groundability == "non_groundable":
                filtered_skipped_non_groundable += 1
                include_filtered = False
            if not is_valid_reasoning:
                filtered_skipped_invalid_reasoning += 1
                include_filtered = False
            if trace_quality_value < min_trace_quality_score:
                filtered_skipped_low_trace_quality += 1
                include_filtered = False

            if include_filtered:
                filtered_fh.write(json.dumps(base, ensure_ascii=False) + "\n")
                filtered_written += 1

    if full_fh is not None:
        full_fh.close()

    return {
        "questions": len(questions),
        "with_evidence": sum(1 for qid in questions if available_evidence_ids(evidence.get(qid, {}))),
        "with_evaluation": sum(1 for qid in questions if qid in qeval),
        "with_cot": sum(1 for qid in questions if qid in cot),
        "with_self_consistency": sum(1 for qid in questions if qid in self_consistency),
        "skipped_missing_self_consistency": skipped_missing_self_consistency,
        "full_written": full_written,
        "filtered_skipped_no_evidence": filtered_skipped_no_evidence,
        "filtered_skipped_no_cot": filtered_skipped_no_cot,
        "filtered_skipped_non_groundable": filtered_skipped_non_groundable,
        "filtered_skipped_invalid_reasoning": filtered_skipped_invalid_reasoning,
        "filtered_skipped_low_trace_quality": filtered_skipped_low_trace_quality,
        "filtered_written": filtered_written,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate pipeline artifacts into one final JSONL training dataset keyed by question_id."
    )
    parser.add_argument("--questions-path", required=True,
                        help="Canonical questions JSONL path")
    parser.add_argument("--evidence-path", default=None,
                        help="Optional compact evidence JSONL path")
    parser.add_argument("--question-eval-path", default=None,
                        help="Optional question evaluation JSONL path")
    parser.add_argument("--cot-samples-path", default=None,
                        help="Optional CoT sampling JSONL path")
    parser.add_argument("--self-consistency-path", default=None,
                        help="Optional universal self-consistency JSONL path")
    parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH),
                        help="Destination filtered final JSONL path")
    parser.add_argument("--full-output-path", default=str(DEFAULT_FULL_OUTPUT_PATH),
                        help="Destination full/audit final JSONL path")
    parser.add_argument("--include-non-groundable", action="store_true",
                        help="Deprecated; filtered output always excludes non_groundable rows.")
    parser.add_argument("--include-invalid-reasoning", action="store_true",
                        help="Deprecated; filtered output always excludes invalid reasoning rows.")
    parser.add_argument("--min-trace-quality-score", type=float, default=0.65,
                        help="Minimum selected trace quality score required for export.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = build_final_artifact(
        questions_path=Path(args.questions_path),
        evidence_path=Path(args.evidence_path) if args.evidence_path else None,
        question_eval_path=Path(
            args.question_eval_path) if args.question_eval_path else None,
        cot_samples_path=Path(
            args.cot_samples_path) if args.cot_samples_path else None,
        self_consistency_path=Path(
            args.self_consistency_path) if args.self_consistency_path else None,
        output_path=Path(args.output_path),
        full_output_path=Path(args.full_output_path) if args.full_output_path else None,
        min_trace_quality_score=args.min_trace_quality_score,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
