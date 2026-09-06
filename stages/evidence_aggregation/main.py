import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


DEFAULT_INPUT_PATH = Path("output/EngTec_25_02_26/final.evidence.jsonl")
DEFAULT_OUTPUT_PATH = Path(
    "output/EngTec_25_02_26/final.questions_claims_evidence.clean.jsonl")


def _normalize_text(value: object) -> str:
    """Convert arbitrary values to a single-line stripped string."""
    if value is None:
        return ""
    text = str(value)
    return " ".join(text.split())


def _dedupe_keep_order(values: Iterable[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        if not value:
            continue
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _extract_evidence_map(retrieved_evidence: object, default_source_doc_id: str = "") -> Dict[str, Dict[str, Any]]:
    """Extract evidence as {"1": {"section_title": ..., "text": ...}, ...}."""
    if not isinstance(retrieved_evidence, list):
        return {}

    evidence_rows: List[Dict[str, Any]] = []
    candidate_keys = ("text", "chunk_text", "content",
                      "passage", "evidence", "excerpt")
    seen_pairs = set()

    for item in retrieved_evidence:
        if isinstance(item, str):
            normalized_text = _normalize_text(item)
            if normalized_text:
                pair = ("", normalized_text)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    evidence_rows.append(
                        {"section_title": "", "text": normalized_text})
            continue

        if not isinstance(item, dict):
            continue

        section_title = _normalize_text(
            item.get("title") or item.get("section_title"))

        extracted_text = ""
        for key in candidate_keys:
            if key in item and item[key]:
                extracted_text = _normalize_text(item[key])
                if extracted_text:
                    break

        # Fallback when only a title is available.
        if not extracted_text:
            extracted_text = section_title

        if extracted_text:
            pair = (section_title, extracted_text)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                row = {"section_title": section_title, "text": extracted_text}
                for provenance_key in (
                    "source_doc_id",
                    "chunk_id",
                    "section_id",
                    "score",
                    "rank",
                    "doc_rank",
                    "query",
                    "query_rank",
                    "query_match_count",
                    "matched_queries",
                    "retrieval_method",
                ):
                    if provenance_key in item and item[provenance_key] is not None:
                        row[provenance_key] = item[provenance_key]
                if default_source_doc_id and not row.get("source_doc_id"):
                    row["source_doc_id"] = default_source_doc_id
                evidence_rows.append(row)

    evidence_map: Dict[str, Dict[str, Any]] = {}
    for idx, row in enumerate(evidence_rows, start=1):
        row.setdefault("evidence_id", f"E{idx}")
        evidence_map[str(idx)] = row

    return evidence_map


def _load_question_id_map(claims_jsonl_path: Path) -> Dict[Tuple[str, str], str]:
    """Build (doc_id, question) -> question_id mapping from canonical questions JSONL."""
    mapping: Dict[Tuple[str, str], str] = {}

    with claims_jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            doc_id = _normalize_text(record.get(
                "doc_id") or record.get("doc_ic"))
            question = _normalize_text(record.get("question"))
            question_id = _normalize_text(record.get("question_id"))
            if not doc_id or not question or not question_id:
                continue
            mapping[(doc_id, question)] = question_id

    return mapping


def build_clean_dataset(
        evidence_jsonl_path: Path,
        output_jsonl_path: Path,
        claims_jsonl_path: Path | None = None,
) -> Dict[str, int]:
    question_id_map = _load_question_id_map(
        claims_jsonl_path) if claims_jsonl_path else {}

    total = 0
    written = 0
    invalid_json = 0
    missing_question_id = 0
    samples_with_evidence = 0

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    with evidence_jsonl_path.open("r", encoding="utf-8") as src, output_jsonl_path.open(
            "w", encoding="utf-8"
    ) as dst:
        for line_no, line in enumerate(src, start=1):
            total += 1
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid_json += 1
                continue

            doc_id = _normalize_text(record.get(
                "doc_id") or record.get("doc_ic"))
            question = _normalize_text(record.get("question"))

            question_id = _normalize_text(record.get("question_id"))
            if not question_id and doc_id and question and question_id_map:
                question_id = question_id_map.get((doc_id, question), "")
            if not question_id:
                missing_question_id += 1
                continue

            evidence = _extract_evidence_map(
                record.get("retrieved_evidence"),
                default_source_doc_id=doc_id,
            )
            if evidence:
                samples_with_evidence += 1

            clean_record = {
                "question_id": question_id,
                "doc_id": doc_id,
                "evidence": evidence,
            }
            dst.write(json.dumps(clean_record, ensure_ascii=False) + "\n")
            written += 1

    return {
        "total_lines": total,
        "written_samples": written,
        "invalid_json_lines": invalid_json,
        "samples_with_evidence": samples_with_evidence,
        "samples_missing_question_id": missing_question_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a compact evidence dataset from final.evidence.jsonl with schema: "
            "{question_id, doc_id, evidence[Dict[str, {section_title, text}]]}."
        )
    )
    parser.add_argument(
        "--evidence-jsonl",
        default=str(DEFAULT_INPUT_PATH),
        help="Input JSONL with retrieved evidence (default: output/EngTec_25_02_26/final.evidence.jsonl).",
    )
    parser.add_argument(
        "--claims-jsonl",
        default=None,
        help="Optional claims/questions JSONL to backfill missing claim fields.",
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Destination JSONL for clean dataset.",
    )
    args = parser.parse_args()

    summary = build_clean_dataset(
        evidence_jsonl_path=Path(args.evidence_jsonl),
        output_jsonl_path=Path(args.output_jsonl),
        claims_jsonl_path=Path(
            args.claims_jsonl) if args.claims_jsonl else None,
    )

    print("Clean dataset built:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Output: {args.output_jsonl}")


if __name__ == "__main__":
    main()
