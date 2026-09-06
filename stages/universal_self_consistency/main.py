import argparse
import concurrent.futures as cf
import json
import logging
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List

from tqdm.auto import tqdm

from stages.cot_sampling.prompts import build_self_consistency_prompt
from pipeline.utils.reasoning_contract import score_trace_quality
from pipeline.utils.vllm_client import VLLMClient


DEFAULT_QUESTIONS_PATH = "sample_data_gen_runs/v2/final.questions_registry.jsonl"
DEFAULT_COT_SAMPLES_PATH = "sample_data_gen_runs/v2/final.cot_samples_with_agreement.jsonl"
DEFAULT_OUTPUT_PATH = "sample_data_gen_runs/v2/final.universal_self_consistency.jsonl"
DEFAULT_MODEL_ENDPOINT = "http://localhost:8080/v1"
DEFAULT_MODEL_NAME = "Qwen3.5-27B"

THINK_SPLIT_REGEX = re.compile(
    r"</think>\s*(.*)",
    flags=re.IGNORECASE | re.DOTALL,
)
THINK_BLOCK_REGEX = re.compile(
    r"<\s*think\s*>(.*?)<\s*/\s*think\s*>\s*(.*)",
    flags=re.IGNORECASE | re.DOTALL,
)
THINK_TAG_REGEX = re.compile(r"<\s*/?\s*think\s*>", flags=re.IGNORECASE)
RACIOCINIO_REGEX = re.compile(
    r"<\s*raciocinio\s*>(.*?)<\s*/\s*raciocinio\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
RESPOSTA_REGEX = re.compile(
    r"<\s*resposta\s*>(.*?)<\s*/\s*resposta\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
SELECTED_RESPONSE_REGEX = re.compile(r"resposta\s*(\d+)", flags=re.IGNORECASE)
SUPPORTING_RESPONSES_REGEX = re.compile(
    r"respostas?\s+concordantes\s*:\s*([^\n\r(]+)\s*\(\s*(\d+)\s*/\s*(\d+)\s*\)\s*\.?",
    flags=re.IGNORECASE,
)


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _extract_final_answer(cot_response: object) -> str:
    raw = _normalize_text(cot_response)
    if not raw:
        return ""
    resposta_match = RESPOSTA_REGEX.search(raw)
    if resposta_match:
        return _normalize_text(resposta_match.group(1))
    block_match = THINK_BLOCK_REGEX.search(raw)
    if block_match:
        return _normalize_text(THINK_TAG_REGEX.sub("", block_match.group(2)))
    match = THINK_SPLIT_REGEX.search(raw)
    if match:
        return _normalize_text(THINK_TAG_REGEX.sub("", match.group(1)))
    return _normalize_text(THINK_TAG_REGEX.sub("", raw))


def _extract_reasoning_trace(row: Dict[str, object]) -> str:
    explicit = _normalize_text(row.get("reasoning_trace"))
    if explicit:
        return explicit
    raw = _normalize_text(row.get("cot_response"))
    match = RACIOCINIO_REGEX.search(raw)
    if match:
        return _normalize_text(match.group(1))
    match = THINK_BLOCK_REGEX.search(raw)
    if match:
        return _normalize_text(THINK_TAG_REGEX.sub("", match.group(1)))
    return ""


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


def _load_questions(path: Path) -> Dict[str, Dict[str, str]]:
    questions: Dict[str, Dict[str, str]] = {}
    for row in _iter_jsonl(path):
        question_id = _normalize_text(row.get("question_id"))
        if not question_id:
            continue
        questions[question_id] = {
            "claim": _normalize_text(row.get("claim")),
            "question": _normalize_text(row.get("question")),
        }
    return questions


def _load_cot_answers(path: Path) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in _iter_jsonl(path):
        question_id = _normalize_text(row.get("question_id"))
        if not question_id:
            continue
        grouped.setdefault(question_id, []).append(
            {
                "cot_sample_index": row.get("cot_sample_index"),
                "cot_response": row.get("cot_response"),
                "reasoning_trace": _extract_reasoning_trace(row),
                "final_answer": _normalize_text(row.get("final_answer")) or _extract_final_answer(row.get("cot_response")),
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

    for entries in grouped.values():
        entries.sort(
            key=lambda x: (
                x.get("cot_sample_index") is None,
                x.get("cot_sample_index"),
            )
        )
    return grouped


def _parse_selected_response_index(model_output: str, n_responses: int) -> int | None:
    if n_responses <= 0:
        return None
    match = SELECTED_RESPONSE_REGEX.search(model_output or "")
    if not match:
        return None
    try:
        selected = int(match.group(1))
    except ValueError:
        return None
    if 1 <= selected <= n_responses:
        return selected
    return None


def _parse_supporting_response_indices(model_output: str, n_responses: int) -> List[int]:
    if n_responses <= 0:
        return []

    match = SUPPORTING_RESPONSES_REGEX.search(model_output or "")
    if not match:
        return []

    raw_indices = match.group(1)
    listed_indices: List[int] = []
    for number in re.findall(r"\d+", raw_indices):
        idx = int(number)
        if 1 <= idx <= n_responses:
            listed_indices.append(idx)

    # Deduplicate while preserving order from the model output.
    unique_listed: List[int] = []
    seen = set()
    for idx in listed_indices:
        if idx in seen:
            continue
        seen.add(idx)
        unique_listed.append(idx)

    # Guard against malformed outputs where denominator disagrees with available responses.
    try:
        denominator = int(match.group(3))
    except ValueError:
        denominator = n_responses
    if denominator != n_responses:
        return []

    return unique_listed


def _trace_quality_score(entry: Dict[str, object]) -> float:
    existing = entry.get("trace_quality_score")
    if isinstance(existing, (int, float)):
        return float(existing)

    available = entry.get("available_evidence_ids")
    expected_multi = isinstance(available, list) and len(available) >= 2
    return score_trace_quality(
        reasoning_trace=entry.get("reasoning_trace"),
        final_answer=entry.get("final_answer"),
        format_valid=entry.get("format_valid") is True,
        cited_evidence_ids=entry.get("cited_evidence_ids") or [],
        used_evidence_ids=entry.get("used_evidence_ids") or [],
        discarded_evidence_ids=entry.get("discarded_evidence_ids") or [],
        available_ids=available or [],
        leaked_think_tag=bool(entry.get("leaked_think_tag")),
        expected_multi_evidence=expected_multi,
    )

    trace = _normalize_text(entry.get("reasoning_trace"))
    answer = _normalize_text(entry.get("final_answer"))
    cited = entry.get("cited_evidence_ids")
    cited_count = len(cited) if isinstance(cited, list) else 0
    leaked = bool(entry.get("leaked_think_tag")) or bool(
        THINK_TAG_REGEX.search(f"{trace}\n{answer}")
    )
    score = 0.0
    if entry.get("format_valid") is True:
        score += 0.35
    if trace:
        score += 0.15
    if answer:
        score += 0.15
    if cited_count:
        score += min(0.2, 0.05 * cited_count)
    if any(token in trace.lower() for token in ("limite", "incerteza", "insuficiente", "não permite")):
        score += 0.1
    if leaked:
        score -= 0.4
    return max(0.0, min(1.0, score))


def _fallback_original_index(cot_entries: List[Dict[str, object]]) -> int | None:
    """Pick the best deterministic trace when the USC judge output is unusable."""
    scored = [
        (idx, _trace_quality_score(entry))
        for idx, entry in enumerate(cot_entries, start=1)
        if _normalize_text(entry.get("final_answer"))
    ]
    if not scored:
        return None
    return max(scored, key=lambda item: (item[1], -item[0]))[0]


def _parse_optional_json_dict(raw: str | None, arg_name: str) -> Dict | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{arg_name} must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{arg_name} must decode to a JSON object")
    return parsed


def _build_shuffled_candidates(
    *,
    question_id: str,
    cot_entries: List[Dict[str, object]],
    seed: int,
) -> tuple[List[Dict[str, object]], List[int]]:
    """Return shuffled candidate rows and mapping from shuffled position to original (1-based) index."""
    indexed_entries = list(enumerate(cot_entries, start=1))
    rng = random.Random(f"{seed}:{question_id}")
    rng.shuffle(indexed_entries)
    shuffled_entries = [entry for _, entry in indexed_entries]
    shuffled_to_original = [
        original_idx for original_idx, _ in indexed_entries]
    return shuffled_entries, shuffled_to_original


def _process_question(
    *,
    question_id: str,
    claim: str,
    question: str,
    cot_entries: List[Dict[str, object]],
    client: VLLMClient,
    args: argparse.Namespace,
) -> Dict[str, object]:
    shuffled_entries, shuffled_to_original = _build_shuffled_candidates(
        question_id=question_id,
        cot_entries=cot_entries,
        seed=args.shuffle_seed,
    )
    final_answers = [
        {
            "reasoning_trace": _normalize_text(entry.get("reasoning_trace")),
            "final_answer": _normalize_text(entry.get("final_answer")),
            "format_valid": entry.get("format_valid"),
            "cited_evidence_ids": entry.get("cited_evidence_ids") or [],
            "discarded_evidence_ids": entry.get("discarded_evidence_ids") or [],
            "trace_quality_score": _trace_quality_score(entry),
            "trace_section_complete": entry.get("trace_section_complete"),
            "cited_evidence_ids_valid": entry.get("cited_evidence_ids_valid"),
        }
        for entry in shuffled_entries
    ]

    prompt = build_self_consistency_prompt(
        claim=claim,
        question=question,
        responses=final_answers,
    )
    messages = [{"role": "user", "content": prompt}]

    model_output = ""
    selected_shuffled_index = None
    supporting_shuffled_indices: List[int] = []
    parse_error = ""
    attempts = max(1, int(getattr(args, "selection_retries", 0)) + 1)

    for attempt in range(1, attempts + 1):
        try:
            model_output = client.generate_text(
                model=args.model_name,
                messages=messages,
                temperature=args.temperature,
                top_p=args.top_p,
                presence_penalty=args.presence_penalty,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                top_k=args.top_k,
                min_p=args.min_p,
                repetition_penalty=args.repetition_penalty,
                extra_body=args.extra_body,
            )
        except Exception as exc:
            model_output = ""
            parse_error = f"judge_request_error: {exc}"
            logging.warning(
                "USC judge request failed for %s on attempt %d/%d: %s",
                question_id,
                attempt,
                attempts,
                exc,
            )
            if attempt < attempts:
                continue
            break

        selected_shuffled_index = _parse_selected_response_index(
            model_output, len(final_answers))
        supporting_shuffled_indices = _parse_supporting_response_indices(
            model_output, len(final_answers)
        )
        if selected_shuffled_index is not None:
            parse_error = ""
            break

        parse_error = (
            "empty_model_output"
            if not _normalize_text(model_output)
            else "missing_selected_response_line"
        )
        if attempt < attempts:
            logging.warning(
                "Invalid USC judge output for %s on attempt %d/%d: %s",
                question_id,
                attempt,
                attempts,
                parse_error,
            )

    selected_original_index = None
    selected_final_answer = None
    selected_reasoning_trace = None
    selected_cot_response = None
    selected_cot_sample_index = None
    selected_format_valid = None
    selected_reasoning_source = None
    selected_cited_evidence_ids = None
    selected_used_evidence_ids = None
    selected_discarded_evidence_ids = None
    selected_available_evidence_ids = None
    selected_missing_cited_evidence_ids = None
    selected_cited_evidence_ids_valid = None
    selected_trace_section_complete = None
    selected_trace_missing_sections = None
    selected_trace_section_present = None
    selected_trace_quality_score = None
    selected_target_response = None

    selection_status = "model_selected"

    if selected_shuffled_index is not None:
        selected_original_index = shuffled_to_original[selected_shuffled_index - 1]
        picked = cot_entries[selected_original_index - 1]
        selected_final_answer = _normalize_text(picked.get("final_answer"))
        selected_reasoning_trace = _normalize_text(picked.get("reasoning_trace"))
        selected_cot_response = _normalize_text(picked.get("cot_response"))
        selected_cot_sample_index = picked.get("cot_sample_index")
        selected_format_valid = picked.get("format_valid")
        selected_reasoning_source = picked.get("reasoning_source")
        selected_cited_evidence_ids = picked.get("cited_evidence_ids")
        selected_used_evidence_ids = picked.get("used_evidence_ids")
        selected_discarded_evidence_ids = picked.get("discarded_evidence_ids")
        selected_available_evidence_ids = picked.get("available_evidence_ids")
        selected_missing_cited_evidence_ids = picked.get("missing_cited_evidence_ids")
        selected_cited_evidence_ids_valid = picked.get("cited_evidence_ids_valid")
        selected_trace_section_complete = picked.get("trace_section_complete")
        selected_trace_missing_sections = picked.get("trace_missing_sections")
        selected_trace_section_present = picked.get("trace_section_present")
        selected_trace_quality_score = _trace_quality_score(picked)
        selected_target_response = _normalize_text(picked.get("target_response"))
    else:
        selected_original_index = _fallback_original_index(cot_entries)
        selection_status = "fallback_invalid_judge_output"
        if selected_original_index is not None:
            picked = cot_entries[selected_original_index - 1]
            selected_final_answer = _normalize_text(picked.get("final_answer"))
            selected_reasoning_trace = _normalize_text(picked.get("reasoning_trace"))
            selected_cot_response = _normalize_text(picked.get("cot_response"))
            selected_cot_sample_index = picked.get("cot_sample_index")
            selected_format_valid = picked.get("format_valid")
            selected_reasoning_source = picked.get("reasoning_source")
            selected_cited_evidence_ids = picked.get("cited_evidence_ids")
            selected_used_evidence_ids = picked.get("used_evidence_ids")
            selected_discarded_evidence_ids = picked.get("discarded_evidence_ids")
            selected_available_evidence_ids = picked.get("available_evidence_ids")
            selected_missing_cited_evidence_ids = picked.get("missing_cited_evidence_ids")
            selected_cited_evidence_ids_valid = picked.get("cited_evidence_ids_valid")
            selected_trace_section_complete = picked.get("trace_section_complete")
            selected_trace_missing_sections = picked.get("trace_missing_sections")
            selected_trace_section_present = picked.get("trace_section_present")
            selected_trace_quality_score = _trace_quality_score(picked)
            selected_target_response = _normalize_text(picked.get("target_response"))
            selected_shuffled_index = (
                shuffled_to_original.index(selected_original_index) + 1
                if selected_original_index in shuffled_to_original
                else None
            )

    supporting_original_indices = sorted(
        {
            shuffled_to_original[shuffled_idx - 1]
            for shuffled_idx in supporting_shuffled_indices
        }
    )

    # Fallback: if supporting line is missing, keep a minimal coherent set when selected exists.
    if not supporting_original_indices and selected_original_index is not None:
        supporting_original_indices = [selected_original_index]
    if not supporting_shuffled_indices and selected_shuffled_index is not None:
        supporting_shuffled_indices = [selected_shuffled_index]

    n_responses_considered = len(final_answers)
    if n_responses_considered > 0:
        agreement = len(supporting_original_indices) / n_responses_considered
    else:
        agreement = 0.0
    difficulty = 1.0 - agreement

    return {
        "question_id": question_id,
        "universal_self_consistency": {
            "selected": selected_original_index,
            "supporting": supporting_original_indices,
            "agreement": agreement,
            "difficulty": difficulty,
            "selected_response_index": selected_original_index,
            "selected_shuffled_response_index": selected_shuffled_index,
            "selected_original_response_index": selected_original_index,
            "supporting_shuffled_response_indices": supporting_shuffled_indices,
            "supporting_original_response_indices": supporting_original_indices,
            "shuffled_to_original_response_index": shuffled_to_original,
            "selected_cot_sample_index": selected_cot_sample_index,
            "selected_final_answer": selected_final_answer,
            "selected_reasoning_trace": selected_reasoning_trace,
            "selected_cot_response": selected_cot_response,
            "selected_format_valid": selected_format_valid,
            "selected_reasoning_source": selected_reasoning_source,
            "selected_cited_evidence_ids": selected_cited_evidence_ids,
            "selected_used_evidence_ids": selected_used_evidence_ids,
            "selected_discarded_evidence_ids": selected_discarded_evidence_ids,
            "selected_available_evidence_ids": selected_available_evidence_ids,
            "selected_missing_cited_evidence_ids": selected_missing_cited_evidence_ids,
            "selected_cited_evidence_ids_valid": selected_cited_evidence_ids_valid,
            "selected_trace_section_complete": selected_trace_section_complete,
            "selected_trace_missing_sections": selected_trace_missing_sections,
            "selected_trace_section_present": selected_trace_section_present,
            "selected_trace_quality_score": selected_trace_quality_score,
            "selected_target_response": selected_target_response,
            "n_responses_considered": n_responses_considered,
            "model_output": _normalize_text(model_output),
            "selection_status": selection_status,
            "selection_error": parse_error,
        },
    }


def _write_jsonl(output_path: Path, records: List[Dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Universal Self-Consistency over sampled CoT answers and select one most-consistent answer per question."
    )
    parser.add_argument(
        "--questions-path",
        default=DEFAULT_QUESTIONS_PATH,
        help="Questions JSONL path with question_id, claim, question.",
    )
    parser.add_argument(
        "--cot-samples-path",
        default=DEFAULT_COT_SAMPLES_PATH,
        help="CoT samples JSONL path produced by cot_sampling.",
    )
    parser.add_argument(
        "--output-path",
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSONL path with one row per question and selected response.",
    )
    parser.add_argument(
        "--model-endpoint",
        default=DEFAULT_MODEL_ENDPOINT,
        help="OpenAI-compatible endpoint base URL.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="Model name served by the endpoint.",
    )
    parser.add_argument("--temperature", type=float,
                        default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=1.0,
                        dest="top_p", help="Nucleus sampling top-p.")
    parser.add_argument("--top-k", type=int, default=20,
                        dest="top_k", help="Top-k sampling.")
    parser.add_argument("--min-p", type=float, default=0.0,
                        dest="min_p", help="Minimum probability mass.")
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        dest="presence_penalty",
        help="Presence penalty.",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        dest="repetition_penalty",
        help="Repetition penalty.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum generated tokens for the self-consistency selection output.",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=0,
        dest="shuffle_seed",
        help="Base seed used to deterministically shuffle candidate answers per question.",
    )
    parser.add_argument(
        "--selection-retries",
        type=int,
        default=1,
        help="Retry USC judge selection when its output is empty or unparsable before using deterministic fallback.",
    )
    parser.add_argument("--concurrency", type=int, default=16,
                        help="Concurrent questions to process.")
    parser.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Disable tqdm progress bar and use simple progress logs.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="Log progress every N completed rows when tqdm is disabled.",
    )
    parser.add_argument(
        "--extra-body",
        default=None,
        help="Optional JSON object forwarded to vLLM as extra_body.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["high", "max"],
        help="Optional reasoning effort for providers such as DeepSeek.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="[%(levelname)s] %(message)s")
    args = _parse_args()
    args.extra_body = _parse_optional_json_dict(
        args.extra_body, "--extra-body")

    questions_path = Path(args.questions_path)
    cot_samples_path = Path(args.cot_samples_path)
    output_path = Path(args.output_path)

    if not questions_path.exists():
        raise FileNotFoundError(f"Questions file not found: {questions_path}")
    if not cot_samples_path.exists():
        raise FileNotFoundError(
            f"CoT samples file not found: {cot_samples_path}")

    questions = _load_questions(questions_path)
    cot_by_question = _load_cot_answers(cot_samples_path)
    question_ids = [qid for qid in sorted(
        cot_by_question.keys()) if qid in questions]

    logging.info(
        "Loaded %s questions with CoT samples for universal self-consistency", len(question_ids))

    client = VLLMClient(base_url=args.model_endpoint)
    records: List[Dict[str, object]] = []

    with cf.ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as executor:
        futures = {
            executor.submit(
                _process_question,
                question_id=question_id,
                claim=questions[question_id].get("claim", ""),
                question=questions[question_id].get("question", ""),
                cot_entries=cot_by_question[question_id],
                client=client,
                args=args,
            ): question_id
            for question_id in question_ids
        }

        total = len(futures)
        use_tqdm = (not args.no_tqdm) and sys.stderr.isatty()
        start_time = time.monotonic()
        completed = 0

        def _log_progress() -> None:
            elapsed = time.monotonic() - start_time
            rate = completed / elapsed if elapsed > 0 else 0.0
            remaining = total - completed
            eta = remaining / rate if rate > 0 else 0.0
            pct = (completed / total * 100.0) if total else 100.0
            print(
                (
                    f"Universal self-consistency: {completed}/{total} ({pct:.1f}%) "
                    f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
                ),
                flush=True,
            )

        iterator = cf.as_completed(futures)
        if use_tqdm:
            iterator = tqdm(iterator, total=total,
                            desc="Universal self-consistency")

        for future in iterator:
            question_id = futures[future]
            try:
                records.append(future.result())
            except Exception as exc:  # pragma: no cover - runtime/network path
                logging.warning(
                    "Skipping question %s due to error: %s", question_id, exc)
            completed += 1
            if not use_tqdm:
                if args.progress_every <= 0 or completed % args.progress_every == 0 or completed == total:
                    _log_progress()

    records.sort(key=lambda r: _normalize_text(r.get("question_id")))
    if question_ids and not records:
        raise RuntimeError(
            "Universal self-consistency produced 0 rows for non-empty input; refusing to overwrite output."
        )
    _write_jsonl(output_path, records)
    logging.info("Wrote %s universal self-consistency rows to %s",
                 len(records), output_path)


if __name__ == "__main__":
    main()
